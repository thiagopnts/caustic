//! One continuous timeline per broadcast, whatever its sources do.
//!
//! [`Rebase`] runs as the last inline stage of an input, where it sees every
//! track. All tracks share one offset per *epoch*, so A/V sync survives. A
//! discontinuity opens a new epoch whose offset splices that track in right
//! after its previous frame. A discontinuity is a track's decode time
//! stepping back or leaping ahead, or a frame flagged as one, such as the
//! first after a reconnect. The other media tracks move to the new epoch as
//! they cross the same discontinuity, keeping the offsets to it the source
//! gave them. Sparse tracks (cues, metadata) never open epochs; they follow
//! the media.
//!
//! Rebasing only shifts timestamps, so the source's cadence passes through
//! untouched, including the 1501/1502-tick steps of 59.94 fps video at
//! 90 kHz. Keep one rebaser for the life of a broadcast, not a connection, so
//! a reconnect continues the timeline instead of restarting it.
//!
//! Some payloads carry times of their own on the source clock, such as the
//! splice times of SCTE-35 cues. [`Rebase::retime`] registers a hook that
//! moves them with their frame.

use std::fmt;
use std::time::Duration;

use crate::codec::{AnyFrame, Codec, Kind};
use crate::frame::{Frame, FrameFlags};
use crate::stage::{Emit, Inline, Stage};
use crate::time::Timestamp;
use crate::track::{TrackEvent, TrackId};

/// Where the timeline starts and what counts as a discontinuity.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RebaseConfig {
    /// Where the first frame lands. The headroom keeps tracks whose first
    /// frame is slightly earlier than the very first one non-negative.
    pub start: Duration,
    /// A forward step in decode time beyond this is a discontinuity, not a
    /// gap.
    pub max_step: Duration,
}

impl Default for RebaseConfig {
    fn default() -> Self {
        Self {
            start: Duration::from_secs(1),
            max_step: Duration::from_secs(5),
        }
    }
}

/// Rebases every track of a [`TrackEvent`] stream onto one timeline.
#[derive(Debug)]
pub struct Rebase {
    config: RebaseConfig,
    /// Each epoch's offset, oldest first.
    epochs: Vec<Timestamp>,
    lanes: Vec<Lane>,
    retimers: Vec<Retimer>,
}

/// A payload hook registered through [`Rebase::retime`], erased over its
/// codec.
struct Retimer {
    codec: &'static str,
    retime: Box<RetimeFn>,
}

/// A hook that takes a frame and the shift rebasing applied to it.
type RetimeFn = dyn FnMut(&mut AnyFrame, Timestamp) + Send + Sync;

impl fmt::Debug for Retimer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Retimer").field(&self.codec).finish()
    }
}

#[derive(Debug)]
struct Lane {
    id: TrackId,
    sparse: bool,
    epoch: usize,
    /// The previous frame's decode time, before and after rebasing.
    last: Option<(Timestamp, Timestamp)>,
    /// The shortest forward step seen, in ticks: how far after its previous
    /// frame this track is spliced when it opens an epoch. The shortest, so
    /// a gap from lost frames does not stretch the splice.
    step: i64,
}

impl Rebase {
    /// A rebaser with no history.
    pub fn new(config: RebaseConfig) -> Self {
        Self {
            config,
            epochs: Vec::new(),
            lanes: Vec::new(),
            retimers: Vec::new(),
        }
    }

    /// Also moves the times that `C` payloads carry inside them, such as
    /// SCTE-35 splice times, along with their frames.
    ///
    /// Whenever rebasing shifts a `C` frame, `retime` receives the frame,
    /// with its timestamps already shifted, and the shift, in the frame's
    /// timescale. Frames that rebasing leaves in place are not passed to it.
    pub fn retime<C: Codec>(
        mut self,
        mut retime: impl FnMut(&mut Frame<C>, Timestamp) + Send + Sync + 'static,
    ) -> Self {
        self.retimers.push(Retimer {
            codec: C::NAME,
            retime: Box::new(move |frame, shift| {
                if let Some(frame) = C::from_any_mut(frame) {
                    retime(frame, shift);
                }
            }),
        });
        self
    }

    /// Epochs opened so far: one, plus one per discontinuity.
    pub fn epochs(&self) -> usize {
        self.epochs.len()
    }

    fn lane(&mut self, id: TrackId) -> usize {
        if let Some(index) = self.lanes.iter().position(|lane| lane.id == id) {
            return index;
        }
        self.lanes.push(Lane {
            id,
            sparse: false,
            epoch: 0,
            last: None,
            step: 0,
        });
        self.lanes.len() - 1
    }

    /// The offset, in ticks of `source`'s timescale, for a frame of `id`
    /// decoded at `source`.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(track = id.0))
    )]
    fn offset(&mut self, id: TrackId, source: Timestamp, flags: FrameFlags) -> i64 {
        let scale = source.scale();
        if self.epochs.is_empty() {
            let start = Timestamp::from_duration(self.config.start, scale);
            self.epochs
                .push(Timestamp::new(start.ticks() - source.ticks(), scale));
        }
        let latest = self.epochs.len() - 1;
        let max_step = Timestamp::from_duration(self.config.max_step, scale).ticks();
        let index = self.lane(id);
        let lane = &mut self.lanes[index];
        match lane.last {
            // A new track, or a sparse one, rides the current epoch.
            None => lane.epoch = latest,
            Some(_) if lane.sparse => lane.epoch = latest,
            Some((last_source, last_out)) => {
                let step = source.since(last_source);
                if flags.contains(FrameFlags::DISCONTINUITY)
                    || step < 0
                    || step > max_step
                {
                    if lane.epoch < latest {
                        log::debug!(
                            "track {id} followed the timeline into epoch {latest}"
                        );
                        lane.epoch = latest;
                    } else {
                        let splice = last_out.rescale(scale).add_ticks(lane.step.max(1));
                        self.epochs
                            .push(Timestamp::new(splice.ticks() - source.ticks(), scale));
                        lane.epoch = latest + 1;
                        log::info!(
                            "track {id}: timeline discontinuity of {step} ticks, spliced into epoch {}",
                            lane.epoch
                        );
                    }
                } else if step > 0 {
                    lane.step = if lane.step == 0 {
                        step
                    } else {
                        lane.step.min(step)
                    };
                }
            }
        }
        let offset = self.epochs[lane.epoch].rescale(scale).ticks();
        lane.last = Some((source, source.add_ticks(offset)));
        offset
    }
}

impl Stage for Rebase {
    type In = TrackEvent;
    type Out = TrackEvent;

    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<TrackEvent>) {
        match event {
            TrackEvent::Frame(id, mut frame) => {
                let source = frame.dts();
                let offset = self.offset(id, source, frame.flags());
                let (pts, dts) = frame.times_mut();
                *pts = pts.add_ticks(offset);
                if let Some(dts) = dts {
                    *dts = dts.add_ticks(offset);
                }
                if offset != 0 {
                    let shift = Timestamp::new(offset, source.scale());
                    for retimer in &mut self.retimers {
                        (retimer.retime)(&mut frame, shift);
                    }
                }
                out.emit(TrackEvent::Frame(id, frame));
            }
            TrackEvent::Added(info) => {
                let index = self.lane(info.id);
                self.lanes[index].sparse =
                    !matches!(info.kind(), Kind::Video | Kind::Audio);
                out.emit(TrackEvent::Added(info));
            }
            TrackEvent::Removed(id) => {
                self.lanes.retain(|lane| lane.id != id);
                out.emit(TrackEvent::Removed(id));
            }
        }
    }
}

impl Inline for Rebase {}
