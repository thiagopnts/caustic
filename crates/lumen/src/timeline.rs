//! One continuous timeline per broadcast, whatever its sources do.
//!
//! [`Rebase`] runs as the last inline stage of an input, where it sees every
//! track. All tracks share one offset per *epoch*, so A/V sync survives. A
//! discontinuity opens a new epoch whose offset splices that track in right
//! after its previous frame, decoded and presented. A discontinuity is a track's decode time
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
//! A source that breaks off and resumes, as on a reconnect, says so with
//! [`TrackEvent::Discontinuity`]. The first frame after it opens an epoch,
//! whichever its track, spliced where the timeline's media ends: it decodes
//! a frame after each media track's latest decode, and presents a frame
//! after its latest presentation, which reordered video holds past its
//! decode. Every other track joins that epoch with its next frame. So the
//! timeline continues, without a frame of the new session overlapping one of
//! the old, even when the new session's first frame belongs to a track the
//! old one did not have. A cue that opens the epoch knows nothing of the
//! reorder delay of the media behind it, which may then resume a frame or
//! two later than a media frame would have put them.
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
    /// A [`TrackEvent::Discontinuity`] came: the next frame opens an epoch.
    broken: bool,
    /// The latest rebased decode time of a media track, even one that has
    /// left: a break splices the timeline after it.
    latest: Option<Timestamp>,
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
    /// The latest rebased presentation time, which reordered frames hold
    /// past their decode times.
    presented: Option<Timestamp>,
    /// The shortest forward step seen, in ticks: how far after its previous
    /// frame this track is spliced when it opens an epoch. The shortest, so
    /// a gap from lost frames does not stretch the splice.
    step: i64,
    /// A break opened an epoch since this track's last frame: its next
    /// frame joins it.
    rejoin: bool,
}

impl Rebase {
    /// A rebaser with no history.
    pub fn new(config: RebaseConfig) -> Self {
        Self {
            config,
            epochs: Vec::new(),
            lanes: Vec::new(),
            retimers: Vec::new(),
            broken: false,
            latest: None,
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
            presented: None,
            step: 0,
            rejoin: false,
        });
        self.lanes.len() - 1
    }

    /// The offset, in ticks of `source`'s timescale, for a frame of `id`
    /// decoded at `source` and presented at `pts`.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(track = id.0))
    )]
    fn offset(
        &mut self,
        id: TrackId,
        source: Timestamp,
        pts: Timestamp,
        flags: FrameFlags,
    ) -> i64 {
        let scale = source.scale();
        if self.epochs.is_empty() {
            let start = Timestamp::from_duration(self.config.start, scale);
            self.epochs
                .push(Timestamp::new(start.ticks() - source.ticks(), scale));
        }
        let index = self.lane(id);
        if std::mem::take(&mut self.broken) {
            // Where the media ends: a frame after each media track's latest,
            // decoded and presented. A sparse track's long steps say nothing
            // about a frame's length, so cues do not count.
            let after = self
                .latest
                .map(|latest| latest.rescale(scale).ticks() + 1 - source.ticks());
            let offset = self
                .lanes
                .iter()
                .filter(|lane| !lane.sparse)
                .filter_map(|lane| lane.after(source, pts))
                .chain(after)
                .max()
                .unwrap_or_else(|| {
                    Timestamp::from_duration(self.config.start, scale).ticks()
                        - source.ticks()
                });
            self.epochs.push(Timestamp::new(offset, scale));
            for lane in &mut self.lanes {
                lane.rejoin = true;
            }
            log::info!(
                "timeline break: track {id} opened epoch {}",
                self.epochs.len() - 1
            );
        }
        let latest = self.epochs.len() - 1;
        let max_step = Timestamp::from_duration(self.config.max_step, scale).ticks();
        let lane = &mut self.lanes[index];
        if std::mem::take(&mut lane.rejoin) {
            lane.epoch = latest;
        } else {
            lane.place(&mut self.epochs, source, pts, flags, max_step);
        }
        let offset = self.epochs[lane.epoch].rescale(scale).ticks();
        let out = source.add_ticks(offset);
        lane.last = Some((source, out));
        let presented = pts.add_ticks(offset);
        lane.presented = Some(lane.presented.map_or(presented, |at| at.max(presented)));
        if !lane.sparse {
            self.latest = Some(self.latest.map_or(out, |latest| latest.max(out)));
        }
        offset
    }
}

impl Lane {
    /// The least offset, in ticks of `source`'s timescale, that has a frame
    /// decoded at `source` and presented at `pts` come a frame after this
    /// track's latest, both ways.
    fn after(&self, source: Timestamp, pts: Timestamp) -> Option<i64> {
        let scale = source.scale();
        let (_, last) = self.last?;
        let step = self.step.max(1);
        let decoded = last.add_ticks(step).rescale(scale).ticks() - source.ticks();
        let presented = self.presented.map_or(decoded, |presented| {
            presented.add_ticks(step).rescale(scale).ticks() - pts.rescale(scale).ticks()
        });
        Some(decoded.max(presented))
    }

    /// Places this track's frame decoded at `source` and presented at `pts`
    /// in an epoch: the current one, the latest when it crosses a
    /// discontinuity another track crossed first, or a new one it opens.
    fn place(
        &mut self,
        epochs: &mut Vec<Timestamp>,
        source: Timestamp,
        pts: Timestamp,
        flags: FrameFlags,
        max_step: i64,
    ) {
        let (id, scale, latest) = (self.id, source.scale(), epochs.len() - 1);
        match self.last {
            // A new track, or a sparse one, rides the current epoch.
            None => self.epoch = latest,
            Some(_) if self.sparse => self.epoch = latest,
            Some((last_source, _)) => {
                let step = source.since(last_source);
                if flags.contains(FrameFlags::DISCONTINUITY)
                    || step < 0
                    || step > max_step
                {
                    if self.epoch < latest {
                        log::debug!(
                            "track {id} followed the timeline into epoch {latest}"
                        );
                        self.epoch = latest;
                    } else {
                        let offset = self.after(source, pts).unwrap_or_default();
                        epochs.push(Timestamp::new(offset, scale));
                        self.epoch = latest + 1;
                        log::info!(
                            "track {id}: timeline discontinuity of {step} ticks, spliced into epoch {}",
                            self.epoch
                        );
                    }
                } else if step > 0 {
                    self.step = if self.step == 0 {
                        step
                    } else {
                        self.step.min(step)
                    };
                }
            }
        }
    }
}

impl Stage for Rebase {
    type In = TrackEvent;
    type Out = TrackEvent;

    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<TrackEvent>) {
        match event {
            TrackEvent::Frame(id, mut frame) => {
                let (source, pts) = (frame.dts(), frame.pts());
                let offset = self.offset(id, source, pts, frame.flags());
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
            TrackEvent::Discontinuity => {
                // Before the first frame, there is nothing to splice.
                self.broken = !self.epochs.is_empty();
                out.emit(TrackEvent::Discontinuity);
            }
        }
    }
}

impl Inline for Rebase {}
