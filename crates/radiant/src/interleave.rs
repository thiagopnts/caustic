//! A broadcast's tracks merged into one stream, in decode order.

use std::collections::VecDeque;
use std::fmt;
use std::pin::pin;
use std::time::Duration;

use lumen::codec::{AnyFrame, Kind};
use lumen::time::Timestamp;
use lumen::track::{TrackEvent, TrackInfo};

use crate::broadcast::BroadcastReader;
use crate::catalog::{CatalogEntry, TrackChange, Tracks};
use crate::track::{End, ErasedReader, Lag, Next};

/// How far the other tracks may run ahead of a track with nothing to
/// deliver before the interleave goes on without it.
const MAX_DELAY: Duration = Duration::from_secs(1);

/// A broadcast's tracks merged into one stream of [`TrackEvent`]s in decode
/// order: what a muxer that writes a single stream, such as a TS output,
/// consumes. See [`BroadcastReader::interleave`].
///
/// It follows the catalog. A track that appears is announced with `Added`
/// before its frames, and a track that leaves is `Removed` once its frames
/// are out; a track that comes back as a new generation is removed, then
/// added again. When the broadcast ends, its tracks are removed together,
/// once every frame is out, so a muxer never drops a track mid-stream that
/// its source kept to the end. A description that changes in place is announced again: a
/// new configuration right before the first frame that carries it, so the
/// frames before keep the old one, and other changes as the catalog reports
/// them.
///
/// A track can be listed and still carry nothing, as a PID a PMT declares
/// can, so lateness is measured in media time: once the other tracks are
/// [`max_delay`](Self::max_delay) ahead of a media track with nothing to
/// deliver, the interleave goes on without it, and a frame it delivers
/// later comes out as soon as it is read. The rule works the same live and
/// offline, where wall time means nothing. Sparse tracks, such as cues, are
/// never waited for, except by a [`Lag::Lossless`] interleave, whose output
/// then depends only on its input.
///
/// A lossless interleave holds every track from the moment it is created,
/// including tracks that appear later, from their first frame.
pub struct Interleave {
    reader: BroadcastReader,
    tracks: Tracks,
    lag: Lag,
    max_delay: Duration,
    /// The hold of a lossless interleave on every track.
    hold: Option<u64>,
    members: Vec<Member>,
    pending: VecDeque<TrackEvent>,
    /// The latest decode time delivered.
    clock: Option<Timestamp>,
}

/// A track the interleave reads.
struct Member {
    entry: CatalogEntry,
    reader: Box<dyn ErasedReader>,
    queue: VecDeque<AnyFrame>,
    /// The decode time of the latest frame read.
    latest: Option<Timestamp>,
    /// Where the interleave was when the track joined: what lateness is
    /// measured from until the track delivers a frame.
    joined: Option<Timestamp>,
    /// What `Added` said, once it went out. A new generation waits for the
    /// old one to drain, so its `Removed` comes first.
    told: Option<TrackInfo>,
    /// Why the track ended, once its reader has said so.
    ended: Option<End>,
}

impl Member {
    /// Reads the track's next frame into the queue; whether there was one.
    fn pull(&mut self) -> bool {
        match self.reader.try_next() {
            Next::Frame(frame) => {
                self.latest = Some(frame.dts());
                self.queue.push_back(frame);
                true
            }
            Next::Pending => false,
            Next::Ended(end) => {
                self.ended = Some(end);
                false
            }
        }
    }

    /// Whether the track is announced and may still deliver.
    fn live(&self) -> bool {
        self.told.is_some() && self.ended.is_none()
    }

    /// Whether the track has ended and every frame of it is out.
    fn drained(&self) -> bool {
        self.ended.is_some() && self.queue.is_empty()
    }

    fn sparse(&self) -> bool {
        !matches!(self.entry.info.kind(), Kind::Video | Kind::Audio)
    }
}

impl Interleave {
    pub(crate) fn new(reader: BroadcastReader, lag: Lag) -> Self {
        let hold = (lag == Lag::Lossless).then(|| reader.hold_all());
        Self {
            tracks: reader.tracks(),
            reader,
            lag,
            max_delay: MAX_DELAY,
            hold,
            members: Vec::new(),
            pending: VecDeque::new(),
            clock: None,
        }
    }

    /// How far the other tracks may run ahead, in media time, of a media
    /// track with nothing to deliver before the interleave goes on without
    /// it; one second by default. A longer delay tolerates sources that
    /// interleave their tracks loosely, and holds more frames meanwhile.
    pub fn max_delay(mut self, delay: Duration) -> Self {
        self.max_delay = delay;
        self
    }

    /// The next event, or `None` once the broadcast has ended and every
    /// frame is out.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
    pub async fn next(&mut self) -> Option<TrackEvent> {
        let shared = self.reader.shared.clone();
        loop {
            let mut changed = pin!(shared.changed.notified());
            changed.as_mut().enable();
            if let Some(event) = self.step() {
                return Some(event);
            }
            if self.tracks.is_closed() && self.members.is_empty() {
                return None;
            }
            changed.await;
        }
    }

    /// The next event if one is ready.
    fn step(&mut self) -> Option<TrackEvent> {
        if let Some(event) = self.pending.pop_front() {
            return Some(event);
        }
        self.follow();
        if let Some(event) = self.pending.pop_front() {
            return Some(event);
        }
        // Tracks waiting to be announced read too, so a lossless one never
        // holds its writer back while its old generation drains.
        for member in &mut self.members {
            if member.ended.is_none() && member.queue.is_empty() {
                member.pull();
            }
        }
        // A track that leaves a broadcast that goes on is removed as soon as
        // its frames are out; those of an ended broadcast wait for every
        // frame.
        let leaving = self
            .members
            .iter()
            .position(|member| member.drained() && member.ended != Some(End::Closed))
            .or_else(|| {
                let all =
                    !self.members.is_empty() && self.members.iter().all(Member::drained);
                all.then_some(0)
            });
        if let Some(index) = leaving {
            let member = self.members.remove(index);
            // A new generation of its id may be announced now, after it.
            self.announce();
            if member.told.is_some() {
                self.pending
                    .push_front(TrackEvent::Removed(member.entry.info.id));
            }
            return self.pending.pop_front();
        }
        self.pick()
    }

    /// Takes in the catalog's changes and new tracks.
    fn follow(&mut self) {
        while let Some(change) = self.tracks.try_next() {
            match change {
                TrackChange::Added(entry) if self.hold.is_none() => {
                    if let Some(reader) = self.reader.open(&entry, self.lag, None) {
                        self.join(entry, reader);
                    }
                }
                TrackChange::Updated(entry) => {
                    if let Some(member) = self.members.iter_mut().find(|member| {
                        member.entry.info.id == entry.info.id
                            && member.entry.generation == entry.generation
                    }) {
                        if let Some(told) = &member.told
                            && announces_now(told, &entry.info)
                        {
                            self.pending
                                .push_back(TrackEvent::Added(entry.info.clone()));
                            member.told = Some(entry.info.clone());
                        }
                        member.entry = entry;
                    }
                }
                // A track's reader ends once its frames are out.
                _ => {}
            }
        }
        // A lossless interleave reads every track opened while it lives;
        // the others, those the catalog lists when they look. The catalog
        // comes first: a writer opens its tracks before it closes the
        // catalog, so once the catalog shows closed, every track it opened
        // is here to take.
        if let Some(hold) = self.hold {
            for (entry, reader) in self.reader.opened(hold, self.lag) {
                self.join(entry, reader);
            }
        }
        self.announce();
    }

    fn join(&mut self, entry: CatalogEntry, reader: Box<dyn ErasedReader>) {
        self.members.push(Member {
            entry,
            reader,
            queue: VecDeque::new(),
            latest: None,
            joined: self.clock,
            told: None,
            ended: None,
        });
    }

    /// Announces the tracks no older generation of their id holds back.
    fn announce(&mut self) {
        for index in 0..self.members.len() {
            let (earlier, rest) = self.members.split_at_mut(index);
            let member = &mut rest[0];
            let id = member.entry.info.id;
            if member.told.is_some()
                || earlier.iter().any(|older| older.entry.info.id == id)
            {
                continue;
            }
            member.told = Some(member.entry.info.clone());
            self.pending
                .push_back(TrackEvent::Added(member.entry.info.clone()));
        }
    }

    /// The earliest frame read, unless a track with nothing to deliver
    /// holds it back.
    fn pick(&mut self) -> Option<TrackEvent> {
        loop {
            let (index, dts) = self
                .members
                .iter()
                .enumerate()
                .filter(|(_, member)| member.told.is_some())
                .filter_map(|(index, member)| {
                    member.queue.front().map(|frame| (index, frame.dts()))
                })
                .min_by_key(|&(_, dts)| dts)?;
            let Some((waiting, threshold)) = self.waiting(dts) else {
                return self.deliver(index);
            };
            // Read on: the track waited for may have a frame now, or the
            // others may run far enough ahead of it.
            if self.members[waiting].pull() || self.members[waiting].ended.is_some() {
                continue;
            }
            if !self.read_ahead(threshold) {
                return None;
            }
        }
    }

    /// The first track that holds back a frame decoded at `dts`, and how far
    /// the others must run for it not to.
    fn waiting(&mut self, dts: Timestamp) -> Option<(usize, Timestamp)> {
        let progress = self.progress();
        let lossless = self.lag == Lag::Lossless;
        let delay = |at: Timestamp| {
            at.add_ticks(Timestamp::from_duration(self.max_delay, at.scale()).ticks())
        };
        self.members
            .iter_mut()
            .enumerate()
            .find_map(|(index, member)| {
                if !member.live()
                    || !member.queue.is_empty()
                    || (member.sparse() && !lossless)
                {
                    return None;
                }
                let threshold = match member.latest {
                    // Its next frame comes after its latest.
                    Some(latest) if dts <= latest => return None,
                    Some(latest) => delay(latest),
                    None => delay(*member.joined.get_or_insert(dts)),
                };
                progress
                    .is_none_or(|progress| progress < threshold)
                    .then_some((index, threshold))
            })
    }

    /// The head frame of track `index`, behind its new description when it
    /// carries a configuration the track was not announced with.
    fn deliver(&mut self, index: usize) -> Option<TrackEvent> {
        let member = &mut self.members[index];
        let frame = member.queue.pop_front()?;
        let dts = frame.dts();
        self.clock = Some(self.clock.map_or(dts, |clock| clock.max(dts)));
        let id = member.entry.info.id;
        if let (Some(params), Some(told)) = (frame.config_params(), &member.told)
            && params != told.params
        {
            let info = TrackInfo {
                params,
                ..told.clone()
            };
            member.told = Some(info.clone());
            self.pending.push_back(TrackEvent::Frame(id, frame));
            return Some(TrackEvent::Added(info));
        }
        Some(TrackEvent::Frame(id, frame))
    }

    /// The latest decode time read on any track.
    fn progress(&self) -> Option<Timestamp> {
        self.members.iter().filter_map(|member| member.latest).max()
    }

    /// Reads a frame from each track in turn until one reaches `threshold`;
    /// whether one did.
    fn read_ahead(&mut self, threshold: Timestamp) -> bool {
        loop {
            if self
                .progress()
                .is_some_and(|progress| progress >= threshold)
            {
                return true;
            }
            let mut read = false;
            for member in &mut self.members {
                if member.ended.is_none() {
                    read |= member.pull();
                }
            }
            if !read {
                return false;
            }
        }
    }
}

/// Whether a catalog update of a track announced as `told` goes out at
/// once: any change but a new configuration of a configured track, which
/// goes out with the frame that carries it.
fn announces_now(told: &TrackInfo, updated: &TrackInfo) -> bool {
    let reconfigured = told.params.is_configured()
        && TrackInfo {
            params: told.params.clone(),
            ..updated.clone()
        } == *told;
    told != updated && !reconfigured
}

impl Drop for Interleave {
    fn drop(&mut self) {
        if let Some(hold) = self.hold {
            self.reader.release_all(hold);
        }
    }
}

impl fmt::Debug for Interleave {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Interleave")
            .field("lag", &self.lag)
            .field("max_delay", &self.max_delay)
            .field("tracks", &self.members.len())
            .finish_non_exhaustive()
    }
}
