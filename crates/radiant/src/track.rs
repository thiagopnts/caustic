//! Reading one track, and the ring of groups every reader of it shares.

use std::any::Any;
use std::collections::VecDeque;
use std::pin::pin;
use std::sync::{Arc, Mutex};

use lumen::codec::Codec;
use lumen::frame::Frame;
use lumen::track::{TrackId, TrackInfo};
use tokio::sync::Notify;

use crate::catalog::CatalogEntry;
use crate::lock;

/// What a reader does when it falls behind.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Lag {
    /// Jump to the newest group once a whole group separates the reader from
    /// it: bounded latency, for viewers and live outputs.
    #[default]
    Live,
    /// Deliver every retained frame, jumping only when the reader's group has
    /// left the retention window: for recorders and transcoders.
    Sequential,
}

/// Why a track reader ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum End {
    /// The broadcast ended.
    Closed,
    /// Its source removed it.
    Removed,
    /// A track of another codec took over its id.
    Replaced,
}

/// A frame handed to a reader.
#[derive(Debug)]
pub struct Delivery<C: Codec> {
    /// The shared frame.
    pub frame: Arc<Frame<C>>,
    /// The group's sequence number.
    pub group: u64,
    /// The frame's position within its group, which is its MoQ object id.
    pub index: u64,
    /// Groups skipped or abandoned since the previous delivery; 0 when none
    /// were.
    pub skipped: u64,
}

/// Reads one typed track.
///
/// A reader takes each group whole, from its first frame, or skips to the
/// next group start: within a group it never sees a hole, so every group it
/// receives is decodable from its start.
pub struct TrackReader<C: Codec> {
    ring: Arc<Ring<C>>,
    cursor: Cursor,
    lag: Lag,
    entry: CatalogEntry,
    end: Option<End>,
}

impl<C: Codec> TrackReader<C> {
    pub(crate) fn new(ring: Arc<Ring<C>>, entry: CatalogEntry, lag: Lag) -> Self {
        // A reader that subscribes before the track's first frame reads from
        // it; one that joins later starts at the newest group.
        let cursor = {
            let state = lock(&ring.state);
            Cursor {
                position: state.groups.is_empty().then_some((state.first_seq, 0)),
                skipped: 0,
            }
        };
        Self {
            ring,
            cursor,
            lag,
            entry,
            end: None,
        }
    }

    /// The track's description when the reader subscribed. Later changes
    /// arrive in-band, as frame configurations, and through the catalog.
    pub fn info(&self) -> &TrackInfo {
        &self.entry.info
    }

    /// The generation of the track this reader follows.
    pub fn generation(&self) -> u64 {
        self.entry.generation
    }

    /// The typed configuration when the reader subscribed, if it was known.
    pub fn config(&self) -> Option<&C::Config> {
        self.entry.info.config::<C>()
    }

    /// The next frame, or `None` once the track has ended and been drained.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(track = self.entry.info.id.0))
    )]
    pub async fn next(&mut self) -> Option<Delivery<C>> {
        loop {
            let mut notified = pin!(self.ring.notify.notified());
            notified.as_mut().enable();
            {
                let state = lock(&self.ring.state);
                if let Some(delivery) = self.cursor.advance(self.lag, &state) {
                    if delivery.skipped > 0 {
                        log::debug!(
                            "a reader of track {} skipped {} groups",
                            self.entry.info.id,
                            delivery.skipped
                        );
                    }
                    return Some(delivery);
                }
                if let Some(end) = state.end {
                    self.end = Some(end);
                    return None;
                }
            }
            notified.await;
        }
    }

    /// Why the track ended, once [`next`](Self::next) has returned `None`.
    pub fn end(&self) -> Option<End> {
        self.end
    }
}

/// Where a reader is, and what it skipped on the way.
#[derive(Default)]
struct Cursor {
    /// The group and index of the next frame to deliver.
    position: Option<(u64, u64)>,
    skipped: u64,
}

impl Cursor {
    fn advance<C: Codec>(
        &mut self,
        lag: Lag,
        state: &RingState<C>,
    ) -> Option<Delivery<C>> {
        let oldest = state.first_seq;
        let newest = oldest + (state.groups.len() as u64).checked_sub(1)?;
        let (mut seq, mut index) = self.position.unwrap_or_else(|| {
            // A new reader starts at the newest group, the latest decodable
            // point, unless that group is no longer whole.
            let whole = state
                .groups
                .back()
                .is_some_and(|group| group.first_index == 0);
            (if whole { newest } else { newest + 1 }, 0)
        });
        if seq < oldest {
            let target = match lag {
                Lag::Live => newest,
                Lag::Sequential => oldest,
            };
            self.skipped += target - seq;
            (seq, index) = (target, 0);
        } else if lag == Lag::Live && seq + 2 <= newest {
            self.skipped += newest - seq;
            (seq, index) = (newest, 0);
        }
        loop {
            let Some(group) = state.groups.get((seq - oldest) as usize) else {
                // The group has not started yet.
                self.position = Some((seq, index));
                return None;
            };
            if index < group.first_index {
                // The group dropped frames this reader has not read: skip to
                // the next group start rather than deliver a hole.
                self.skipped += 1;
                (seq, index) = (seq + 1, 0);
                continue;
            }
            if let Some(frame) = group.frames.get((index - group.first_index) as usize) {
                self.position = Some((seq, index + 1));
                return Some(Delivery {
                    frame: frame.clone(),
                    group: seq,
                    index,
                    skipped: std::mem::take(&mut self.skipped),
                });
            }
            if group.finished && seq < newest {
                (seq, index) = (seq + 1, 0);
                continue;
            }
            self.position = Some((seq, index));
            return None;
        }
    }
}

/// The codec-independent operations of a track's ring, plus recovery of its
/// type.
pub(crate) trait ErasedTrack: Send + Sync + 'static {
    fn end(&self, end: End);
    fn as_any(&self) -> &(dyn Any + Send + Sync);
    fn into_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync>;
}

/// How a track groups and retains its frames.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grouping {
    /// Groups kept.
    pub(crate) retain: usize,
    /// `None`: a group per keyframe. `Some(n)`: a new group at a sync point
    /// once the current one holds `n` frames.
    pub(crate) sync_frames: Option<usize>,
    /// The most frames a group keeps.
    pub(crate) max_frames: usize,
}

/// One track's retained groups, shared by its writer and readers.
pub(crate) struct Ring<C: Codec> {
    id: TrackId,
    state: Mutex<RingState<C>>,
    notify: Notify,
}

struct RingState<C: Codec> {
    /// Sequence number of `groups[0]`.
    first_seq: u64,
    groups: VecDeque<Group<C>>,
    grouping: Grouping,
    end: Option<End>,
}

struct Group<C: Codec> {
    frames: VecDeque<Arc<Frame<C>>>,
    /// The index of `frames[0]` within the group: above zero once the group
    /// outgrew `max_frames` and dropped its oldest frames.
    first_index: u64,
    finished: bool,
}

impl<C: Codec> Group<C> {
    /// Frames written to the group, dropped ones included.
    fn len(&self) -> u64 {
        self.first_index + self.frames.len() as u64
    }
}

impl<C: Codec> Ring<C> {
    pub(crate) fn new(id: TrackId, grouping: Grouping) -> Self {
        Self {
            id,
            state: Mutex::new(RingState {
                first_seq: 0,
                groups: VecDeque::new(),
                grouping: Grouping {
                    retain: grouping.retain.max(1),
                    sync_frames: grouping.sync_frames.map(|n| n.max(1)),
                    max_frames: grouping.max_frames.max(1),
                },
                end: None,
            }),
            notify: Notify::new(),
        }
    }

    /// Appends a frame; a sync point may open a new group. Never blocks.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(track = self.id.0))
    )]
    pub(crate) fn write(&self, frame: Frame<C>) {
        let key = frame.is_key();
        {
            let mut state = lock(&self.state);
            if state.end.is_some() {
                return;
            }
            let grouping = state.grouping;
            let opens_group = match state.groups.back() {
                // Nothing before the first sync point is decodable.
                None => key,
                Some(group) => {
                    key && grouping.sync_frames.is_none_or(|n| group.len() >= n as u64)
                }
            };
            if opens_group {
                if let Some(group) = state.groups.back_mut() {
                    group.finished = true;
                }
                state.groups.push_back(Group {
                    frames: VecDeque::new(),
                    first_index: 0,
                    finished: false,
                });
                while state.groups.len() > grouping.retain {
                    state.groups.pop_front();
                    state.first_seq += 1;
                }
            }
            let seq = state.first_seq + state.groups.len() as u64;
            let Some(group) = state.groups.back_mut() else {
                return;
            };
            if group.frames.len() >= grouping.max_frames {
                if group.first_index == 0 {
                    log::warn!(
                        "track {}: group {} passed {} frames; late joiners wait for the next sync point",
                        self.id,
                        seq - 1,
                        grouping.max_frames
                    );
                }
                group.frames.pop_front();
                group.first_index += 1;
            }
            group.frames.push_back(Arc::new(frame));
        }
        self.notify.notify_waiters();
    }
}

impl<C: Codec> ErasedTrack for Ring<C> {
    fn end(&self, end: End) {
        lock(&self.state).end.get_or_insert(end);
        self.notify.notify_waiters();
    }

    fn as_any(&self) -> &(dyn Any + Send + Sync) {
        self
    }

    fn into_any(self: Arc<Self>) -> Arc<dyn Any + Send + Sync> {
        self
    }
}
