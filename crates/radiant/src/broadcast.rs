//! Creating, writing, and reading a broadcast.

use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::mem::discriminant;
use std::pin::pin;
use std::sync::{Arc, Mutex};

use lumen::codec::{AnyFrame, Codec, FrameVisitor, Kind, ParamsVisitor};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Emit;
use lumen::track::{TrackEvent, TrackId, TrackInfo};
use tokio::sync::{Notify, watch};

use crate::catalog::{Catalog, CatalogEntry, Tracks};
use crate::error::TrackError;
use crate::interleave::Interleave;
use crate::lock;
use crate::select::{Select, Selection};
use crate::track::{
    End, ErasedReader, ErasedTrack, Grouping, Lag, Ring, TrackReader, new_hold,
};

/// Retention and grouping.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Config {
    /// Groups kept per track for late joiners and lagging readers.
    pub retain_groups: usize,
    /// Frames per group on tracks where every frame is a sync point (audio,
    /// text, data). Video groups always start at keyframes.
    pub sync_group_frames: usize,
    /// The most frames a group keeps. A group that grows past it, because a
    /// stream's keyframes are too far apart, drops its oldest frames. Readers
    /// it leaves behind skip to the next group, and late joiners wait for the
    /// next sync point, so nobody receives a truncated group.
    pub max_group_frames: usize,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            retain_groups: 4,
            sync_group_frames: 24,
            max_group_frames: 1_024,
        }
    }
}

/// Creates a broadcast: one writer, any number of readers.
pub fn broadcast(config: Config) -> (BroadcastWriter, BroadcastReader) {
    let shared = Arc::new(Shared {
        catalog: watch::Sender::new(Arc::new(Catalog::default())),
        registry: Mutex::new(Registry::default()),
        changed: Notify::new(),
        drained: Arc::new(Notify::new()),
    });
    let writer = BroadcastWriter {
        shared: shared.clone(),
        slots: Vec::new(),
        config,
        generations: 0,
        broken: Vec::new(),
    };
    (writer, BroadcastReader { shared })
}

pub(crate) struct Shared {
    catalog: watch::Sender<Arc<Catalog>>,
    registry: Mutex<Registry>,
    /// Told on every write and track change: what interleaves wait on.
    pub(crate) changed: Notify,
    /// Told when lossless readers stop holding a track past its retention.
    drained: Arc<Notify>,
}

/// The live tracks, for readers to subscribe to, and the holds every new
/// track keeps. Changed before the catalog advertises a change.
#[derive(Default)]
struct Registry {
    tracks: Vec<Published>,
    /// The lossless interleaves, which hold each track from its first frame.
    holds: Vec<Hold>,
}

/// A lossless interleave's hold, and the tracks opened since it last
/// looked: it reads each of them, even one that ended before it looked.
struct Hold {
    id: u64,
    opened: Vec<Published>,
}

impl Shared {
    /// Waits until no lossless reader holds a track past its retention.
    async fn ready(&self) {
        loop {
            let mut drained = pin!(self.drained.notified());
            drained.as_mut().enable();
            let backlogged = lock(&self.registry)
                .tracks
                .iter()
                .any(|track| track.ring.backlogged());
            if !backlogged {
                return;
            }
            drained.await;
        }
    }
}

#[derive(Clone)]
struct Published {
    entry: CatalogEntry,
    ring: Arc<dyn ErasedTrack>,
}

/// The producing side of a broadcast, and the owner of its track lifecycles.
///
/// It accepts a demuxer's [`TrackEvent`] stream directly (it is an [`Emit`]
/// target), or typed tracks through [`create_track`](Self::create_track).
/// Tracks change only through those events; nothing times out. Writing never
/// blocks. Dropping the writer ends the broadcast.
pub struct BroadcastWriter {
    shared: Arc<Shared>,
    slots: Vec<Published>,
    config: Config,
    generations: u64,
    /// Tracks whose next frame follows a break in the source.
    broken: Vec<TrackId>,
}

impl BroadcastWriter {
    /// Announces `info` as a `C` track and returns a typed handle for writing
    /// to it.
    pub fn create_track<C: Codec>(
        &mut self,
        info: TrackInfo,
    ) -> Result<TrackHandle<C>, TrackError> {
        if !info.is::<C>() {
            return Err(TrackError::CodecMismatch {
                track: info.id,
                expected: C::NAME,
                found: info.params.name(),
            });
        }
        let id = info.id;
        self.announce(info);
        Ok(TrackHandle {
            id,
            _codec: PhantomData,
        })
    }

    /// Appends a frame to a typed track; a sync point may open a new group.
    /// Never blocks.
    pub fn write<C: Codec>(&mut self, track: &TrackHandle<C>, frame: Frame<C>) {
        self.write_any(track.id, C::into_any(frame));
    }

    /// Waits until no [`Lag::Lossless`] reader holds a track past its
    /// retention; at once when none does.
    ///
    /// A source that waits for this before each read, as file inputs do,
    /// never makes a lossless reader skip, and holds no more than a read's
    /// worth of frames past the retention. Writing itself never blocks.
    pub async fn ready(&self) {
        self.shared.ready().await;
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(track = info.id.0, codec = info.params.name())
        )
    )]
    fn announce(&mut self, mut info: TrackInfo) {
        let Some(index) = self.position(info.id) else {
            let slot = self.open(info);
            self.slots.push(slot);
            return;
        };
        let current = &self.slots[index].entry.info;
        if discriminant(&current.params) != discriminant(&info.params) {
            log::debug!(
                "track {}: {} replaced by {}",
                info.id,
                current.params.name(),
                info.params.name()
            );
            self.slots[index].ring.end(End::Replaced);
            self.mend(info.id);
            let slot = self.open(info);
            self.slots[index] = slot;
            return;
        }
        if !info.params.is_configured() && current.params.is_configured() {
            // A table that declares the track again never erases the
            // configuration its frames revealed.
            info.params = current.params.clone();
        }
        if *current == info {
            return;
        }
        log::debug!("track {} updated", info.id);
        let entry = CatalogEntry {
            info,
            generation: self.slots[index].entry.generation,
        };
        self.slots[index].entry = entry.clone();
        for published in lock(&self.shared.registry).tracks.iter_mut() {
            if published.entry.info.id == entry.info.id {
                published.entry = entry.clone();
            }
        }
        self.update_catalog(|catalog| {
            if let Some(slot) = catalog
                .tracks
                .iter_mut()
                .find(|e| e.info.id == entry.info.id)
            {
                *slot = entry;
            }
        });
    }

    fn write_any(&mut self, id: TrackId, mut frame: AnyFrame) {
        if let Some(index) = self.broken.iter().position(|&broken| broken == id) {
            self.broken.swap_remove(index);
            *frame.flags_mut() |= FrameFlags::DISCONTINUITY;
        }
        // A frame for a track never announced, or already removed, has no
        // description to go by.
        let Some(index) = self.position(id) else {
            return;
        };
        // A configuration a frame reveals describes its track from then on,
        // for readers that join later.
        let current = &self.slots[index].entry.info;
        if let Some(params) = frame.config_params()
            && discriminant(&params) == discriminant(&current.params)
            && params != current.params
        {
            let info = TrackInfo {
                params,
                ..current.clone()
            };
            self.announce(info);
        }
        frame.visit(WriteFrame {
            ring: self.slots[index].ring.as_any(),
        });
        self.shared.changed.notify_waiters();
    }

    /// Creates the ring for `info` as a new generation and advertises it, in
    /// place of any track with the same id.
    fn open(&mut self, info: TrackInfo) -> Published {
        self.generations += 1;
        let entry = CatalogEntry {
            info,
            generation: self.generations,
        };
        let grouping = Grouping {
            retain: self.config.retain_groups,
            sync_frames: match entry.info.kind() {
                Kind::Video => None,
                _ => Some(self.config.sync_group_frames),
            },
            max_frames: self.config.max_group_frames,
        };
        log::debug!(
            "track {} added as {}",
            entry.info.id,
            entry.info.params.name()
        );
        let slot = {
            let mut registry = lock(&self.shared.registry);
            let holds: Vec<u64> = registry.holds.iter().map(|hold| hold.id).collect();
            let ring = entry.info.params.visit(NewRing {
                id: entry.info.id,
                grouping,
                holds: &holds,
                drained: self.shared.drained.clone(),
            });
            let slot = Published { entry, ring };
            for hold in &mut registry.holds {
                hold.opened.push(slot.clone());
            }
            match registry
                .tracks
                .iter_mut()
                .find(|p| p.entry.info.id == slot.entry.info.id)
            {
                Some(existing) => *existing = slot.clone(),
                None => registry.tracks.push(slot.clone()),
            }
            slot
        };
        let advertised = slot.entry.clone();
        self.update_catalog(|catalog| {
            match catalog
                .tracks
                .iter_mut()
                .find(|e| e.info.id == advertised.info.id)
            {
                Some(existing) => *existing = advertised,
                None => catalog.tracks.push(advertised),
            }
        });
        slot
    }

    fn remove(&mut self, id: TrackId) {
        let Some(index) = self.position(id) else {
            return;
        };
        log::debug!("track {id} removed");
        let slot = self.slots.remove(index);
        self.mend(id);
        lock(&self.shared.registry)
            .tracks
            .retain(|p| p.entry.info.id != id);
        // Ended before the catalog change wakes the interleaves, which read
        // the ring when it does.
        slot.ring.end(End::Removed);
        self.update_catalog(|catalog| catalog.tracks.retain(|e| e.info.id != id));
        self.shared.drained.notify_waiters();
    }

    /// Forgets a break for a track that ended before its next frame: the
    /// generation that may take its id has nothing to continue.
    fn mend(&mut self, id: TrackId) {
        self.broken.retain(|&broken| broken != id);
    }

    fn position(&self, id: TrackId) -> Option<usize> {
        self.slots.iter().position(|slot| slot.entry.info.id == id)
    }

    fn update_catalog(&self, change: impl FnOnce(&mut Catalog)) {
        self.shared.catalog.send_modify(|catalog| {
            let catalog = Arc::make_mut(catalog);
            change(catalog);
            catalog.version += 1;
        });
        self.shared.changed.notify_waiters();
    }
}

impl Emit<TrackEvent> for BroadcastWriter {
    fn emit(&mut self, event: TrackEvent) {
        match event {
            TrackEvent::Added(info) => self.announce(info),
            TrackEvent::Removed(id) => self.remove(id),
            TrackEvent::Frame(id, frame) => self.write_any(id, frame),
            // The source broke off: each track's next frame says so.
            TrackEvent::Discontinuity => {
                self.broken = self.slots.iter().map(|slot| slot.entry.info.id).collect();
            }
            other => log::debug!("ignoring an unknown track event: {other:?}"),
        }
    }
}

impl Drop for BroadcastWriter {
    fn drop(&mut self) {
        for slot in &self.slots {
            slot.ring.end(End::Closed);
        }
        lock(&self.shared.registry).tracks.clear();
        self.update_catalog(|catalog| {
            catalog.tracks.clear();
            catalog.closed = true;
        });
        self.shared.drained.notify_waiters();
    }
}

struct NewRing<'a> {
    id: TrackId,
    grouping: Grouping,
    holds: &'a [u64],
    drained: Arc<Notify>,
}

impl ParamsVisitor for NewRing<'_> {
    type Output = Arc<dyn ErasedTrack>;

    fn visit<C: Codec>(self, _config: Option<&C::Config>) -> Arc<dyn ErasedTrack> {
        Arc::new(Ring::<C>::new(
            self.id,
            self.grouping,
            self.holds,
            self.drained,
        ))
    }
}

struct OpenReader {
    ring: Arc<dyn ErasedTrack>,
    entry: CatalogEntry,
    lag: Lag,
    hold: Option<u64>,
}

impl ParamsVisitor for OpenReader {
    type Output = Option<Box<dyn ErasedReader>>;

    fn visit<C: Codec>(self, _config: Option<&C::Config>) -> Self::Output {
        let ring = self.ring.into_any().downcast::<Ring<C>>().ok()?;
        Some(Box::new(TrackReader::new(
            ring, self.entry, self.lag, self.hold,
        )))
    }
}

struct WriteFrame<'a> {
    ring: &'a (dyn Any + Send + Sync),
}

impl FrameVisitor for WriteFrame<'_> {
    type Output = ();

    fn visit<C: Codec>(self, frame: Frame<C>) {
        if let Some(ring) = self.ring.downcast_ref::<Ring<C>>() {
            ring.write(frame);
        }
    }
}

/// A typed handle for writing one track through its [`BroadcastWriter`].
pub struct TrackHandle<C: Codec> {
    id: TrackId,
    _codec: PhantomData<fn() -> C>,
}

impl<C: Codec> TrackHandle<C> {
    /// The track's id.
    pub fn id(&self) -> TrackId {
        self.id
    }
}

impl<C: Codec> Clone for TrackHandle<C> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C: Codec> Copy for TrackHandle<C> {}

impl<C: Codec> fmt::Debug for TrackHandle<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TrackHandle")
            .field("codec", &C::NAME)
            .field("id", &self.id)
            .finish()
    }
}

/// The consuming side of a broadcast; cheap to clone.
#[derive(Clone)]
pub struct BroadcastReader {
    pub(crate) shared: Arc<Shared>,
}

impl fmt::Debug for BroadcastReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let catalog = self.shared.catalog.borrow();
        f.debug_struct("BroadcastReader")
            .field("tracks", &catalog.tracks.len())
            .field("closed", &catalog.closed)
            .finish()
    }
}

impl BroadcastReader {
    /// The catalog, observable for changes.
    pub fn catalog(&self) -> watch::Receiver<Arc<Catalog>> {
        self.shared.catalog.subscribe()
    }

    /// The catalog as a stream of changes, starting with every current track
    /// as added.
    pub fn tracks(&self) -> Tracks {
        Tracks::new(self.shared.catalog.subscribe())
    }

    /// Reads track `id` as a `C` track.
    pub fn track<C: Codec>(
        &self,
        id: TrackId,
        lag: Lag,
    ) -> Result<TrackReader<C>, TrackError> {
        let published = lock(&self.shared.registry)
            .tracks
            .iter()
            .find(|p| p.entry.info.id == id)
            .cloned()
            .ok_or(TrackError::Unknown(id))?;
        let found = published.entry.info.params.name();
        let ring = published
            .ring
            .into_any()
            .downcast::<Ring<C>>()
            .map_err(|_| TrackError::CodecMismatch {
                track: id,
                expected: C::NAME,
                found,
            })?;
        Ok(TrackReader::new(ring, published.entry, lag, None))
    }

    /// Every track merged into one stream of track events in decode order,
    /// read with `lag`: what a muxer such as a TS output consumes. See
    /// [`Interleave`].
    pub fn interleave(&self, lag: Lag) -> Interleave {
        Interleave::new(self.clone(), lag)
    }

    /// A reader of the track `entry` describes, of any codec, if that
    /// generation is still published.
    pub(crate) fn open(
        &self,
        entry: &CatalogEntry,
        lag: Lag,
        hold: Option<u64>,
    ) -> Option<Box<dyn ErasedReader>> {
        let published = lock(&self.shared.registry)
            .tracks
            .iter()
            .find(|p| {
                p.entry.info.id == entry.info.id && p.entry.generation == entry.generation
            })
            .cloned()?;
        let Published { entry, ring } = published;
        let params = entry.info.params.clone();
        params.visit(OpenReader {
            ring,
            entry,
            lag,
            hold,
        })
    }

    /// A new hold that every track keeps from now on: those published now
    /// from their oldest whole group, and those to come from their first
    /// frame. [`opened`](Self::opened) hands them over.
    pub(crate) fn hold_all(&self) -> u64 {
        let id = new_hold();
        let mut registry = lock(&self.shared.registry);
        for track in &registry.tracks {
            track.ring.hold(id);
        }
        let opened = registry.tracks.clone();
        registry.holds.push(Hold { id, opened });
        id
    }

    /// Readers of the tracks opened since `hold` last looked, each taking
    /// the hold over, with their current descriptions.
    pub(crate) fn opened(
        &self,
        hold: u64,
        lag: Lag,
    ) -> Vec<(CatalogEntry, Box<dyn ErasedReader>)> {
        let opened = {
            let mut registry = lock(&self.shared.registry);
            let Registry { tracks, holds } = &mut *registry;
            let Some(held) = holds.iter_mut().find(|held| held.id == hold) else {
                return Vec::new();
            };
            let mut opened = std::mem::take(&mut held.opened);
            // A description updated in place since.
            for track in &mut opened {
                if let Some(current) = tracks
                    .iter()
                    .find(|current| Arc::ptr_eq(&current.ring, &track.ring))
                {
                    track.entry = current.entry.clone();
                }
            }
            opened
        };
        opened
            .into_iter()
            .filter_map(|Published { entry, ring }| {
                let params = entry.info.params.clone();
                let reader = params.visit(OpenReader {
                    ring,
                    entry: entry.clone(),
                    lag,
                    hold: Some(hold),
                })?;
                Some((entry, reader))
            })
            .collect()
    }

    /// Lets go of a hold from [`hold_all`](Self::hold_all).
    pub(crate) fn release_all(&self, hold: u64) {
        let opened = {
            let mut registry = lock(&self.shared.registry);
            let index = registry.holds.iter().position(|held| held.id == hold);
            let opened = index.map(|index| registry.holds.remove(index).opened);
            for track in &registry.tracks {
                track.ring.release(hold);
            }
            opened
        };
        // Tracks that ended before the interleave took them.
        for track in opened.into_iter().flatten() {
            track.ring.release(hold);
        }
    }

    /// Waits until no lossless reader holds a track past its retention.
    pub(crate) async fn ready(&self) {
        self.shared.ready().await;
    }

    /// Destructures the current catalog into typed readers; see [`Select`].
    pub fn select<T: Select>(&self) -> Result<T, TrackError> {
        self.select_with(Lag::default())
    }

    /// [`select`](Self::select) with an explicit lag policy for every reader.
    pub fn select_with<T: Select>(&self, lag: Lag) -> Result<T, TrackError> {
        T::select(&mut self.selection(lag))
    }

    /// A selection over the current catalog, for claiming step by step.
    pub fn selection(&self, lag: Lag) -> Selection<'_> {
        let tracks = self
            .shared
            .catalog
            .borrow()
            .tracks
            .iter()
            .map(|entry| entry.info.clone())
            .collect();
        Selection::new(self, tracks, lag)
    }
}
