//! Creating, writing, and reading a broadcast.

use std::any::Any;
use std::fmt;
use std::marker::PhantomData;
use std::mem::discriminant;
use std::sync::{Arc, Mutex};

use lumen::codec::{AnyFrame, Codec, FrameVisitor, Kind, ParamsVisitor};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Emit;
use lumen::track::{TrackEvent, TrackId, TrackInfo};
use tokio::sync::watch;

use crate::catalog::{Catalog, CatalogEntry, Tracks};
use crate::error::TrackError;
use crate::lock;
use crate::select::{Select, Selection};
use crate::track::{End, ErasedTrack, Grouping, Lag, Ring, TrackReader};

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
        published: Mutex::new(Vec::new()),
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

struct Shared {
    catalog: watch::Sender<Arc<Catalog>>,
    /// The live tracks, for readers to subscribe to. Changed before the
    /// catalog advertises the change.
    published: Mutex<Vec<Published>>,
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
        for published in lock(&self.shared.published).iter_mut() {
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
        if let Some(slot) = self.slots.iter().find(|slot| slot.entry.info.id == id) {
            frame.visit(WriteFrame {
                ring: slot.ring.as_any(),
            });
        }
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
        let ring = entry.info.params.visit(NewRing {
            id: entry.info.id,
            grouping,
        });
        let slot = Published { entry, ring };
        {
            let mut published = lock(&self.shared.published);
            match published
                .iter_mut()
                .find(|p| p.entry.info.id == slot.entry.info.id)
            {
                Some(existing) => *existing = slot.clone(),
                None => published.push(slot.clone()),
            }
        }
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
        self.update_catalog(|catalog| catalog.tracks.retain(|e| e.info.id != id));
        lock(&self.shared.published).retain(|p| p.entry.info.id != id);
        slot.ring.end(End::Removed);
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
        lock(&self.shared.published).clear();
        self.update_catalog(|catalog| {
            catalog.tracks.clear();
            catalog.closed = true;
        });
    }
}

struct NewRing {
    id: TrackId,
    grouping: Grouping,
}

impl ParamsVisitor for NewRing {
    type Output = Arc<dyn ErasedTrack>;

    fn visit<C: Codec>(self, _config: Option<&C::Config>) -> Arc<dyn ErasedTrack> {
        Arc::new(Ring::<C>::new(self.id, self.grouping))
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
    shared: Arc<Shared>,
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
        let published = lock(&self.shared.published)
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
        Ok(TrackReader::new(ring, published.entry, lag))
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
