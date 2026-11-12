//! Named broadcasts, and the sessions that publish them.
//!
//! A [`Hub`] maps names to broadcasts. A source publishes a name for the
//! length of its session through a [`Publisher`], which owns nothing that
//! outlives the session: the broadcast, its rebaser, and so its timeline
//! belong to the hub. So a reconnecting publisher can take its broadcast
//! back with readers still connected, when [`Disconnect::Keep`] says so.

use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Weak};

use lumen::stage::{Emit, Stage};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackInfo};
use tokio::sync::watch;

use crate::broadcast::{BroadcastReader, BroadcastWriter, Config, broadcast};
use crate::error::PublishError;
use crate::lock;

/// Who may publish a name that already has a publisher.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Publish {
    /// One publisher per name: a second one is refused while the first is
    /// connected.
    #[default]
    Reject,
    /// The newest publisher takes the broadcast over; the previous one is
    /// told it was replaced, and its writes are ignored from then on.
    Replace,
}

/// What a publisher's departure does to its broadcast.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Disconnect {
    /// The broadcast ends with its publisher's session.
    #[default]
    End,
    /// The broadcast stays, its readers connected, until a new session for
    /// its name takes it over or [`Hub::end`] ends it. Nothing expires on its
    /// own.
    Keep,
}

/// How a hub treats publishers and their broadcasts.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct HubConfig {
    /// Who may publish a name that already has a publisher.
    pub publish: Publish,
    /// What a publisher's departure does to its broadcast.
    pub disconnect: Disconnect,
    /// Retention and grouping for every broadcast.
    pub broadcast: Config,
}

/// Builds the rebaser of each new broadcast.
type Timeline = dyn Fn() -> Rebase + Send + Sync;

/// Named broadcasts and their publishers; cheap to clone.
#[derive(Clone)]
pub struct Hub {
    shared: Arc<Shared>,
}

struct Shared {
    config: HubConfig,
    timeline: Box<Timeline>,
    state: Mutex<State>,
    listing: watch::Sender<Arc<Listing>>,
    sessions: AtomicU64,
}

#[derive(Default)]
struct State {
    broadcasts: HashMap<String, Listed>,
    generations: u64,
    closed: bool,
}

/// A broadcast as the hub lists it.
struct Listed {
    entry: Arc<Mutex<Entry>>,
    reader: BroadcastReader,
    generation: u64,
}

/// What outlives a broadcast's sessions.
struct Entry {
    /// `None` once the broadcast has ended.
    writer: Option<BroadcastWriter>,
    rebase: Rebase,
    /// The session publishing now, if any.
    session: watch::Sender<Option<u64>>,
    /// Whether a session has published the broadcast yet: the first one,
    /// after a subscriber opened it, continues nothing.
    published: bool,
}

/// The broadcasts a hub lists, for its watchers.
#[derive(Clone, Default)]
struct Listing {
    broadcasts: Vec<(String, u64, BroadcastReader)>,
    closed: bool,
}

impl Hub {
    /// A hub with no broadcasts, whose broadcasts start their timelines at
    /// the default [`RebaseConfig`].
    pub fn new(config: HubConfig) -> Self {
        Self::with_timeline(config, || Rebase::new(RebaseConfig::default()))
    }

    /// A hub that builds each new broadcast's rebaser with `timeline`, for
    /// its configuration and payload hooks, such as SCTE-35 retiming.
    pub fn with_timeline(
        config: HubConfig,
        timeline: impl Fn() -> Rebase + Send + Sync + 'static,
    ) -> Self {
        Self {
            shared: Arc::new(Shared {
                config,
                timeline: Box::new(timeline),
                state: Mutex::new(State::default()),
                listing: watch::Sender::new(Arc::default()),
                sessions: AtomicU64::new(0),
            }),
        }
    }

    /// How this hub treats publishers and their broadcasts.
    pub fn config(&self) -> &HubConfig {
        &self.shared.config
    }

    /// Starts a session publishing `name`: a new broadcast, or a takeover
    /// of one that is waiting for its publisher or, under
    /// [`Publish::Replace`], has one.
    ///
    /// A takeover starts a new timeline epoch, as a reconnect does, and
    /// flags each track's next frame `DISCONTINUITY`.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "debug", skip(self)))]
    pub fn publish(&self, name: &str) -> Result<Publisher, PublishError> {
        let session = self.shared.sessions.fetch_add(1, Ordering::Relaxed) + 1;
        let mut state = lock(&self.shared.state);
        if state.closed {
            return Err(PublishError::Closed);
        }
        if let Some(listed) = state.broadcasts.get(name) {
            let entry = listed.entry.clone();
            let reader = listed.reader.clone();
            let mut guard = lock(&entry);
            if guard.writer.is_some() {
                let current = *guard.session.borrow();
                if current.is_some() && self.shared.config.publish == Publish::Reject {
                    return Err(PublishError::Taken(name.to_string()));
                }
                let takeover = guard.published;
                match (current, takeover) {
                    (Some(_), _) => {
                        log::info!("a new session replaced the publisher of {name}")
                    }
                    (None, true) => log::info!("a new session took {name} back"),
                    (None, false) => log::info!("broadcast {name} started"),
                }
                guard.session.send_replace(Some(session));
                guard.published = true;
                let Entry { rebase, writer, .. } = &mut *guard;
                if let Some(writer) = writer
                    && takeover
                {
                    rebase.push(TrackEvent::Discontinuity, writer);
                }
                drop(guard);
                return Ok(self.publisher(name, entry, reader, session, takeover));
            }
        }

        let (entry, reader) = self.open(&mut state, name, Some(session));
        log::info!("broadcast {name} started");
        Ok(self.publisher(name, entry, reader, session, false))
    }

    /// The broadcast published as `name`, or else a new one that waits for
    /// its first publisher, so readers can attach before its first frame is
    /// written, as a lossless output must. That first publisher continues
    /// nothing, so no discontinuity is marked. `None` once the hub has
    /// closed.
    ///
    /// The new broadcast is listed like any other, and lasts until a
    /// publisher's departure ends it, as the hub's [`Disconnect`] policy
    /// says, or [`end`](Self::end) or [`close`](Self::close) does.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "debug", skip(self)))]
    pub fn subscribe(&self, name: &str) -> Option<BroadcastReader> {
        let mut state = lock(&self.shared.state);
        if state.closed {
            return None;
        }
        if let Some(listed) = state.broadcasts.get(name) {
            return Some(listed.reader.clone());
        }
        let (_, reader) = self.open(&mut state, name, None);
        log::info!("broadcast {name} waits for its first publisher");
        Some(reader)
    }

    /// Lists a new broadcast as `name`, published by `session` if any.
    fn open(
        &self,
        state: &mut State,
        name: &str,
        session: Option<u64>,
    ) -> (Arc<Mutex<Entry>>, BroadcastReader) {
        let (writer, reader) = broadcast(self.shared.config.broadcast);
        let entry = Arc::new(Mutex::new(Entry {
            writer: Some(writer),
            rebase: (self.shared.timeline)(),
            session: watch::Sender::new(session),
            published: session.is_some(),
        }));
        state.generations += 1;
        state.broadcasts.insert(
            name.to_string(),
            Listed {
                entry: entry.clone(),
                reader: reader.clone(),
                generation: state.generations,
            },
        );
        self.shared.relist(state);
        (entry, reader)
    }

    fn publisher(
        &self,
        name: &str,
        entry: Arc<Mutex<Entry>>,
        reader: BroadcastReader,
        session: u64,
        resumed: bool,
    ) -> Publisher {
        let sessions = lock(&entry).session.subscribe();
        Publisher {
            hub: Arc::downgrade(&self.shared),
            entry,
            reader,
            name: name.to_string(),
            session,
            sessions,
            resumed,
            disconnect: self.shared.config.disconnect,
        }
    }

    /// The broadcast published as `name`, if there is one.
    pub fn get(&self, name: &str) -> Option<BroadcastReader> {
        let state = lock(&self.shared.state);
        state
            .broadcasts
            .get(name)
            .map(|listed| listed.reader.clone())
    }

    /// The names of the broadcasts, sorted.
    pub fn names(&self) -> Vec<String> {
        let state = lock(&self.shared.state);
        let mut names: Vec<String> = state.broadcasts.keys().cloned().collect();
        names.sort();
        names
    }

    /// The broadcasts as they start and end, starting with every current one
    /// as started: what an output follows to serve them all.
    pub fn watch(&self) -> HubEvents {
        HubEvents {
            listing: self.shared.listing.subscribe(),
            known: Vec::new(),
            pending: VecDeque::new(),
            primed: false,
            done: false,
        }
    }

    /// Ends broadcast `name`, published or kept; `false` when there is none.
    pub fn end(&self, name: &str) -> bool {
        let listed = {
            let mut state = lock(&self.shared.state);
            let listed = state.broadcasts.remove(name);
            if listed.is_some() {
                self.shared.relist(&state);
            }
            listed
        };
        let Some(listed) = listed else {
            return false;
        };
        log::info!("broadcast {name} ended");
        drop(close(&listed.entry));
        true
    }

    /// Ends every broadcast and refuses new publishers, as on shutdown.
    pub fn close(&self) {
        let listed: Vec<Listed> = {
            let mut state = lock(&self.shared.state);
            state.closed = true;
            let listed = state.broadcasts.drain().map(|(_, listed)| listed).collect();
            self.shared.relist(&state);
            listed
        };
        if !listed.is_empty() {
            log::info!("ending {} broadcasts", listed.len());
        }
        for listed in listed {
            drop(close(&listed.entry));
        }
    }
}

impl fmt::Debug for Hub {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hub")
            .field("config", &self.shared.config)
            .field("names", &self.names())
            .finish_non_exhaustive()
    }
}

impl Shared {
    /// Advertises the current broadcasts to watchers.
    fn relist(&self, state: &State) {
        let mut broadcasts: Vec<_> = state
            .broadcasts
            .iter()
            .map(|(name, listed)| {
                (name.clone(), listed.generation, listed.reader.clone())
            })
            .collect();
        broadcasts.sort_by_key(|(_, generation, _)| *generation);
        self.listing.send_replace(Arc::new(Listing {
            broadcasts,
            closed: state.closed,
        }));
    }

    /// Drops `name` from the listing, if `entry` is still what it lists.
    fn forget(&self, name: &str, entry: &Arc<Mutex<Entry>>) {
        let mut state = lock(&self.state);
        let listed = state
            .broadcasts
            .get(name)
            .is_some_and(|listed| Arc::ptr_eq(&listed.entry, entry));
        if listed {
            state.broadcasts.remove(name);
            self.relist(&state);
        }
    }
}

/// Ends an entry's sessions and takes its writer, for the caller to drop
/// outside the lock: dropping it ends the broadcast.
fn close(entry: &Mutex<Entry>) -> Option<BroadcastWriter> {
    let mut entry = lock(entry);
    entry.session.send_replace(None);
    entry.writer.take()
}

/// One session publishing a broadcast of a [`Hub`].
///
/// It is the session's [`Emit`] target for track events, which go through
/// the broadcast's rebaser to its writer. Dropping it ends the session:
/// the broadcast ends or waits for the next one, as the hub's
/// [`Disconnect`] policy says.
pub struct Publisher {
    hub: Weak<Shared>,
    entry: Arc<Mutex<Entry>>,
    reader: BroadcastReader,
    name: String,
    session: u64,
    sessions: watch::Receiver<Option<u64>>,
    resumed: bool,
    disconnect: Disconnect,
}

impl Publisher {
    /// The broadcast's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The broadcast, for reading it back.
    pub fn reader(&self) -> &BroadcastReader {
        &self.reader
    }

    /// Whether this session took over a broadcast from an earlier one.
    pub fn resumed(&self) -> bool {
        self.resumed
    }

    /// The tracks the broadcast lists from its source, derived tracks aside:
    /// what a new session's own table is reconciled against, so the tracks
    /// it no longer declares leave.
    pub fn tracks(&self) -> Vec<TrackInfo> {
        let catalog = self.reader.catalog();
        let catalog = catalog.borrow();
        catalog
            .tracks
            .iter()
            .filter(|entry| entry.info.parent.is_none())
            .map(|entry| entry.info.clone())
            .collect()
    }

    /// Waits until the broadcast's lossless readers have caught up, as a
    /// source that must not outrun them does before each read; see
    /// [`BroadcastWriter::ready`].
    pub async fn ready(&self) {
        self.reader.ready().await;
    }

    /// Whether this session still publishes: no newer one has replaced it,
    /// and the broadcast has not ended.
    pub fn is_current(&self) -> bool {
        *self.sessions.borrow() == Some(self.session)
    }

    /// Waits until this session no longer publishes: a newer one replaced it,
    /// or the broadcast ended. Its writes are ignored from then on.
    pub async fn replaced(&mut self) {
        let session = self.session;
        // An error means the entry is gone, which ends the session too.
        let _ = self
            .sessions
            .wait_for(|current| *current != Some(session))
            .await;
    }
}

impl Emit<TrackEvent> for Publisher {
    fn emit(&mut self, event: TrackEvent) {
        let mut entry = lock(&self.entry);
        if *entry.session.borrow() != Some(self.session) {
            return;
        }
        let Entry { rebase, writer, .. } = &mut *entry;
        if let Some(writer) = writer {
            rebase.push(event, writer);
        }
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        let writer = {
            let mut entry = lock(&self.entry);
            if *entry.session.borrow() != Some(self.session) {
                return; // replaced, or ended
            }
            entry.session.send_replace(None);
            match self.disconnect {
                Disconnect::Keep => {
                    log::info!("broadcast {} waits for its publisher", self.name);
                    None
                }
                _ => entry.writer.take(),
            }
        };
        if writer.is_some() {
            log::info!("broadcast {} ended with its session", self.name);
            if let Some(hub) = self.hub.upgrade() {
                hub.forget(&self.name, &self.entry);
            }
        }
        drop(writer);
    }
}

impl fmt::Debug for Publisher {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Publisher")
            .field("name", &self.name)
            .field("session", &self.session)
            .field("resumed", &self.resumed)
            .finish_non_exhaustive()
    }
}

/// A change to the broadcasts of a [`Hub`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum HubEvent {
    /// A broadcast started, or started again after it ended.
    Started {
        /// Its name.
        name: String,
        /// The broadcast.
        reader: BroadcastReader,
    },
    /// A broadcast ended.
    Ended(String),
}

/// A hub's broadcasts as a stream of starts and ends; see [`Hub::watch`].
pub struct HubEvents {
    listing: watch::Receiver<Arc<Listing>>,
    known: Vec<(String, u64)>,
    pending: VecDeque<HubEvent>,
    primed: bool,
    done: bool,
}

impl HubEvents {
    /// The next change, starting with every current broadcast as started;
    /// `None` once the hub has closed and every end has been reported.
    ///
    /// Changes the listing coalesced are still reported one by one: a
    /// broadcast that ended and started again between two calls is reported
    /// ended, then started.
    pub async fn next(&mut self) -> Option<HubEvent> {
        loop {
            if let Some(event) = self.pending.pop_front() {
                return Some(event);
            }
            if self.done {
                return None;
            }
            if self.primed && self.listing.changed().await.is_err() {
                self.done = true;
                let gone = std::mem::take(&mut self.known);
                self.pending
                    .extend(gone.into_iter().map(|(name, _)| HubEvent::Ended(name)));
                continue;
            }
            self.primed = true;
            let listing = self.listing.borrow_and_update().clone();
            self.diff(&listing);
            self.done = listing.closed;
        }
    }

    fn diff(&mut self, listing: &Listing) {
        let pending = &mut self.pending;
        self.known.retain(|(name, generation)| {
            let continuing =
                listing
                    .broadcasts
                    .iter()
                    .any(|(listed, listed_generation, _)| {
                        listed == name && listed_generation == generation
                    });
            if !continuing {
                pending.push_back(HubEvent::Ended(name.clone()));
            }
            continuing
        });
        for (name, generation, reader) in &listing.broadcasts {
            let known = self.known.iter().any(|(known, known_generation)| {
                known == name && known_generation == generation
            });
            if !known {
                self.known.push((name.clone(), *generation));
                self.pending.push_back(HubEvent::Started {
                    name: name.clone(),
                    reader: reader.clone(),
                });
            }
        }
    }
}

impl fmt::Debug for HubEvents {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HubEvents")
            .field("known", &self.known)
            .finish_non_exhaustive()
    }
}
