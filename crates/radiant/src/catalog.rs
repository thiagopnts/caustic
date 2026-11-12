//! The catalog of a broadcast's live tracks, and the stream of its changes.

use std::collections::VecDeque;
use std::sync::Arc;

use lumen::track::{TrackId, TrackInfo};
use tokio::sync::watch;

/// A track as its broadcast lists it.
#[derive(Clone, PartialEq, Debug)]
pub struct CatalogEntry {
    /// The track's description.
    pub info: TrackInfo,
    /// Bumped each time the id comes back after being removed, so observers
    /// can tell a returning track from a continuing one.
    pub generation: u64,
}

/// The live tracks of a broadcast, in announcement order.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct Catalog {
    /// Bumped on every change.
    pub version: u64,
    /// The tracks.
    pub tracks: Vec<CatalogEntry>,
    /// Set once the broadcast has ended; no track will be added again.
    pub closed: bool,
}

impl Catalog {
    /// The track with `id`.
    pub fn get(&self, id: TrackId) -> Option<&CatalogEntry> {
        self.tracks.iter().find(|entry| entry.info.id == id)
    }
}

/// A change to a broadcast's set of tracks.
#[derive(Clone, PartialEq, Debug)]
#[non_exhaustive]
pub enum TrackChange {
    /// A track appeared, or came back as a new generation.
    Added(CatalogEntry),
    /// A track's description changed in place, such as a configuration that
    /// arrived after its declaration.
    Updated(CatalogEntry),
    /// A track left the catalog.
    Removed(TrackId),
}

/// A broadcast's catalog as a stream of changes: what an output follows to
/// add and remove tracks of its own.
pub struct Tracks {
    catalog: watch::Receiver<Arc<Catalog>>,
    known: Vec<CatalogEntry>,
    pending: VecDeque<TrackChange>,
    primed: bool,
    done: bool,
}

impl Tracks {
    pub(crate) fn new(catalog: watch::Receiver<Arc<Catalog>>) -> Self {
        Self {
            catalog,
            known: Vec::new(),
            pending: VecDeque::new(),
            primed: false,
            done: false,
        }
    }

    /// The next change, starting with every current track as added; `None`
    /// once the broadcast has ended and every removal has been reported.
    ///
    /// Changes the catalog coalesced are still reported one by one: a track
    /// that was removed and came back between two calls is reported removed,
    /// then added.
    pub async fn next(&mut self) -> Option<TrackChange> {
        loop {
            if let Some(change) = self.pending.pop_front() {
                return Some(change);
            }
            if self.done {
                return None;
            }
            if self.primed && self.catalog.changed().await.is_err() {
                self.end();
                continue;
            }
            self.refresh();
        }
    }

    /// The next change without waiting: `None` when there is none yet, or
    /// once the broadcast has ended and every removal has been reported.
    pub(crate) fn try_next(&mut self) -> Option<TrackChange> {
        loop {
            if let Some(change) = self.pending.pop_front() {
                return Some(change);
            }
            if self.done {
                return None;
            }
            if self.primed {
                match self.catalog.has_changed() {
                    Ok(false) => return None,
                    Ok(true) => {}
                    Err(_) => {
                        self.end();
                        continue;
                    }
                }
            }
            self.refresh();
        }
    }

    /// Whether the broadcast has ended and every removal has been reported.
    pub(crate) fn is_closed(&self) -> bool {
        self.done && self.pending.is_empty()
    }

    fn refresh(&mut self) {
        self.primed = true;
        let catalog = self.catalog.borrow_and_update().clone();
        self.diff(&catalog);
        self.done = catalog.closed;
    }

    /// The catalog is gone: every track it listed leaves.
    fn end(&mut self) {
        self.done = true;
        let gone = std::mem::take(&mut self.known);
        self.pending.extend(
            gone.into_iter()
                .map(|entry| TrackChange::Removed(entry.info.id)),
        );
    }

    fn diff(&mut self, catalog: &Catalog) {
        let pending = &mut self.pending;
        self.known.retain(|known| {
            let continuing = catalog
                .get(known.info.id)
                .is_some_and(|entry| entry.generation == known.generation);
            if !continuing {
                pending.push_back(TrackChange::Removed(known.info.id));
            }
            continuing
        });
        for entry in &catalog.tracks {
            match self
                .known
                .iter_mut()
                .find(|known| known.info.id == entry.info.id)
            {
                Some(known) if known != entry => {
                    *known = entry.clone();
                    self.pending.push_back(TrackChange::Updated(entry.clone()));
                }
                Some(_) => {}
                None => {
                    self.known.push(entry.clone());
                    self.pending.push_back(TrackChange::Added(entry.clone()));
                }
            }
        }
    }
}
