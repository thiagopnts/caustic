//! Whole hubs to and from moq-net origins.

use std::collections::{HashMap, HashSet};

use moq_net::origin::Route;
use radiant::{Hub, HubEvent};
use tokio::task::{self, AbortHandle, JoinError, JoinSet};

use crate::{Error, publish, subscribe};

/// The suffix of hang broadcasts' names, which moq-dev's tools detect their
/// catalog format by.
const HANG: &str = ".hang";

/// Publishes every broadcast of `hub` into `origin` while it lasts, under
/// its name plus `.hang`, the suffix moq-dev's tools detect hang catalogs
/// by. Returns once the hub has closed and every broadcast has ended.
///
/// See [`publish`] for how each broadcast goes out.
pub async fn serve(hub: Hub, origin: moq_net::origin::Producer) -> Result<(), Error> {
    let mut events = hub.watch();
    let mut published: HashMap<String, AbortHandle> = HashMap::new();
    let mut tasks = JoinSet::new();
    loop {
        tokio::select! {
            event = events.next() => match event {
                Some(HubEvent::Started { name, reader }) => {
                    if let Some(earlier) = published.remove(&name) {
                        earlier.abort();
                    }
                    match origin.publish(format!("{name}{HANG}"), Route::default()) {
                        Ok(producer) => {
                            log::info!("publishing {name} to MoQ");
                            published.insert(name, tasks.spawn(publish(reader, producer)));
                        }
                        Err(error) => log::warn!("cannot publish {name} to MoQ: {error}"),
                    }
                }
                Some(HubEvent::Ended(name)) => {
                    // Its publication ends with it.
                    published.remove(&name);
                }
                Some(_) => {}
                None => break,
            },
            Some(done) = tasks.join_next(), if !tasks.is_empty() => report(done),
        }
    }
    while let Some(done) = tasks.join_next().await {
        report(done);
    }
    Ok(())
}

/// Publishes each broadcast `origin` announces into `hub` while it lasts,
/// under its name less a `.hang` suffix. Returns once the origin's
/// announcements end.
///
/// See [`subscribe`] for how each broadcast comes in. A broadcast whose
/// name says its catalog is MSF is left out, and so is one the hub refuses.
/// A broadcast whose announcement is withdrawn is read until it ends, so
/// none of what it holds is lost. Announced again before then, its old
/// reader stops, and a new one reads it once the old one has.
pub async fn ingest(origin: moq_net::origin::Consumer, hub: Hub) -> Result<(), Error> {
    let mut announced = origin.announced();
    let mut readers = Readers {
        origin,
        hub,
        tasks: JoinSet::new(),
        reading: HashMap::new(),
        draining: HashMap::new(),
        again: HashSet::new(),
    };
    loop {
        tokio::select! {
            update = announced.next() => {
                let Some(update) = update else {
                    break;
                };
                let path = update.prefix.as_str().to_string();
                if update.kind.is_active() {
                    readers.announced(path);
                } else {
                    readers.withdrawn(&path);
                }
            }
            Some(done) = readers.tasks.join_next_with_id(), if !readers.tasks.is_empty() => {
                readers.ended(done);
            }
        }
    }
    readers.tasks.abort_all();
    while let Some(done) = readers.tasks.join_next().await {
        report(done);
    }
    Ok(())
}

/// The readers of an origin's broadcasts.
struct Readers {
    origin: moq_net::origin::Consumer,
    hub: Hub,
    tasks: JoinSet<Result<(), Error>>,
    /// Each announced broadcast's reader.
    reading: HashMap<String, AbortHandle>,
    /// The readers of broadcasts no longer announced, each still reading
    /// what its broadcast holds.
    draining: HashMap<task::Id, (String, AbortHandle)>,
    /// The broadcasts announced again while their last reader drains.
    again: HashSet<String>,
}

impl Readers {
    fn announced(&mut self, path: String) {
        if self.reading.contains_key(&path) {
            return;
        }
        if let Some((_, (_, task))) =
            self.draining.iter().find(|(_, (old, _))| *old == path)
        {
            // Its hub name is the old reader's until that one ends.
            task.abort();
            self.again.insert(path);
            return;
        }
        self.read(path);
    }

    fn withdrawn(&mut self, path: &str) {
        self.again.remove(path);
        if let Some((path, task)) = self.reading.remove_entry(path) {
            self.draining.insert(task.id(), (path, task));
        }
    }

    fn ended(&mut self, done: Result<(task::Id, Result<(), Error>), JoinError>) {
        let id = match &done {
            Ok((id, _)) => *id,
            Err(error) => error.id(),
        };
        report(done.map(|(_, read)| read));
        self.reading.retain(|_, task| task.id() != id);
        if let Some((path, _)) = self.draining.remove(&id)
            && self.again.remove(&path)
        {
            self.read(path);
        }
    }

    fn read(&mut self, path: String) {
        let Some(name) = hub_name(&path) else {
            log::info!("leaving MoQ broadcast {path} out: its catalog is not hang's");
            return;
        };
        let (origin, hub, announced) =
            (self.origin.clone(), self.hub.clone(), path.clone());
        let task = self.tasks.spawn(async move {
            let broadcast = origin.request_broadcast(announced.as_str()).await?;
            let mut publisher = hub.publish(&name)?;
            log::info!("reading MoQ broadcast {announced} into {name}");
            subscribe(&broadcast, &mut publisher).await
        });
        self.reading.insert(path, task);
    }
}

/// The hub name of a MoQ broadcast: its path less a `.hang` suffix; `None`
/// for an MSF catalog.
fn hub_name(path: &str) -> Option<String> {
    match moq_mux::catalog::CatalogFormat::detect(path) {
        Some(moq_mux::catalog::CatalogFormat::Msf) => None,
        _ => Some(path.strip_suffix(HANG).unwrap_or(path).to_string()),
    }
}

fn report(done: Result<Result<(), Error>, JoinError>) {
    match done {
        Ok(Ok(())) => {}
        Ok(Err(error)) => log::warn!("a MoQ broadcast ended early: {error}"),
        Err(error) if error.is_panic() => log::error!("a MoQ broadcast panicked"),
        Err(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hang_names_lose_their_suffix() {
        assert_eq!(hub_name("live/cam1.hang").as_deref(), Some("live/cam1"));
        assert_eq!(hub_name("live/cam1").as_deref(), Some("live/cam1"));
        assert_eq!(hub_name("live/cam1.msf"), None);
    }
}
