use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use tokio::sync::Notify;

use crate::NativeError;
use crate::native::{Epoll, Event};

const READ: i32 = 1;
const WRITE: i32 = 4;
const ERROR: i32 = 8;

struct State {
    interests: i32,
    closed: bool,
}

struct Entry {
    id: i32,
    state: Mutex<State>,
    readable: Notify,
    writable: Notify,
}

struct Reactor {
    epoll: Epoll,
    entries: Mutex<HashMap<i32, Weak<Entry>>>,
    active: Condvar,
}

pub(crate) struct Registration {
    reactor: Arc<Reactor>,
    entry: Arc<Entry>,
}

impl Reactor {
    fn global() -> Result<Arc<Self>, NativeError> {
        static REACTOR: OnceLock<Result<Arc<Reactor>, NativeError>> = OnceLock::new();
        REACTOR
            .get_or_init(|| {
                let reactor = Arc::new(Self {
                    epoll: Epoll::new()?,
                    entries: Mutex::new(HashMap::new()),
                    active: Condvar::new(),
                });
                let worker = reactor.clone();
                std::thread::Builder::new()
                    .name("libsrt-reactor".into())
                    .spawn(move || worker.run())
                    .map_err(|error| NativeError {
                        operation: "start readiness reactor",
                        code: error.raw_os_error().unwrap_or(0),
                        message: error.to_string(),
                    })?;
                Ok(reactor)
            })
            .clone()
    }

    fn run(&self) {
        let mut events = [Event { fd: 0, events: 0 }; 128];
        loop {
            let entries = self.entries.lock().unwrap();
            let entries = self
                .active
                .wait_while(entries, |entries| entries.is_empty())
                .unwrap();
            drop(entries);
            match self.epoll.wait(&mut events, 100) {
                Ok(count) => {
                    for event in &events[..count] {
                        self.dispatch(event);
                    }
                }
                Err(error) => {
                    log::error!("native readiness reactor failed: {error}");
                    let entries: Vec<_> = self
                        .entries
                        .lock()
                        .unwrap()
                        .values()
                        .filter_map(Weak::upgrade)
                        .collect();
                    for entry in entries {
                        self.retire(&entry);
                    }
                }
            }
        }
    }

    fn dispatch(&self, event: &Event) {
        let entry = self
            .entries
            .lock()
            .unwrap()
            .get(&event.fd)
            .and_then(Weak::upgrade);
        let Some(entry) = entry else { return };
        if event.events & ERROR != 0 {
            self.retire(&entry);
            return;
        }
        let mut state = entry.state.lock().unwrap();
        if state.closed {
            return;
        }
        state.interests &= !event.events;
        if let Err(error) = self.epoll.update(entry.id, state.interests | ERROR) {
            log::debug!("cannot update socket readiness: {error}");
            drop(state);
            self.retire(&entry);
            return;
        }
        if event.events & READ != 0 {
            entry.readable.notify_one();
        }
        if event.events & WRITE != 0 {
            entry.writable.notify_one();
        }
    }

    fn retire(&self, entry: &Entry) {
        let mut state = entry.state.lock().unwrap();
        if state.closed {
            return;
        }
        state.closed = true;
        let _ = self.epoll.remove(entry.id);
        self.entries.lock().unwrap().remove(&entry.id);
        entry.readable.notify_waiters();
        entry.writable.notify_waiters();
    }
}

impl Registration {
    pub(crate) fn new(id: i32) -> Result<Self, NativeError> {
        let reactor = Reactor::global()?;
        let entry = Arc::new(Entry {
            id,
            state: Mutex::new(State {
                interests: 0,
                closed: false,
            }),
            readable: Notify::new(),
            writable: Notify::new(),
        });
        {
            let mut entries = reactor.entries.lock().unwrap();
            if entries.contains_key(&id) {
                return Err(NativeError {
                    operation: "register readiness",
                    code: 5003,
                    message: "socket is already registered".into(),
                });
            }
            reactor.epoll.add(id, ERROR)?;
            entries.insert(id, Arc::downgrade(&entry));
        }
        reactor.active.notify_one();
        Ok(Self { reactor, entry })
    }

    pub(crate) async fn readable(&self) -> bool {
        self.wait(READ, &self.entry.readable).await
    }

    pub(crate) async fn writable(&self) -> bool {
        self.wait(WRITE, &self.entry.writable).await
    }

    async fn wait(&self, interest: i32, notify: &Notify) -> bool {
        let notified = notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        {
            let mut state = self.entry.state.lock().unwrap();
            if state.closed {
                return false;
            }
            state.interests |= interest;
            if self
                .reactor
                .epoll
                .update(self.entry.id, state.interests | ERROR)
                .is_err()
            {
                drop(state);
                self.close();
                return false;
            }
        }
        notified.await;
        !self.entry.state.lock().unwrap().closed
    }

    pub(crate) fn close(&self) {
        self.reactor.retire(&self.entry);
    }
}

impl Drop for Registration {
    fn drop(&mut self) {
        self.close();
    }
}
