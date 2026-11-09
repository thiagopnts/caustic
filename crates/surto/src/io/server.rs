//! An SRT server over [`Listener`]/[`Conn`].
//!
//! Connections are classified during the handshake and dispatched to publish or
//! subscribe handlers, each in its own task. [`ServerHandle::shutdown`] closes
//! active connections; awaiting [`Server::serve`] joins their handlers.

use std::collections::HashMap;
use std::future::Future;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::Notify;

use super::{Conn, ConnRequest, HandshakeError, Listener, bind_udp};
use crate::config::Config;
use crate::errors::REJ_PEER;

/// How the connect callback classifies an incoming connection.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ConnType {
    /// Refuse the connection (rejected with [`REJ_PEER`] during the handshake).
    Reject,
    /// The caller will send data — the server reads (the publish handler runs).
    Publish,
    /// The caller will receive data — the server writes (the subscribe handler
    /// runs).
    Subscribe,
}

/// Classifies and authorizes a connection during its handshake.
type ConnectFn = Arc<dyn Fn(&ConnRequest) -> ConnType + Send + Sync>;
/// A per-connection async handler, run in its own task for the connection's
/// lifetime.
type HandlerFn =
    Arc<dyn Fn(Arc<Conn>) -> Pin<Box<dyn Future<Output = ()> + Send>> + Send + Sync>;

/// State shared between a [`Server`]'s `serve` loop and its [`ServerHandle`]s.
struct Shared {
    /// Wakes the accept loop out of `select!` on shutdown.
    shutdown: Notify,
    /// Set once shutdown has begun; stops new handlers spawning.
    closing: AtomicBool,
    /// Live connections, so shutdown can close them to unblock their handlers.
    active: Mutex<Vec<Arc<Conn>>>,
}

impl Shared {
    /// Removes `conn` from the active set (no-op if absent). Tolerates a poisoned
    /// lock so it still runs while a handler task is unwinding from a panic.
    fn untrack(&self, conn: &Arc<Conn>) {
        let mut act = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(pos) = act.iter().position(|c| Arc::ptr_eq(c, conn)) {
            act.swap_remove(pos);
        }
    }
}

/// Removes a connection from the active set when its handler returns or panics.
struct ActiveGuard {
    shared: Arc<Shared>,
    conn: Arc<Conn>,
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        self.shared.untrack(&self.conn);
    }
}

/// A high-level SRT server: binds a listening socket, classifies each incoming
/// connection during its handshake, and dispatches it to a publish or subscribe
/// handler. Call [`on_connect`](Server::on_connect) to classify and the handler
/// setters to wire publish/subscribe, then [`listen`](Server::listen) +
/// [`serve`](Server::serve) (or [`listen_and_serve`](Server::listen_and_serve)).
pub struct Server {
    addr: SocketAddr,
    config: Config,
    on_connect: Option<ConnectFn>,
    on_publish: Option<HandlerFn>,
    on_subscribe: Option<HandlerFn>,
    /// Handshake classifications keyed by caller address. The accept callback
    /// returns only accept/reject, so the handler mode is stored separately.
    pending: Arc<Mutex<HashMap<SocketAddr, ConnType>>>,
    shared: Arc<Shared>,
    listener: Option<Listener>,
}

/// A cloneable handle for shutting down a [`Server`] from another task.
#[derive(Clone)]
pub struct ServerHandle {
    shared: Arc<Shared>,
}

impl Server {
    /// Creates a server that will bind `addr` with `config`. No connection is
    /// accepted until [`listen`](Server::listen) + [`serve`](Server::serve).
    pub fn new(addr: SocketAddr, config: Config) -> Server {
        Server {
            addr,
            config,
            on_connect: None,
            on_publish: None,
            on_subscribe: None,
            pending: Arc::default(),
            shared: Arc::new(Shared {
                shutdown: Notify::new(),
                closing: AtomicBool::new(false),
                active: Mutex::new(Vec::new()),
            }),
            listener: None,
        }
    }

    /// Sets the callback that classifies connections during the handshake.
    /// Without a callback, all connections are rejected.
    pub fn on_connect<F>(&mut self, f: F) -> &mut Self
    where
        F: Fn(&ConnRequest) -> ConnType + Send + Sync + 'static,
    {
        self.on_connect = Some(Arc::new(f));
        self
    }

    /// Sets the handler for [`Publish`](ConnType::Publish) connections (the
    /// caller sends; the server reads). It runs for the connection's lifetime;
    /// the connection is closed when it returns.
    pub fn on_publish<F, Fut>(&mut self, f: F) -> &mut Self
    where
        F: Fn(Arc<Conn>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.on_publish = Some(Arc::new(move |c| Box::pin(f(c)) as Pin<Box<_>>));
        self
    }

    /// Sets the handler for [`Subscribe`](ConnType::Subscribe) connections (the
    /// caller receives; the server writes). It runs for the connection's
    /// lifetime; the connection is closed when it returns.
    pub fn on_subscribe<F, Fut>(&mut self, f: F) -> &mut Self
    where
        F: Fn(Arc<Conn>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.on_subscribe = Some(Arc::new(move |c| Box::pin(f(c)) as Pin<Box<_>>));
        self
    }

    /// Returns a handle for shutting the server down from another task.
    pub fn handle(&self) -> ServerHandle {
        ServerHandle {
            shared: self.shared.clone(),
        }
    }

    /// Binds the listening socket and returns its local address.
    /// Call before [`serve`](Server::serve).
    pub fn listen(&mut self) -> Result<SocketAddr, HandshakeError> {
        let socket = bind_udp(self.addr, &self.config)?;
        let mut listener = Listener::bind(socket, self.config.clone())?;
        let local = listener.local_addr();

        // Store accepted classifications for the handler dispatch after the handshake.
        let on_connect = self
            .on_connect
            .clone()
            .unwrap_or_else(|| Arc::new(|_| ConnType::Reject));
        let pending = self.pending.clone();
        listener.set_on_accept(move |req| match on_connect(req) {
            ConnType::Reject => Some(REJ_PEER),
            mode => {
                pending.lock().unwrap().insert(req.remote_addr, mode);
                None
            }
        });

        self.listener = Some(listener);
        Ok(local)
    }

    /// Calls [`listen`](Server::listen), then [`serve`](Server::serve).
    /// Use them separately to retrieve the bound address, such as an ephemeral port.
    pub async fn listen_and_serve(mut self) -> Result<(), HandshakeError> {
        self.listen()?;
        self.serve().await
    }

    /// Accepts connections until shutdown or a terminal listener error, then
    /// waits for every handler to finish. Requires [`listen`](Server::listen).
    pub async fn serve(mut self) -> Result<(), HandshakeError> {
        let mut listener = self.listener.take().ok_or(HandshakeError::Protocol(
            "server: serve() called before listen()",
        ))?;
        let shared = self.shared.clone();
        let pending = self.pending.clone();
        let on_publish = self.on_publish.clone();
        let on_subscribe = self.on_subscribe.clone();
        let mut tasks = Vec::new();

        let result = loop {
            tokio::select! {
                biased;
                // Shutdown signalled (`notify_one` stores a permit if we are not
                // yet parked here, so the signal is never lost).
                _ = shared.shutdown.notified() => break Ok(()),
                res = listener.accept() => {
                    let conn = match res {
                        Ok(c) => c,
                        // A coincident error during shutdown is a clean stop.
                        Err(_) if shared.closing.load(Ordering::SeqCst) => break Ok(()),
                        // The listener socket is gone — terminal; retrying spins.
                        Err(e @ HandshakeError::ListenerClosed) => break Err(e),
                        // A failed handshake must not stop the server from accepting other peers.
                        Err(e) => {
                            ::log::warn!("transient accept error, continuing: {e}");
                            continue;
                        }
                    };
                    // Retrieve the classification stored during the handshake.
                    let mode = conn
                        .peer_addr()
                        .and_then(|a| pending.lock().unwrap().remove(&a));
                    let Some(mode) = mode else {
                        // A connection without a handshake classification cannot be dispatched.
                        conn.close().await;
                        continue;
                    };
                    if shared.closing.load(Ordering::SeqCst) {
                        conn.close().await;
                        continue;
                    }

                    let conn = Arc::new(conn);
                    shared.active.lock().unwrap().push(conn.clone());
                    let handler = match mode {
                        ConnType::Publish => on_publish.clone(),
                        ConnType::Subscribe => on_subscribe.clone(),
                        ConnType::Reject => None, // unreachable: rejected at accept
                    };
                    let shared2 = shared.clone();
                    tasks.push(tokio::spawn(async move {
                        // The guard untracks on drop, so a handler panic can't leak
                        // the active entry; on a clean return we close() first.
                        let _guard = ActiveGuard { shared: shared2, conn: conn.clone() };
                        if let Some(h) = handler {
                            h(conn.clone()).await;
                        }
                        conn.close().await;
                    }));
                }
            }
        };

        // Stop accepting: dropping the listener releases its `Arc<Mux>`, closing
        // the socket — the surto-idiomatic `ln.Close()` (see [`super::mux`]).
        drop(listener);
        // Close any still-active connections so their handlers unblock. Covers a
        // break that did NOT come from shutdown() (e.g. the socket died);
        // idempotent with shutdown()'s own close.
        let conns: Vec<Arc<Conn>> =
            shared.active.lock().unwrap().iter().cloned().collect();
        for c in conns {
            c.close().await;
        }
        for t in tasks {
            if let Err(error) = t.await {
                if error.is_panic() {
                    ::log::error!("connection handler panicked");
                } else {
                    ::log::debug!("connection handler was cancelled");
                }
            }
        }
        result
    }
}

impl ServerHandle {
    /// Stops accepting and closes active connections so their handlers unblock.
    /// Idempotent. Await [`Server::serve`] to wait for every handler to finish.
    pub async fn shutdown(&self) {
        if self.shared.closing.swap(true, Ordering::SeqCst) {
            return; // already shutting down
        }
        self.shared.shutdown.notify_one();
        let conns: Vec<Arc<Conn>> =
            self.shared.active.lock().unwrap().iter().cloned().collect();
        for c in conns {
            c.close().await;
        }
    }
}
