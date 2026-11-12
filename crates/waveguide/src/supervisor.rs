//! The supervisor: inputs on reactors of their own, publishing into hubs,
//! and their ordered shutdown.

use std::future::Future;
use std::io;
use std::time::Duration;

use bytes::Bytes;
use lumen::stage::Inline;
use lumen::track::TrackEvent;
use radiant::{Hub, Publisher};
use tokio::sync::oneshot;
use tokio::task::{JoinError, JoinSet};

use crate::error::Failure;
use crate::{Dialer, Incoming, Input, Listener, RunError, SessionInfo, Shutdown};

/// How long a pull input waits before dialing again: `initial` after a
/// session, doubling after each failed attempt up to `max`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Backoff {
    /// The first wait.
    pub initial: Duration,
    /// The longest wait.
    pub max: Duration,
}

impl Default for Backoff {
    fn default() -> Self {
        Self {
            initial: Duration::from_millis(500),
            max: Duration::from_secs(30),
        }
    }
}

/// An input's outcome, sent by its reactor.
type Done = oneshot::Receiver<Result<(), Failure>>;
/// Starts an input's reactor.
type Start = Box<dyn FnOnce(Shutdown) -> io::Result<Done> + Send>;

/// Runs inputs that publish into hubs, and shuts them down in order.
///
/// Each input runs on a reactor of its own: a thread with a single-threaded
/// runtime, where its sockets, its sessions, and their chains share a core,
/// with no wakeups across threads per packet. A session's chain, such as a
/// TS demux, turns its bytes into track events for its [`Publisher`].
///
/// [`run`](Self::run) starts the inputs and returns when they have all
/// ended. On shutdown, inputs stop accepting and dialing, their sessions
/// finish their chains and close, and the hubs they published into close,
/// ending every broadcast. An input that fails shuts the runtime down too.
pub struct Supervisor {
    shutdown: Shutdown,
    inputs: Vec<(String, Start)>,
    hubs: Vec<Hub>,
}

impl Supervisor {
    /// A supervisor that shuts down when `shutdown` is triggered.
    pub fn new(shutdown: Shutdown) -> Self {
        Self {
            shutdown,
            inputs: Vec::new(),
            hubs: Vec::new(),
        }
    }

    /// Serves `listener`'s sessions: each is routed to a broadcast of `hub`,
    /// and its bytes go through the chain `chain` builds for its publisher.
    ///
    /// A session that `route` refuses, or that the hub's publish policy
    /// does, is closed. A panicking session ends only itself.
    pub fn ingest<L, R, F, C>(&mut self, listener: L, route: R, chain: F, hub: &Hub)
    where
        L: Listener,
        R: Fn(&SessionInfo) -> Option<String> + Send + Sync + 'static,
        F: Fn(&Publisher) -> C + Send + Sync + 'static,
        C: Inline<In = Bytes, Out = TrackEvent> + Send + 'static,
    {
        let label = format!("listener {}", self.inputs.len() + 1);
        let hub = self.adopt(hub);
        let thread = label.clone();
        self.inputs.push((
            label,
            Box::new(move |shutdown| {
                reactor(&thread, move || {
                    serve(listener, route, chain, hub, shutdown)
                })
            }),
        ));
    }

    /// Publishes `name` from `dialer`'s sessions, dialing again whenever a
    /// session ends or a dial fails, after `backoff`.
    pub fn pull<D, F, C>(
        &mut self,
        name: &str,
        dialer: D,
        backoff: Backoff,
        chain: F,
        hub: &Hub,
    ) where
        D: Dialer,
        F: Fn(&Publisher) -> C + Send + Sync + 'static,
        C: Inline<In = Bytes, Out = TrackEvent> + Send + 'static,
    {
        let hub = self.adopt(hub);
        let broadcast = name.to_string();
        self.inputs.push((
            format!("pull {name}"),
            Box::new(move |shutdown| {
                reactor("pull", move || {
                    pull(broadcast, dialer, backoff, chain, hub, shutdown)
                })
            }),
        ));
    }

    /// Publishes `name` from one input, such as a file, until it ends.
    pub fn read<I, F, C>(&mut self, name: &str, input: I, chain: F, hub: &Hub)
    where
        I: Input,
        F: Fn(&Publisher) -> C + Send + Sync + 'static,
        C: Inline<In = Bytes, Out = TrackEvent> + Send + 'static,
    {
        let hub = self.adopt(hub);
        let broadcast = name.to_string();
        self.inputs.push((
            format!("read {name}"),
            Box::new(move |shutdown| {
                reactor("read", move || read(broadcast, input, chain, hub, shutdown))
            }),
        ));
    }

    fn adopt(&mut self, hub: &Hub) -> Hub {
        self.hubs.push(hub.clone());
        hub.clone()
    }

    /// Starts every input and waits for them all to end: on shutdown, or
    /// when they end by themselves, as files do. After a shutdown, the hubs
    /// they published into are closed.
    pub async fn run(self) -> Result<(), RunError> {
        let Self {
            shutdown,
            inputs,
            hubs,
        } = self;
        let mut first = None;
        let mut waiting = JoinSet::new();
        for (input, start) in inputs {
            match start(shutdown.clone()) {
                Ok(done) => {
                    waiting.spawn(async move { (input, done.await) });
                }
                Err(source) => {
                    let error = RunError::Spawn { input, source };
                    log::error!("{error}");
                    shutdown.trigger();
                    first.get_or_insert(error);
                }
            }
        }
        while let Some(joined) = waiting.join_next().await {
            let Ok((input, outcome)) = joined else {
                continue; // the waiters themselves never panic
            };
            let error = match outcome {
                Ok(Ok(())) => {
                    log::info!("input {input} ended");
                    continue;
                }
                Ok(Err(Failure::Io(source))) => RunError::Input { input, source },
                Ok(Err(Failure::Publish(source))) => RunError::Publish { input, source },
                Err(_) => RunError::Panicked { input },
            };
            log::error!("{error}");
            shutdown.trigger();
            first.get_or_insert(error);
        }
        if shutdown.is_triggered() {
            for hub in &hubs {
                hub.close();
            }
        }
        first.map_or(Ok(()), Err)
    }
}

impl std::fmt::Debug for Supervisor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inputs: Vec<&str> =
            self.inputs.iter().map(|(name, _)| name.as_str()).collect();
        f.debug_struct("Supervisor")
            .field("inputs", &inputs)
            .field("shutdown", &self.shutdown.is_triggered())
            .finish_non_exhaustive()
    }
}

/// Runs the future `make` builds on a thread of its own, with a
/// single-threaded runtime, and reports how it ended. A panic drops the
/// sender, which the receiver sees.
fn reactor<M, Fut>(name: &str, make: M) -> io::Result<Done>
where
    M: FnOnce() -> Fut + Send + 'static,
    Fut: Future<Output = Result<(), Failure>> + 'static,
{
    let (done, outcome) = oneshot::channel();
    std::thread::Builder::new()
        .name(name.to_string())
        .spawn(move || {
            let result = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(Failure::Io)
                .and_then(|runtime| runtime.block_on(make()));
            let _ = done.send(result);
        })?;
    Ok(outcome)
}

/// The accept loop of a listener, which spawns a task per session on its
/// reactor. It stops accepting on shutdown and waits for its sessions.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "debug", skip_all))]
async fn serve<L, R, F, C>(
    mut listener: L,
    route: R,
    chain: F,
    hub: Hub,
    shutdown: Shutdown,
) -> Result<(), Failure>
where
    L: Listener,
    R: Fn(&SessionInfo) -> Option<String>,
    F: Fn(&Publisher) -> C,
    C: Inline<In = Bytes, Out = TrackEvent> + Send + 'static,
{
    let mut sessions = JoinSet::new();
    let result = loop {
        let Incoming { info, input } = tokio::select! {
            biased;
            () = shutdown.triggered() => break Ok(()),
            Some(joined) = sessions.join_next(), if !sessions.is_empty() => {
                reap(joined);
                continue;
            }
            accepted = listener.accept() => match accepted {
                Ok(incoming) => incoming,
                Err(error) => {
                    // The runtime stops with a failed listener, and with it
                    // the sessions this one waits for.
                    shutdown.trigger();
                    break Err(Failure::Io(error));
                }
            },
        };
        let peer = info
            .peer
            .map_or_else(|| "a session".to_string(), |peer| peer.to_string());
        let Some(name) = route(&info) else {
            log::warn!(
                "refused {peer}: no route for stream id {:?}",
                info.stream_id
            );
            sessions.spawn(input.close());
            continue;
        };
        match hub.publish(&name) {
            Ok(publisher) => {
                log::info!("{peer} publishes {name}");
                let chain = chain(&publisher);
                let shutdown = shutdown.clone();
                sessions.spawn(async move {
                    if let Err(error) = session(input, chain, publisher, shutdown).await {
                        log::warn!("the session of {peer} for {name} failed: {error}");
                    }
                });
            }
            Err(error) => {
                log::warn!("refused {peer} for {name}: {error}");
                sessions.spawn(input.close());
            }
        }
    };
    while let Some(joined) = sessions.join_next().await {
        reap(joined);
    }
    result
}

fn reap(joined: Result<(), JoinError>) {
    if let Err(error) = joined
        && error.is_panic()
    {
        log::error!("a session panicked; its broadcast saw it disconnect");
    }
}

/// A pull input: dials, publishes each session, and dials again.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "debug", skip_all, fields(broadcast = %name))
)]
async fn pull<D, F, C>(
    name: String,
    mut dialer: D,
    backoff: Backoff,
    chain: F,
    hub: Hub,
    shutdown: Shutdown,
) -> Result<(), Failure>
where
    D: Dialer,
    F: Fn(&Publisher) -> C,
    C: Inline<In = Bytes, Out = TrackEvent>,
{
    let mut wait = backoff.initial;
    loop {
        let dialed = tokio::select! {
            biased;
            () = shutdown.triggered() => return Ok(()),
            dialed = dialer.dial() => dialed,
        };
        match dialed {
            Ok(input) => {
                wait = backoff.initial;
                match hub.publish(&name) {
                    Ok(publisher) => {
                        log::info!("pulling {name}");
                        let chain = chain(&publisher);
                        if let Err(error) =
                            session(input, chain, publisher, shutdown.clone()).await
                        {
                            log::warn!("the session pulling {name} failed: {error}");
                        }
                    }
                    Err(error) => {
                        log::warn!("cannot publish {name}: {error}");
                        input.close().await;
                    }
                }
            }
            Err(error) => {
                log::warn!("dialing for {name} failed, again in {wait:?}: {error}");
            }
        }
        tokio::select! {
            biased;
            () = shutdown.triggered() => return Ok(()),
            () = tokio::time::sleep(wait) => {}
        }
        wait = wait.saturating_mul(2).min(backoff.max);
    }
}

/// A one-shot input: one session, until the input ends.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "debug", skip_all, fields(broadcast = %name))
)]
async fn read<I, F, C>(
    name: String,
    input: I,
    chain: F,
    hub: Hub,
    shutdown: Shutdown,
) -> Result<(), Failure>
where
    I: Input,
    F: Fn(&Publisher) -> C,
    C: Inline<In = Bytes, Out = TrackEvent>,
{
    let publisher = match hub.publish(&name) {
        Ok(publisher) => publisher,
        Err(error) => {
            input.close().await;
            return Err(error.into());
        }
    };
    let chain = chain(&publisher);
    session(input, chain, publisher, shutdown).await?;
    Ok(())
}

/// Reads `input` through `chain` into `publisher` until the input ends, a
/// newer session replaces this one, or the runtime shuts down; then
/// finishes the chain and closes the input. Dropping the publisher applies
/// the hub's disconnect policy.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "debug", skip_all, fields(broadcast = publisher.name()))
)]
async fn session<I, C>(
    mut input: I,
    mut chain: C,
    mut publisher: Publisher,
    shutdown: Shutdown,
) -> io::Result<()>
where
    I: Input,
    C: Inline<In = Bytes, Out = TrackEvent>,
{
    let result = loop {
        tokio::select! {
            biased;
            () = shutdown.triggered() => break Ok(()),
            () = publisher.replaced() => {
                log::info!("a newer session took {} over", publisher.name());
                break Ok(());
            }
            read = input.read() => match read {
                Ok(Some(chunk)) => chain.push(chunk, &mut publisher),
                Ok(None) => break Ok(()),
                Err(error) => break Err(error),
            },
        }
    };
    chain.flush(&mut publisher);
    input.close().await;
    result
}
