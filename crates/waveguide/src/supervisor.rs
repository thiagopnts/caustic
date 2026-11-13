//! The supervisor: inputs on reactors of their own publishing into hubs,
//! outputs on the shared pool writing their broadcasts out, and their
//! ordered shutdown.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::pin::Pin;
use std::time::Duration;

use bytes::Bytes;
use lumen::frame::FrameFlags;
use lumen::stage::{Emit, Inline, Stage};
use lumen::track::TrackEvent;
use radiant::{Hub, HubEvent, Interleave, Lag, Publisher};
use tokio::sync::oneshot;
use tokio::task::{self, JoinError, JoinSet};

use crate::error::Failure;
use crate::{Dialer, Incoming, Input, Listener, Output, RunError, SessionInfo, Shutdown};

/// How long a pull or push waits before dialing again: `initial` after a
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
/// What an input's waiter sees: its outcome, or a reactor gone in a panic.
type Outcome = Result<Result<(), Failure>, oneshot::error::RecvError>;
/// Starts an input's reactor.
type Start = Box<dyn FnOnce(Shutdown) -> io::Result<Done> + Send>;
/// An output's task.
type Task = Pin<Box<dyn Future<Output = io::Result<()>> + Send>>;
/// Prepares an output's task, before any input starts.
type Prepare = Box<dyn FnOnce(Shutdown) -> Task + Send>;

/// Runs inputs that publish into hubs and outputs that write their
/// broadcasts out, and shuts them down in order.
///
/// Each input runs on a reactor of its own: a thread with a single-threaded
/// runtime, where its sockets, its sessions, and their chains share a core,
/// with no wakeups across threads per packet. A session's chain, such as a
/// TS demux, turns its bytes into track events for its [`Publisher`].
///
/// Outputs run on the runtime that runs [`run`](Self::run). Each output
/// session reads its broadcast through an [`Interleave`], in decode order,
/// and writes it through a mux of its own, such as a TS mux.
///
/// `run` starts the outputs, then the inputs, and returns when they have
/// all ended. On shutdown, inputs stop accepting and dialing, their
/// sessions finish their chains and close, and then the hubs close, ending
/// every broadcast; outputs write out what their broadcasts hold and close.
/// An input or output that fails shuts the runtime down too.
pub struct Supervisor {
    shutdown: Shutdown,
    inputs: Vec<(String, Start)>,
    outputs: Vec<(String, Prepare)>,
    hubs: Vec<Hub>,
}

impl Supervisor {
    /// A supervisor that shuts down when `shutdown` is triggered.
    pub fn new(shutdown: Shutdown) -> Self {
        Self {
            shutdown,
            inputs: Vec::new(),
            outputs: Vec::new(),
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
        L::Session: Input,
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
                    accept(listener, route, chain, hub, shutdown)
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
        D::Session: Input,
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
    ///
    /// The session waits for the broadcast's lossless readers before each
    /// read, so a [`write`](Self::write) output of `name` gets every frame
    /// however far the input runs ahead of it.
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

    /// Serves `listener`'s sessions with broadcasts: each is routed to a
    /// live broadcast of `hub`, and receives it through the mux `mux`
    /// builds, from its newest group, until the broadcast ends or the
    /// session does.
    ///
    /// A session that `route` refuses, or that asks for a broadcast that is
    /// not live, is closed.
    pub fn serve<L, R, F, M>(&mut self, listener: L, route: R, mux: F, hub: &Hub)
    where
        L: Listener,
        L::Session: Output,
        R: Fn(&SessionInfo) -> Option<String> + Send + Sync + 'static,
        F: Fn() -> M + Send + Sync + 'static,
        M: Inline<In = TrackEvent, Out = Bytes> + Send + 'static,
    {
        let label = format!("server {}", self.outputs.len() + 1);
        let hub = self.adopt(hub);
        self.outputs.push((
            label,
            Box::new(move |shutdown| {
                Box::pin(serve(listener, route, mux, hub, shutdown))
            }),
        ));
    }

    /// Pushes broadcast `name` of `hub` through `dialer`'s sessions, such as
    /// an SRT caller of a remote listener, whenever it is live.
    ///
    /// Each session gets a mux of its own and the broadcast from its newest
    /// group, until the broadcast ends; a session that fails, or a dial,
    /// is dialed again after `backoff`. A broadcast that ends is waited for
    /// to start again.
    pub fn push<D, F, M>(
        &mut self,
        name: &str,
        dialer: D,
        backoff: Backoff,
        mux: F,
        hub: &Hub,
    ) where
        D: Dialer,
        D::Session: Output,
        F: Fn() -> M + Send + Sync + 'static,
        M: Inline<In = TrackEvent, Out = Bytes> + Send + 'static,
    {
        let hub = self.adopt(hub);
        let broadcast = name.to_string();
        self.outputs.push((
            format!("push {name}"),
            Box::new(move |shutdown| {
                Box::pin(push(broadcast, dialer, backoff, mux, hub, shutdown))
            }),
        ));
    }

    /// Writes broadcast `name` of `hub` to `output`, such as a file, through
    /// the mux `mux` builds, until the broadcast ends; then closes the
    /// output.
    ///
    /// The output reads losslessly. It subscribes to `name` before any
    /// input starts, opening the broadcast if need be, and holds every frame
    /// until it is written, holding back the inputs that wait for it, as
    /// [`read`](Self::read) inputs do. So a file written from a file is a
    /// copy of its broadcast, frame for frame. Behind a live input, which
    /// never waits, a file that writes slower than the input arrives holds
    /// an ever longer backlog.
    pub fn write<O, F, M>(&mut self, name: &str, output: O, mux: F, hub: &Hub)
    where
        O: Output,
        F: Fn() -> M + Send + Sync + 'static,
        M: Inline<In = TrackEvent, Out = Bytes> + Send + 'static,
    {
        let hub = self.adopt(hub);
        let broadcast = name.to_string();
        self.outputs.push((
            format!("write {name}"),
            Box::new(move |_| {
                // Subscribed now, so the broadcast is held from its first
                // frame.
                let interleave = hub
                    .subscribe(&broadcast)
                    .map(|reader| reader.interleave(Lag::Lossless));
                Box::pin(async move {
                    match interleave {
                        Some(interleave) => deliver(interleave, mux(), output).await,
                        None => output.close().await,
                    }
                })
            }),
        ));
    }

    /// Runs `task` as an input of `hub` on a reactor of its own: one that
    /// publishes into the hub by itself, such as a MoQ ingest. It is given
    /// the hub and the shutdown signal, and should end soon after the
    /// signal, ending what it published: the hub closes once every input
    /// has ended. An error fails the runtime as an input's does.
    pub fn input<F, Fut, E>(&mut self, label: &str, task: F, hub: &Hub)
    where
        F: FnOnce(Hub, Shutdown) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), E>> + 'static,
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let hub = self.adopt(hub);
        let thread = label.to_string();
        self.inputs.push((
            label.to_string(),
            Box::new(move |shutdown| {
                reactor(&thread, move || async move {
                    task(hub, shutdown)
                        .await
                        .map_err(|error| Failure::Io(io::Error::other(error)))
                })
            }),
        ));
    }

    /// Runs `task` as an output of `hub` on the runtime that runs
    /// [`run`](Self::run), started before any input: one that reads the
    /// hub by itself, such as a MoQ server. It is given the hub and the
    /// shutdown signal, and should end once the hub closes, which on
    /// shutdown follows the inputs' end. An error fails the runtime as an
    /// output's does.
    pub fn output<F, Fut, E>(&mut self, label: &str, task: F, hub: &Hub)
    where
        F: FnOnce(Hub, Shutdown) -> Fut + Send + 'static,
        Fut: Future<Output = Result<(), E>> + Send + 'static,
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let hub = self.adopt(hub);
        self.outputs.push((
            label.to_string(),
            Box::new(move |shutdown| {
                let task = task(hub, shutdown);
                Box::pin(async move { task.await.map_err(io::Error::other) })
            }),
        ));
    }

    /// Runs a stage over the broadcast `from` names in its hub, and
    /// publishes what the stage emits as the broadcast `to` names in its
    /// own: a transcode, a filter, any processing between hubs. To the
    /// runtime it is an input of `to`'s hub.
    ///
    /// `build` makes the stage on a thread of its own, once, so the stage
    /// need not be `Send`. GPU stages, whose devices are bound to the thread
    /// that opens them, run there as on a device worker, and the models they
    /// load are loaded once. The source broadcast is held from now, as
    /// [`write`](Self::write) holds its own, so a source that starts while
    /// the stage is built loses nothing. It is read in decode order with
    /// `lag`:
    ///
    /// - [`Lag::Lossless`] processes every frame, holding the source back
    ///   until the stage takes it, and ends with the source broadcast, as a
    ///   job over a file does.
    /// - Any other lag is live. A stage that falls behind skips ahead, a
    ///   group at a time, and the process follows `from` from one broadcast
    ///   to the next until shutdown, publishing `to` for each, from its
    ///   source's first event.
    ///
    /// At the end of each source broadcast, and on shutdown, the stage is
    /// flushed into `to`; it then takes the next broadcast's events.
    ///
    /// The source's timeline is continuous already, so what the stage emits
    /// loses its discontinuities on the way out, after the stage has seen
    /// them, and `to` takes its hub's timeline with a shift. That hub's
    /// rebase should allow steps longer than any a live stage skips, so it
    /// never splices. Separate hubs also keep the source from outputs that
    /// serve every broadcast of theirs, as MoQ servers do.
    pub fn process<F, S, E>(
        &mut self,
        from: (&Hub, &str),
        to: (&Hub, &str),
        lag: Lag,
        build: F,
    ) where
        F: FnOnce() -> Result<S, E> + Send + 'static,
        S: Stage<In = TrackEvent, Out = TrackEvent> + 'static,
        E: Into<Box<dyn std::error::Error + Send + Sync>>,
    {
        let (source, name) = (self.adopt(from.0), from.1.to_string());
        let (target, output) = (self.adopt(to.0), to.1.to_string());
        let first = source.subscribe(&name).map(|reader| reader.interleave(lag));
        let label = format!("process {name}");
        let thread = label.clone();
        self.inputs.push((
            label,
            Box::new(move |shutdown| {
                reactor(&thread, move || async move {
                    let mut stage =
                        build().map_err(|error| Failure::Io(io::Error::other(error)))?;
                    let mut events = first;
                    while let Some(interleave) = events.take() {
                        let ended =
                            relay(interleave, &mut stage, &target, &output, &shutdown)
                                .await?;
                        if !ended || lag == Lag::Lossless {
                            break;
                        }
                        events =
                            source.subscribe(&name).map(|reader| reader.interleave(lag));
                    }
                    Ok(())
                })
            }),
        ));
    }

    fn adopt(&mut self, hub: &Hub) -> Hub {
        self.hubs.push(hub.clone());
        hub.clone()
    }

    /// Starts every output, then every input, and waits for them all to
    /// end: on shutdown, or when they end by themselves, as files do. After
    /// a shutdown, once the inputs have ended, the hubs they published into
    /// are closed, and the outputs finish.
    pub async fn run(self) -> Result<(), RunError> {
        let Self {
            shutdown,
            inputs,
            outputs,
            hubs,
        } = self;
        let mut first = None;
        let mut fail = |error: RunError| {
            log::error!("{error}");
            shutdown.trigger();
            first.get_or_insert(error);
        };
        // Outputs first: lossless ones hold their broadcasts before any
        // input publishes.
        let mut writing = JoinSet::new();
        let mut labels = HashMap::new();
        for (output, prepare) in outputs {
            let task = writing.spawn(prepare(shutdown.clone()));
            labels.insert(task.id(), output);
        }
        let mut reading = JoinSet::new();
        for (input, start) in inputs {
            match start(shutdown.clone()) {
                Ok(done) => {
                    reading.spawn(async move { (input, done.await) });
                }
                Err(source) => fail(RunError::Spawn { input, source }),
            }
        }
        let mut closed = false;
        loop {
            if !closed && reading.is_empty() && shutdown.is_triggered() {
                for hub in &hubs {
                    hub.close();
                }
                closed = true;
            }
            if reading.is_empty() && writing.is_empty() {
                break;
            }
            tokio::select! {
                Some(joined) = reading.join_next(), if !reading.is_empty() => {
                    if let Some(error) = input_outcome(joined) {
                        fail(error);
                    }
                }
                Some(joined) = writing.join_next_with_id(), if !writing.is_empty() => {
                    if let Some(error) = output_outcome(joined, &mut labels) {
                        fail(error);
                    }
                }
                () = shutdown.triggered(), if !closed && reading.is_empty() => {}
            }
        }
        first.map_or(Ok(()), Err)
    }
}

/// Feeds a source broadcast's events through `stage` into the broadcast `to`
/// of `target`, published from the source's first event, until the source
/// ends or the runtime shuts down; then flushes the stage. Returns whether
/// the source ended.
async fn relay<S>(
    mut events: Interleave,
    stage: &mut S,
    target: &Hub,
    to: &str,
    shutdown: &Shutdown,
) -> Result<bool, Failure>
where
    S: Stage<In = TrackEvent, Out = TrackEvent>,
{
    let first = tokio::select! {
        event = events.next() => event,
        () = shutdown.triggered() => return Ok(false),
    };
    let Some(first) = first else {
        return Ok(true);
    };
    let mut publisher = target.publish(to)?;
    let mut sink = |event: TrackEvent| {
        if let Some(event) = continuous(event) {
            publisher.emit(event);
        }
    };
    stage.push(first, &mut sink);
    let ended = loop {
        tokio::select! {
            event = events.next() => match event {
                Some(event) => stage.push(event, &mut sink),
                None => break true,
            },
            () = shutdown.triggered() => break false,
        }
    };
    stage.flush(&mut sink);
    Ok(ended)
}

/// `event` without its discontinuity: a processed broadcast's timeline
/// continues across the ones its source spliced already.
fn continuous(mut event: TrackEvent) -> Option<TrackEvent> {
    match &mut event {
        TrackEvent::Discontinuity => return None,
        TrackEvent::Frame(_, frame) => {
            let flags = frame.flags_mut();
            *flags = flags.without(FrameFlags::DISCONTINUITY);
        }
        _ => {}
    }
    Some(event)
}

/// The error an input's end amounts to, if any.
fn input_outcome(joined: Result<(String, Outcome), JoinError>) -> Option<RunError> {
    // The waiters themselves never panic.
    let (input, outcome) = joined.ok()?;
    Some(match outcome {
        Ok(Ok(())) => {
            log::info!("input {input} ended");
            return None;
        }
        Ok(Err(Failure::Io(source))) => RunError::Input { input, source },
        Ok(Err(Failure::Publish(source))) => RunError::Publish { input, source },
        Err(_) => RunError::Panicked {
            task: format!("input {input}"),
        },
    })
}

/// The error an output's end amounts to, if any.
fn output_outcome(
    joined: Result<(task::Id, io::Result<()>), JoinError>,
    labels: &mut HashMap<task::Id, String>,
) -> Option<RunError> {
    let (id, outcome) = match joined {
        Ok((id, outcome)) => (id, Ok(outcome)),
        Err(error) => (error.id(), Err(error)),
    };
    let output = labels.remove(&id).unwrap_or_default();
    match outcome {
        Ok(Ok(())) => {
            log::info!("output {output} ended");
            None
        }
        Ok(Err(source)) => Some(RunError::Output { output, source }),
        Err(_) => Some(RunError::Panicked {
            task: format!("output {output}"),
        }),
    }
}

impl std::fmt::Debug for Supervisor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inputs: Vec<&str> =
            self.inputs.iter().map(|(name, _)| name.as_str()).collect();
        let outputs: Vec<&str> =
            self.outputs.iter().map(|(name, _)| name.as_str()).collect();
        f.debug_struct("Supervisor")
            .field("inputs", &inputs)
            .field("outputs", &outputs)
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
async fn accept<L, R, F, C>(
    mut listener: L,
    route: R,
    chain: F,
    hub: Hub,
    shutdown: Shutdown,
) -> Result<(), Failure>
where
    L: Listener,
    L::Session: Input,
    R: Fn(&SessionInfo) -> Option<String>,
    F: Fn(&Publisher) -> C,
    C: Inline<In = Bytes, Out = TrackEvent> + Send + 'static,
{
    let mut sessions = JoinSet::new();
    let result = loop {
        let Incoming {
            info,
            session: input,
        } = tokio::select! {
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
        let peer = peer(&info);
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
                    let paced = false;
                    if let Err(error) =
                        session(input, chain, publisher, paced, shutdown).await
                    {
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

/// Where a session comes from, for the log.
fn peer(info: &SessionInfo) -> String {
    info.peer
        .map_or_else(|| "a session".to_string(), |peer| peer.to_string())
}

fn reap(joined: Result<(), JoinError>) {
    if let Err(error) = joined
        && error.is_panic()
    {
        log::error!("a session panicked; it ended on its own");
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
    D::Session: Input,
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
                            session(input, chain, publisher, false, shutdown.clone())
                                .await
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
        if !pause(&shutdown, &mut wait, backoff).await {
            return Ok(());
        }
    }
}

/// Waits `wait` before the next dial, and doubles it up to `backoff.max`;
/// `false` on shutdown.
async fn pause(shutdown: &Shutdown, wait: &mut Duration, backoff: Backoff) -> bool {
    tokio::select! {
        biased;
        () = shutdown.triggered() => return false,
        () = tokio::time::sleep(*wait) => {}
    }
    *wait = wait.saturating_mul(2).min(backoff.max);
    true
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
    session(input, chain, publisher, true, shutdown).await?;
    Ok(())
}

/// Reads `input` through `chain` into `publisher` until the input ends, a
/// newer session replaces this one, or the runtime shuts down; then
/// finishes the chain and closes the input. A `paced` session waits for
/// the broadcast's lossless readers before each read. Dropping the
/// publisher applies the hub's disconnect policy.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "debug", skip_all, fields(broadcast = publisher.name()))
)]
async fn session<I, C>(
    mut input: I,
    mut chain: C,
    mut publisher: Publisher,
    paced: bool,
    shutdown: Shutdown,
) -> io::Result<()>
where
    I: Input,
    C: Inline<In = Bytes, Out = TrackEvent>,
{
    let result = loop {
        if paced {
            tokio::select! {
                biased;
                () = shutdown.triggered() => break Ok(()),
                () = publisher.ready() => {}
            }
        }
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

/// The accept loop of a listener serving broadcasts, which spawns a task per
/// session. It stops accepting on shutdown and waits for its sessions,
/// which end with their broadcasts.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "debug", skip_all))]
async fn serve<L, R, F, M>(
    mut listener: L,
    route: R,
    mux: F,
    hub: Hub,
    shutdown: Shutdown,
) -> io::Result<()>
where
    L: Listener,
    L::Session: Output,
    R: Fn(&SessionInfo) -> Option<String>,
    F: Fn() -> M,
    M: Inline<In = TrackEvent, Out = Bytes> + Send + 'static,
{
    let mut sessions = JoinSet::new();
    let result = loop {
        let Incoming { info, session } = tokio::select! {
            biased;
            () = shutdown.triggered() => break Ok(()),
            Some(joined) = sessions.join_next(), if !sessions.is_empty() => {
                reap(joined);
                continue;
            }
            accepted = listener.accept() => match accepted {
                Ok(incoming) => incoming,
                Err(error) => {
                    shutdown.trigger();
                    break Err(error);
                }
            },
        };
        let peer = peer(&info);
        let Some((name, broadcast)) =
            route(&info).and_then(|name| hub.get(&name).map(|reader| (name, reader)))
        else {
            log::warn!(
                "refused {peer}: no live broadcast for stream id {:?}",
                info.stream_id
            );
            sessions.spawn(async move {
                let _ = session.close().await;
            });
            continue;
        };
        log::info!("{peer} receives {name}");
        let interleave = broadcast.interleave(Lag::Live);
        let mux = mux();
        sessions.spawn(async move {
            match deliver(interleave, mux, session).await {
                Ok(()) => log::info!("{name} ended for {peer}"),
                Err(error) => {
                    log::info!("the session of {peer} for {name} ended: {error}")
                }
            }
        });
    };
    while let Some(joined) = sessions.join_next().await {
        reap(joined);
    }
    result
}

/// A push output: waits for its broadcast, dials, delivers it, and dials
/// again.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "debug", skip_all, fields(broadcast = %name))
)]
async fn push<D, F, M>(
    name: String,
    mut dialer: D,
    backoff: Backoff,
    mux: F,
    hub: Hub,
    shutdown: Shutdown,
) -> io::Result<()>
where
    D: Dialer,
    D::Session: Output,
    F: Fn() -> M,
    M: Inline<In = TrackEvent, Out = Bytes> + Send + 'static,
{
    let mut events = hub.watch();
    loop {
        let broadcast = loop {
            let event = tokio::select! {
                biased;
                () = shutdown.triggered() => return Ok(()),
                event = events.next() => event,
            };
            match event {
                Some(HubEvent::Started {
                    name: started,
                    reader,
                }) if started == name => {
                    break reader;
                }
                Some(_) => {}
                None => return Ok(()), // the hub closed
            }
        };
        let mut wait = backoff.initial;
        while !broadcast.catalog().borrow().closed {
            let dialed = tokio::select! {
                biased;
                () = shutdown.triggered() => return Ok(()),
                dialed = dialer.dial() => dialed,
            };
            match dialed {
                Ok(output) => {
                    log::info!("pushing {name}");
                    wait = backoff.initial;
                    match deliver(broadcast.interleave(Lag::Live), mux(), output).await {
                        Ok(()) => break,
                        Err(error) => {
                            log::warn!("the session pushing {name} failed: {error}")
                        }
                    }
                }
                Err(error) => {
                    log::warn!(
                        "dialing to push {name} failed, again in {wait:?}: {error}"
                    );
                }
            }
            if !pause(&shutdown, &mut wait, backoff).await {
                return Ok(());
            }
        }
        log::info!("{name} ended; waiting for it to start again");
    }
}

/// Writes what `interleave` delivers through `mux` to `output` until the
/// broadcast ends, then closes the output.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "debug", skip_all))]
async fn deliver<M, O>(
    mut interleave: Interleave,
    mut mux: M,
    mut output: O,
) -> io::Result<()>
where
    M: Inline<In = TrackEvent, Out = Bytes>,
    O: Output,
{
    let mut chunks = Vec::new();
    let written = async {
        while let Some(event) = interleave.next().await {
            mux.push(event, &mut chunks);
            for chunk in chunks.drain(..) {
                output.write(chunk).await?;
            }
        }
        mux.flush(&mut chunks);
        for chunk in chunks.drain(..) {
            output.write(chunk).await?;
        }
        Ok(())
    }
    .await;
    // The broadcast need not wait for this output any longer.
    drop(interleave);
    let closed = output.close().await;
    written.and(closed)
}
