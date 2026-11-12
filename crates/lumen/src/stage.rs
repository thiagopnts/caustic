//! Synchronous, push-based processing stages.
//!
//! A [`Stage`] turns each input into zero or more outputs pushed into an
//! [`Emit`] target. Chained stages ([`Stage::then`]) fuse into one
//! monomorphized call chain, with no channel, allocation, or wakeup between
//! them. Work crosses a thread only where it is [`isolate`]d.
//!
//! Byte- and packet-rate work stays fused: 100 Mbit/s of MPEG-TS is about
//! 66,500 packets per second. Frame-rate work, at hundreds of items per
//! second, may cross channels freely.

use std::convert::Infallible;
use std::future::Future;
use std::marker::PhantomData;
use std::sync::mpsc::{self, TrySendError};
use std::thread::JoinHandle;

use crate::codec::Codec;
use crate::frame::Frame;
use crate::track::{TrackEvent, TrackId, TrackInfo};

/// Where a stage pushes its outputs.
pub trait Emit<T> {
    /// Accepts one output.
    fn emit(&mut self, item: T);
}

impl<T, F: FnMut(T)> Emit<T> for F {
    fn emit(&mut self, item: T) {
        self(item);
    }
}

impl<T> Emit<T> for Vec<T> {
    fn emit(&mut self, item: T) {
        self.push(item);
    }
}

/// A synchronous, push-based processing step.
pub trait Stage {
    /// What the stage consumes.
    type In;
    /// What the stage produces.
    type Out;

    /// Processes one input, emitting any outputs it completes.
    fn push(&mut self, input: Self::In, out: &mut impl Emit<Self::Out>);

    /// Emits anything still buffered at the end of the stream.
    fn flush(&mut self, _out: &mut impl Emit<Self::Out>) {}

    /// Feeds this stage's outputs into `next`, fused.
    fn then<S>(self, next: S) -> Then<Self, S>
    where
        Self: Sized,
        S: Stage<In = Self::Out>,
    {
        Then {
            first: self,
            second: next,
        }
    }

    /// Feeds every input to both this stage and `other`: a tee, zero-copy for
    /// shared inputs such as `Bytes` or pictures.
    fn fork<S>(self, other: S) -> Fork<Self, S>
    where
        Self: Sized,
        Self::In: Clone,
        S: Stage<In = Self::In, Out = Self::Out>,
    {
        Fork {
            left: self,
            right: other,
        }
    }
}

/// A stage whose per-input work is bounded and never blocks, so it may run
/// on an I/O reactor next to the socket feeding it.
///
/// Parsers, packagers, and the timeline are `Inline`. Encoders and decoders
/// are not; they move off the reactor through [`isolate`]. [`drive`] accepts
/// only `Inline` chains, so running an encoder on the reactor does not
/// compile:
///
/// ```compile_fail
/// # use lumen::stage::{drive, Emit, Source, Stage};
/// struct Encoder;
/// impl Stage for Encoder {
///     type In = u32;
///     type Out = u32;
///     fn push(&mut self, input: u32, out: &mut impl Emit<u32>) { out.emit(input) }
/// }
/// # struct Numbers(Vec<u32>);
/// # impl Source for Numbers {
/// #     type Item = u32;
/// #     fn next(&mut self) -> impl std::future::Future<Output = Option<u32>> + Send {
/// #         std::future::ready(self.0.pop())
/// #     }
/// # }
/// let _ = drive(Numbers(vec![1]), Encoder, Vec::new());
/// ```
///
/// The same chain compiles once the stage declares itself `Inline`:
///
/// ```
/// # use lumen::stage::{drive, Emit, Inline, Source, Stage};
/// struct Parser;
/// impl Stage for Parser {
///     type In = u32;
///     type Out = u32;
///     fn push(&mut self, input: u32, out: &mut impl Emit<u32>) { out.emit(input) }
/// }
/// impl Inline for Parser {}
/// # struct Numbers(Vec<u32>);
/// # impl Source for Numbers {
/// #     type Item = u32;
/// #     fn next(&mut self) -> impl std::future::Future<Output = Option<u32>> + Send {
/// #         std::future::ready(self.0.pop())
/// #     }
/// # }
/// let _ = drive(Numbers(vec![1]), Parser, Vec::new());
/// ```
pub trait Inline: Stage {}

/// Two fused stages; see [`Stage::then`].
#[derive(Debug)]
pub struct Then<A, B> {
    first: A,
    second: B,
}

impl<A, B> Stage for Then<A, B>
where
    A: Stage,
    B: Stage<In = A::Out>,
{
    type In = A::In;
    type Out = B::Out;

    fn push(&mut self, input: A::In, out: &mut impl Emit<B::Out>) {
        let second = &mut self.second;
        self.first
            .push(input, &mut |item: A::Out| second.push(item, out));
    }

    fn flush(&mut self, out: &mut impl Emit<B::Out>) {
        let second = &mut self.second;
        self.first.flush(&mut |item: A::Out| second.push(item, out));
        self.second.flush(out);
    }
}

impl<A, B> Inline for Then<A, B>
where
    A: Inline,
    B: Inline<In = A::Out>,
{
}

/// A tee; see [`Stage::fork`].
#[derive(Debug)]
pub struct Fork<A, B> {
    left: A,
    right: B,
}

impl<A, B> Stage for Fork<A, B>
where
    A: Stage,
    A::In: Clone,
    B: Stage<In = A::In, Out = A::Out>,
{
    type In = A::In;
    type Out = A::Out;

    fn push(&mut self, input: A::In, out: &mut impl Emit<A::Out>) {
        self.left.push(input.clone(), out);
        self.right.push(input, out);
    }

    fn flush(&mut self, out: &mut impl Emit<A::Out>) {
        self.left.flush(out);
        self.right.flush(out);
    }
}

impl<A, B> Inline for Fork<A, B>
where
    A: Inline,
    A::In: Clone,
    B: Inline<In = A::In, Out = A::Out>,
{
}

/// Runs a per-track stage over every `C` track of a [`TrackEvent`] stream
/// and passes every other track through untouched.
///
/// `factory` creates one stage per track when the track is announced. If a
/// later announcement gives the track another codec, its stage is flushed
/// and retired.
pub fn map_codec<C, F, S>(factory: F) -> MapCodec<C, F, S>
where
    C: Codec,
    F: FnMut(&TrackInfo) -> S,
    S: Stage<In = Frame<C>, Out = Frame<C>>,
{
    MapCodec {
        factory,
        tracks: Vec::new(),
        _codec: PhantomData,
    }
}

/// See [`map_codec`].
pub struct MapCodec<C, F, S> {
    factory: F,
    tracks: Vec<(TrackId, S)>,
    _codec: PhantomData<fn() -> C>,
}

impl<C, F, S> Stage for MapCodec<C, F, S>
where
    C: Codec,
    F: FnMut(&TrackInfo) -> S,
    S: Stage<In = Frame<C>, Out = Frame<C>>,
{
    type In = TrackEvent;
    type Out = TrackEvent;

    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<TrackEvent>) {
        match event {
            TrackEvent::Added(info) => {
                let existing = self.tracks.iter().position(|(id, _)| *id == info.id);
                match (info.is::<C>(), existing) {
                    (true, None) => {
                        let stage = (self.factory)(&info);
                        self.tracks.push((info.id, stage));
                    }
                    (false, Some(index)) => {
                        log::debug!("track {} is no longer {}", info.id, C::NAME);
                        let (id, mut stage) = self.tracks.swap_remove(index);
                        stage.flush(&mut |frame: Frame<C>| {
                            out.emit(TrackEvent::frame(id, frame))
                        });
                    }
                    _ => {}
                }
                out.emit(TrackEvent::Added(info));
            }
            TrackEvent::Frame(id, frame) => {
                let Some((_, stage)) =
                    self.tracks.iter_mut().find(|(track, _)| *track == id)
                else {
                    out.emit(TrackEvent::Frame(id, frame));
                    return;
                };
                match C::try_from_any(frame) {
                    Ok(frame) => stage.push(frame, &mut |frame: Frame<C>| {
                        out.emit(TrackEvent::frame(id, frame))
                    }),
                    Err(frame) => out.emit(TrackEvent::Frame(id, frame)),
                }
            }
            TrackEvent::Removed(id) => {
                if let Some(index) =
                    self.tracks.iter().position(|(track, _)| *track == id)
                {
                    let (_, mut stage) = self.tracks.swap_remove(index);
                    stage.flush(&mut |frame: Frame<C>| {
                        out.emit(TrackEvent::frame(id, frame))
                    });
                }
                out.emit(TrackEvent::Removed(id));
            }
            TrackEvent::Discontinuity => out.emit(TrackEvent::Discontinuity),
        }
    }

    fn flush(&mut self, out: &mut impl Emit<TrackEvent>) {
        for (id, stage) in &mut self.tracks {
            let id = *id;
            stage.flush(&mut |frame: Frame<C>| out.emit(TrackEvent::frame(id, frame)));
        }
    }
}

impl<C, F, S> Inline for MapCodec<C, F, S>
where
    C: Codec,
    F: FnMut(&TrackInfo) -> S,
    S: Inline<In = Frame<C>, Out = Frame<C>>,
{
}

/// The output of a deriving stage: the (possibly rewritten) parent frame, or
/// a frame of the derived track.
#[derive(Debug)]
#[non_exhaustive]
pub enum Split<P, D> {
    /// A frame of the parent track.
    Primary(P),
    /// A frame of the derived track.
    Derived(D),
}

/// Extracts a `D` track out of every `C` track, such as a timecode track out
/// of video SEI for clients that cannot read it in-band.
///
/// `factory` returns the stage for a new parent track, plus the id and
/// configuration of the track it derives. The derived track is announced
/// lazily, with its first frame, so a stream that never carries what it
/// extracts never advertises the track.
pub fn derive<C, D, F, S>(factory: F) -> Derive<C, D, F, S>
where
    C: Codec,
    D: Codec,
    F: FnMut(&TrackInfo) -> (S, TrackId, D::Config),
    S: Stage<In = Frame<C>, Out = Split<Frame<C>, Frame<D>>>,
{
    Derive {
        factory,
        tracks: Vec::new(),
        _codecs: PhantomData,
    }
}

/// See [`derive`].
pub struct Derive<C, D, F, S> {
    factory: F,
    tracks: Vec<Derivation<S>>,
    _codecs: PhantomData<fn() -> (C, D)>,
}

struct Derivation<S> {
    parent: TrackId,
    child: TrackInfo,
    announced: bool,
    stage: S,
}

impl<S> Derivation<S> {
    /// Flushes the stage and ends the derived track, if it was announced.
    fn retire<C, D>(mut self, out: &mut impl Emit<TrackEvent>)
    where
        C: Codec,
        D: Codec,
        S: Stage<In = Frame<C>, Out = Split<Frame<C>, Frame<D>>>,
    {
        let Self {
            parent,
            child,
            announced,
            stage,
        } = &mut self;
        stage.flush(&mut |split: Split<Frame<C>, Frame<D>>| {
            route(*parent, child, announced, split, out)
        });
        if self.announced {
            out.emit(TrackEvent::Removed(self.child.id));
        }
    }
}

impl<C, D, F, S> Stage for Derive<C, D, F, S>
where
    C: Codec,
    D: Codec,
    F: FnMut(&TrackInfo) -> (S, TrackId, D::Config),
    S: Stage<In = Frame<C>, Out = Split<Frame<C>, Frame<D>>>,
{
    type In = TrackEvent;
    type Out = TrackEvent;

    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<TrackEvent>) {
        match event {
            TrackEvent::Added(info) => {
                let existing = self.tracks.iter().position(|d| d.parent == info.id);
                match (info.is::<C>(), existing) {
                    (true, None) => {
                        let (stage, id, config) = (self.factory)(&info);
                        let child = TrackInfo::new::<D>(id, config, info.timescale)
                            .derived_from(info.id);
                        self.tracks.push(Derivation {
                            parent: info.id,
                            child,
                            announced: false,
                            stage,
                        });
                    }
                    (false, Some(index)) => {
                        log::debug!("track {} is no longer {}", info.id, C::NAME);
                        self.tracks.swap_remove(index).retire(out);
                    }
                    _ => {}
                }
                out.emit(TrackEvent::Added(info));
            }
            TrackEvent::Frame(id, frame) => {
                let Some(Derivation {
                    parent,
                    child,
                    announced,
                    stage,
                }) = self.tracks.iter_mut().find(|d| d.parent == id)
                else {
                    out.emit(TrackEvent::Frame(id, frame));
                    return;
                };
                match C::try_from_any(frame) {
                    Ok(frame) => {
                        stage.push(frame, &mut |split: Split<Frame<C>, Frame<D>>| {
                            route(*parent, child, announced, split, out)
                        })
                    }
                    Err(frame) => out.emit(TrackEvent::Frame(id, frame)),
                }
            }
            TrackEvent::Removed(id) => {
                if let Some(index) = self.tracks.iter().position(|d| d.parent == id) {
                    self.tracks.swap_remove(index).retire(out);
                }
                out.emit(TrackEvent::Removed(id));
            }
            TrackEvent::Discontinuity => out.emit(TrackEvent::Discontinuity),
        }
    }

    fn flush(&mut self, out: &mut impl Emit<TrackEvent>) {
        for Derivation {
            parent,
            child,
            announced,
            stage,
        } in &mut self.tracks
        {
            stage.flush(&mut |split: Split<Frame<C>, Frame<D>>| {
                route(*parent, child, announced, split, out)
            });
        }
    }
}

impl<C, D, F, S> Inline for Derive<C, D, F, S>
where
    C: Codec,
    D: Codec,
    F: FnMut(&TrackInfo) -> (S, TrackId, D::Config),
    S: Inline<In = Frame<C>, Out = Split<Frame<C>, Frame<D>>>,
{
}

fn route<C: Codec, D: Codec>(
    parent: TrackId,
    child: &TrackInfo,
    announced: &mut bool,
    split: Split<Frame<C>, Frame<D>>,
    out: &mut impl Emit<TrackEvent>,
) {
    match split {
        Split::Primary(frame) => out.emit(TrackEvent::frame(parent, frame)),
        Split::Derived(frame) => {
            if !*announced {
                *announced = true;
                out.emit(TrackEvent::Added(child.clone()));
            }
            out.emit(TrackEvent::frame(child.id, frame));
        }
    }
}

/// The worker thread of an isolated stage could not be started.
#[derive(Debug, thiserror::Error)]
#[error("failed to spawn the worker thread `{name}`")]
pub struct SpawnError {
    name: String,
    #[source]
    source: std::io::Error,
}

impl SpawnError {
    /// The name the worker would have had.
    pub fn name(&self) -> &str {
        &self.name
    }
}

/// Moves `stage` onto a worker thread of its own, feeding its outputs to
/// `sink` there.
///
/// Returns the reactor side, an [`Inline`] terminal stage that hands inputs
/// over without blocking, and the worker, which returns the sink once the
/// reactor side is dropped and the stage has flushed. The handoff holds up to
/// `depth` inputs; see [`Isolated`] for what happens beyond that.
pub fn isolate<S, O>(
    name: &str,
    stage: S,
    sink: O,
    depth: usize,
) -> Result<(Isolated<S::In>, JoinHandle<O>), SpawnError>
where
    S: Stage + Send + 'static,
    S::In: Send + 'static,
    O: Emit<S::Out> + Send + 'static,
{
    isolate_with(name, move || stage, sink, depth)
}

/// [`isolate`] for a stage that must be built on its worker thread, such as
/// a GPU session or other thread-affine state. The stage then need not be
/// `Send`: only `build`, the inputs, and the sink cross threads.
pub fn isolate_with<F, S, O>(
    name: &str,
    build: F,
    mut sink: O,
    depth: usize,
) -> Result<(Isolated<S::In>, JoinHandle<O>), SpawnError>
where
    F: FnOnce() -> S + Send + 'static,
    S: Stage,
    S::In: Send + 'static,
    O: Emit<S::Out> + Send + 'static,
{
    let (tx, rx) = mpsc::sync_channel(depth);
    #[cfg(feature = "tracing")]
    let span_name = name.to_owned();
    let worker = std::thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            #[cfg(feature = "tracing")]
            let _span = tracing::trace_span!("isolated", name = %span_name).entered();
            let mut stage = build();
            for input in rx {
                stage.push(input, &mut sink);
            }
            stage.flush(&mut sink);
            sink
        })
        .map_err(|source| SpawnError {
            name: name.to_owned(),
            source,
        })?;
    let isolated = Isolated {
        tx,
        name: name.to_owned(),
        dropped: 0,
        behind: false,
        stopped: false,
    };
    Ok((isolated, worker))
}

/// The reactor side of an [`isolate`]d stage.
///
/// It never blocks. An input that arrives while the worker is `depth` inputs
/// behind, or after the worker has stopped, is dropped and counted; the
/// first drop of each stretch is logged.
pub struct Isolated<T> {
    tx: mpsc::SyncSender<T>,
    name: String,
    dropped: u64,
    behind: bool,
    stopped: bool,
}

impl<T> Isolated<T> {
    /// The worker's name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Inputs dropped so far.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

impl<T> Stage for Isolated<T> {
    type In = T;
    type Out = Infallible;

    fn push(&mut self, input: T, _out: &mut impl Emit<Infallible>) {
        match self.tx.try_send(input) {
            Ok(()) => {
                if self.behind {
                    self.behind = false;
                    log::info!(
                        "worker `{}` caught up after {} dropped inputs",
                        self.name,
                        self.dropped
                    );
                }
            }
            Err(TrySendError::Full(_)) => {
                self.dropped += 1;
                if !self.behind {
                    self.behind = true;
                    log::warn!(
                        "worker `{}` is falling behind; dropping inputs",
                        self.name
                    );
                }
            }
            Err(TrySendError::Disconnected(_)) => {
                self.dropped += 1;
                if !self.stopped {
                    self.stopped = true;
                    log::error!(
                        "worker `{}` has stopped; dropping its inputs",
                        self.name
                    );
                }
            }
        }
    }
}

impl<T> Inline for Isolated<T> {}

/// An asynchronous producer of inputs: a socket, a file, a channel.
pub trait Source {
    /// What the source yields.
    type Item;

    /// The next input; `None` at the end of the stream.
    fn next(&mut self) -> impl Future<Output = Option<Self::Item>> + Send;
}

/// Pulls `source` to exhaustion through the inline `stage` into `out`, then
/// flushes the stage and returns `out`.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
pub async fn drive<S, P, O>(mut source: S, mut stage: P, mut out: O) -> O
where
    S: Source,
    P: Inline<In = S::Item>,
    O: Emit<P::Out>,
{
    while let Some(input) = source.next().await {
        stage.push(input, &mut out);
    }
    stage.flush(&mut out);
    out
}
