//! Stages: fusion, per-codec stages, derived tracks, isolation, and driving.

mod common;

use std::cell::Cell;
use std::convert::Infallible;
use std::marker::PhantomData;
use std::pin::pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, Codec, H264, Kind, Opaque, OpaqueConfig, OpaqueFormat};
use lumen::frame::Frame;
use lumen::stage::{
    Emit, Inline, Source, Split, Stage, derive, drive, isolate, isolate_with, map_codec,
};
use lumen::time::{Timescale, Timestamp};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

/// A per-track stage generic over the codec: moves its track's timeline to
/// start at zero.
struct ZeroBase<C> {
    origin: Option<Timestamp>,
    _codec: PhantomData<fn() -> C>,
}

impl<C> ZeroBase<C> {
    fn new() -> Self {
        Self {
            origin: None,
            _codec: PhantomData,
        }
    }
}

impl<C: Codec> Stage for ZeroBase<C> {
    type In = Frame<C>;
    type Out = Frame<C>;

    fn push(&mut self, mut frame: Frame<C>, out: &mut impl Emit<Frame<C>>) {
        let origin = *self.origin.get_or_insert(frame.pts);
        frame.pts = Timestamp::new(frame.pts.since(origin), frame.pts.scale());
        out.emit(frame);
    }
}

impl<C: Codec> Inline for ZeroBase<C> {}

#[test]
fn per_codec_stages_touch_only_their_codec() {
    let mut chain = map_codec::<H264, _, _>(|_: &TrackInfo| ZeroBase::new());
    let mut out = Vec::new();
    chain.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);
    chain.push(TrackEvent::Added(aac_track(AUDIO_1)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_000, &[IDR])), &mut out);
    chain.push(TrackEvent::frame(AUDIO_1, audio(1_000)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_040, &[SLICE])), &mut out);

    let video: Vec<_> = frames::<H264>(&out, VIDEO).iter().map(|f| f.pts).collect();
    assert_eq!(video, [at(0), at(40)]);
    let audio: Vec<_> = frames::<Aac>(&out, AUDIO_1).iter().map(|f| f.pts).collect();
    assert_eq!(audio, [at(1_000)]);
}

/// Passes frames through, counting how often it is flushed.
struct Tally(Arc<AtomicUsize>);

impl Stage for Tally {
    type In = Frame<H264>;
    type Out = Frame<H264>;

    fn push(&mut self, frame: Frame<H264>, out: &mut impl Emit<Frame<H264>>) {
        out.emit(frame);
    }

    fn flush(&mut self, _out: &mut impl Emit<Frame<H264>>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl Inline for Tally {}

#[test]
fn per_codec_stages_retire_when_their_track_changes_codec() {
    let flushed = Arc::new(AtomicUsize::new(0));
    let counter = flushed.clone();
    let mut chain = map_codec::<H264, _, _>(move |_: &TrackInfo| Tally(counter.clone()));
    let mut out = Vec::new();
    chain.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);

    // The PID now carries MPEG-2 video, which passes through unparsed.
    let mpeg2 = OpaqueConfig {
        kind: Kind::Video,
        format: OpaqueFormat::Ts {
            stream_type: 0x02,
            descriptors: Bytes::new(),
        },
    };
    let info = TrackInfo::new::<Opaque>(VIDEO, mpeg2, Timescale::MPEG);
    chain.push(TrackEvent::Added(info), &mut out);
    assert_eq!(flushed.load(Ordering::SeqCst), 1, "flushed and retired");
    let frame = Frame::<Opaque>::new(at(0), Bytes::from_static(&[0, 0, 1, 0xb3]));
    chain.push(TrackEvent::frame(VIDEO, frame), &mut out);
    assert!(matches!(out.last(), Some(TrackEvent::Frame(VIDEO, _))));
    chain.flush(&mut out);
    assert_eq!(flushed.load(Ordering::SeqCst), 1, "not flushed again");
}

/// Copies the SEI NAL units of H.264 access units into a data track of their
/// own; the bitstream stays whole.
struct CopySei;

impl Stage for CopySei {
    type In = Frame<H264>;
    type Out = Split<Frame<H264>, Frame<Opaque>>;

    fn push(&mut self, frame: Frame<H264>, out: &mut impl Emit<Self::Out>) {
        for unit in frame.payload.units() {
            if unit.first().map(|b| b & 0x1f) == Some(6) {
                out.emit(Split::Derived(Frame::new(frame.pts, unit.clone()).key()));
            }
        }
        out.emit(Split::Primary(frame));
    }
}

impl Inline for CopySei {}

const SEI_TRACK: TrackId = TrackId(0x900);

fn sei_config() -> OpaqueConfig {
    OpaqueConfig {
        kind: Kind::Data,
        format: OpaqueFormat::Codec("sei".into()),
    }
}

#[test]
fn derived_tracks_are_announced_with_their_first_frame() {
    let mut chain =
        derive::<H264, Opaque, _, _>(|_: &TrackInfo| (CopySei, SEI_TRACK, sei_config()))
            .then(map_codec::<H264, _, _>(|_: &TrackInfo| ZeroBase::new()));
    let mut out = Vec::new();
    chain.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(500, &[IDR])), &mut out);
    let sei_tracks = |events: &[TrackEvent]| {
        announced(events)
            .into_iter()
            .filter(|info| info.is::<Opaque>())
            .collect::<Vec<_>>()
    };
    assert!(sei_tracks(&out).is_empty(), "no SEI yet, no SEI track");

    chain.push(
        TrackEvent::frame(VIDEO, picture(540, &[SEI, SLICE])),
        &mut out,
    );
    chain.push(
        TrackEvent::frame(VIDEO, picture(580, &[SEI, SLICE])),
        &mut out,
    );
    let [sei_track] = sei_tracks(&out).try_into().unwrap();
    assert_eq!(sei_track.id, SEI_TRACK);
    assert_eq!(sei_track.parent, Some(VIDEO));
    assert_eq!(sei_track.config::<Opaque>(), Some(&sei_config()));
    assert_eq!(frames::<Opaque>(&out, SEI_TRACK).len(), 2);

    // The fused chain kept the bitstream whole and rebased the pictures.
    let video = frames::<H264>(&out, VIDEO);
    assert_eq!(video[1].payload.units().len(), 2);
    assert_eq!(video[1].pts, at(40));

    // Removing the parent ends the derived track too.
    chain.push(TrackEvent::Removed(VIDEO), &mut out);
    let removed: Vec<_> = out
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Removed(id) => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(removed, [SEI_TRACK, VIDEO]);
}

#[test]
fn forks_tee_inputs_to_both_branches() {
    struct Tag(&'static str);

    impl Stage for Tag {
        type In = Bytes;
        type Out = (&'static str, usize);

        fn push(&mut self, input: Bytes, out: &mut impl Emit<Self::Out>) {
            out.emit((self.0, input.len()));
        }
    }

    let mut tee = Tag("raw").fork(Tag("demux"));
    let mut out = Vec::new();
    tee.push(Bytes::from_static(&[0x47; 188]), &mut out);
    assert_eq!(out, [("raw", 188), ("demux", 188)]);
}

fn never() -> impl Emit<Infallible> {
    |never: Infallible| match never {}
}

#[test]
fn isolated_stages_run_on_their_own_thread() {
    let (mut handoff, worker) =
        isolate("zero-base", ZeroBase::<Aac>::new(), Vec::new(), 64).unwrap();
    for i in 0..8 {
        handoff.push(audio(1_000 + i * 21), &mut never());
    }
    assert_eq!(handoff.dropped(), 0);
    assert_eq!(handoff.name(), "zero-base");
    drop(handoff);
    let rebased: Vec<Frame<Aac>> = worker.join().unwrap();
    assert_eq!(rebased.len(), 8);
    assert_eq!(rebased[0].pts, at(0));
}

#[test]
fn thread_affine_stages_are_built_on_their_worker() {
    /// Holds an `Rc`, so it can never cross threads.
    struct Local(Rc<Cell<u32>>);

    impl Stage for Local {
        type In = u32;
        type Out = (u32, u32, Option<String>);

        fn push(&mut self, input: u32, out: &mut impl Emit<Self::Out>) {
            self.0.set(self.0.get() + 1);
            let thread = std::thread::current().name().map(str::to_owned);
            out.emit((input, self.0.get(), thread));
        }
    }

    let (mut handoff, worker) =
        isolate_with("device", || Local(Rc::new(Cell::new(0))), Vec::new(), 4).unwrap();
    handoff.push(10, &mut never());
    handoff.push(20, &mut never());
    drop(handoff);
    let device = Some("device".to_owned());
    assert_eq!(
        worker.join().unwrap(),
        [(10, 1, device.clone()), (20, 2, device)]
    );
}

/// Holds each input until released, reporting when it starts on one.
struct Gate {
    started: mpsc::Sender<u32>,
    release: mpsc::Receiver<()>,
}

impl Stage for Gate {
    type In = u32;
    type Out = u32;

    fn push(&mut self, input: u32, out: &mut impl Emit<u32>) {
        self.started.send(input).unwrap();
        self.release.recv().unwrap();
        out.emit(input);
    }
}

#[test]
fn isolated_handoffs_drop_rather_than_block() {
    let (started_tx, started) = mpsc::channel();
    let (release, release_rx) = mpsc::channel();
    let gate = Gate {
        started: started_tx,
        release: release_rx,
    };
    let (mut handoff, worker) = isolate("gate", gate, Vec::new(), 1).unwrap();
    handoff.push(1, &mut never());
    assert_eq!(
        started.recv().unwrap(),
        1,
        "the worker is busy with the first input"
    );
    handoff.push(2, &mut never());
    handoff.push(3, &mut never());
    handoff.push(4, &mut never());
    assert_eq!(
        handoff.dropped(),
        2,
        "one waits in the handoff, two are dropped"
    );

    release.send(()).unwrap();
    assert_eq!(started.recv().unwrap(), 2);
    release.send(()).unwrap();
    drop(handoff);
    assert_eq!(worker.join().unwrap(), [1, 2]);
}

#[test]
fn isolated_handoffs_count_what_a_stopped_worker_misses() {
    struct Crash;

    impl Stage for Crash {
        type In = u32;
        type Out = u32;

        fn push(&mut self, _input: u32, _out: &mut impl Emit<u32>) {
            panic!("the encoder crashed");
        }
    }

    let (mut handoff, worker) = isolate("doomed", Crash, Vec::new(), 4).unwrap();
    handoff.push(1, &mut never());
    assert!(worker.join().is_err(), "the worker panicked");
    handoff.push(2, &mut never());
    handoff.push(3, &mut never());
    assert_eq!(handoff.dropped(), 2);
}

/// Yields packets from a list, always ready.
struct Packets(std::vec::IntoIter<u32>);

impl Source for Packets {
    type Item = u32;

    fn next(&mut self) -> impl Future<Output = Option<u32>> + Send {
        std::future::ready(self.0.next())
    }
}

/// Sums inputs in pairs, emitting a lone leftover when flushed.
struct Pairs(Option<u32>);

impl Stage for Pairs {
    type In = u32;
    type Out = u32;

    fn push(&mut self, input: u32, out: &mut impl Emit<u32>) {
        match self.0.take() {
            Some(first) => out.emit(first + input),
            None => self.0 = Some(input),
        }
    }

    fn flush(&mut self, out: &mut impl Emit<u32>) {
        if let Some(left) = self.0.take() {
            out.emit(left);
        }
    }
}

impl Inline for Pairs {}

#[test]
fn drive_pulls_the_source_through_the_chain_and_flushes() {
    let packets = Packets(vec![1, 2, 3, 4, 5].into_iter());
    let mut driven = pin!(drive(packets, Pairs(None), Vec::new()));
    let mut context = Context::from_waker(Waker::noop());
    let Poll::Ready(out) = driven.as_mut().poll(&mut context) else {
        panic!("a source that is always ready finishes in one poll");
    };
    assert_eq!(out, [3, 7, 5]);
}
