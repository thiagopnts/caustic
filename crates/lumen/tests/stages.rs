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
use std::time::{Duration, Instant};

use bytes::Bytes;
use common::*;
use lumen::codec::{
    Aac, AnyFrame, Codec, H264, H265, Kind, Opaque, OpaqueConfig, OpaqueFormat,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::{
    Emit, Inline, Source, Split, Stage, derive, drive, drop_late_with, isolate,
    isolate_with, map_codec, retain, transcode,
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

/// Re-codes H.264 access units as H.265 ones with the same units, holding
/// each back until the next, as a decoder and encoder would; it counts its
/// flushes.
struct Recode {
    held: Option<Frame<H265>>,
    flushed: Rc<Cell<usize>>,
}

impl Recode {
    fn new(flushed: &Rc<Cell<usize>>) -> Self {
        Self {
            held: None,
            flushed: flushed.clone(),
        }
    }
}

impl Stage for Recode {
    type In = AnyFrame;
    type Out = Frame<H265>;

    fn push(&mut self, frame: AnyFrame, out: &mut impl Emit<Frame<H265>>) {
        let Ok(frame) = H264::try_from_any(frame) else {
            return;
        };
        let recoded =
            Frame::<H265>::new(frame.pts, frame.payload).with_flags(frame.flags);
        if let Some(previous) = self.held.replace(recoded) {
            out.emit(previous);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<Frame<H265>>) {
        self.flushed.set(self.flushed.get() + 1);
        if let Some(held) = self.held.take() {
            out.emit(held);
        }
    }
}

#[test]
fn transcoded_tracks_are_announced_again_in_their_new_codec() {
    let flushed = Rc::new(Cell::new(0));
    let factory = {
        let flushed = flushed.clone();
        move |info: &TrackInfo| {
            (info.kind() == Kind::Video).then(|| Recode::new(&flushed))
        }
    };
    let mut chain = transcode::<H265, _, _>(factory);
    let mut out = Vec::new();
    chain.push(
        TrackEvent::Added(h264_track(VIDEO).with_language("eng")),
        &mut out,
    );
    chain.push(TrackEvent::Added(aac_track(AUDIO_1)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_000, &[IDR])), &mut out);
    chain.push(TrackEvent::frame(AUDIO_1, audio(1_000)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_040, &[SLICE])), &mut out);

    let tracks = announced(&out);
    assert_eq!(
        tracks[0],
        TrackInfo::declared::<H265>(VIDEO, Timescale::MPEG).with_language("eng"),
        "the same track, as H.265 not yet configured"
    );
    assert_eq!(tracks[1], aac_track(AUDIO_1), "audio as it was");
    let video: Vec<_> = frames::<H265>(&out, VIDEO).iter().map(|f| f.pts).collect();
    assert_eq!(video, [at(1_000)], "the second picture is still held");
    assert!(frames::<H265>(&out, VIDEO)[0].is_key());
    assert!(frames::<H264>(&out, VIDEO).is_empty(), "no H.264 left");
    assert_eq!(frames::<Aac>(&out, AUDIO_1).len(), 1);

    chain.push(TrackEvent::Removed(VIDEO), &mut out);
    let tail: Vec<_> = out.iter().rev().take(2).collect();
    assert!(
        matches!(tail[0], TrackEvent::Removed(VIDEO))
            && matches!(tail[1], TrackEvent::Frame(VIDEO, frame) if frame.pts() == at(1_040)),
        "the held picture comes out before the track leaves: {tail:?}"
    );
    assert_eq!(flushed.get(), 1);
}

#[test]
fn a_transcoded_track_keeps_its_stage_until_its_codec_changes() {
    let flushed = Rc::new(Cell::new(0));
    let built = Rc::new(Cell::new(0));
    let factory = {
        let (flushed, built) = (flushed.clone(), built.clone());
        move |info: &TrackInfo| {
            info.is::<H264>().then(|| {
                built.set(built.get() + 1);
                Recode::new(&flushed)
            })
        }
    };
    let mut chain = transcode::<H265, _, _>(factory);
    let mut out = Vec::new();
    chain.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_000, &[IDR])), &mut out);

    // A configuration change announces the track again, in the same codec.
    let resized = TrackInfo::new::<H264>(VIDEO, avc(720), Timescale::MPEG);
    chain.push(TrackEvent::Added(resized), &mut out);
    assert_eq!((built.get(), flushed.get()), (1, 0), "the same stage");
    assert_eq!(
        announced(&out).last(),
        Some(&TrackInfo::declared::<H265>(VIDEO, Timescale::MPEG))
    );

    // MPEG-2 video now, which the factory leaves alone.
    let mpeg2 = OpaqueConfig {
        kind: Kind::Video,
        format: OpaqueFormat::Ts {
            stream_type: 0x02,
            descriptors: Bytes::new(),
        },
    };
    let info = TrackInfo::new::<Opaque>(VIDEO, mpeg2, Timescale::MPEG);
    chain.push(TrackEvent::Added(info.clone()), &mut out);
    assert_eq!((built.get(), flushed.get()), (1, 1), "flushed and retired");
    assert_eq!(
        announced(&out).last(),
        Some(&info),
        "passed through as it is"
    );
    assert_eq!(
        frames::<H265>(&out, VIDEO).len(),
        1,
        "the held picture first"
    );
    let frame = Frame::<Opaque>::new(at(2_000), Bytes::from_static(&[0, 0, 1, 0xb3]));
    chain.push(TrackEvent::frame(VIDEO, frame), &mut out);
    assert_eq!(frames::<Opaque>(&out, VIDEO).len(), 1);
    chain.flush(&mut out);
    assert_eq!(flushed.get(), 1, "nothing left to flush");
}

#[test]
fn retained_tracks_are_the_only_ones_left() {
    let mut chain = retain(|info: &TrackInfo| info.is::<H264>());
    let mut out = Vec::new();
    chain.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);
    chain.push(TrackEvent::Added(aac_track(AUDIO_1)), &mut out);
    chain.push(TrackEvent::frame(VIDEO, picture(1_000, &[IDR])), &mut out);
    chain.push(TrackEvent::frame(AUDIO_1, audio(1_000)), &mut out);
    chain.push(TrackEvent::Removed(AUDIO_1), &mut out);
    assert_eq!(announced(&out), [h264_track(VIDEO)]);
    assert_eq!(frames::<H264>(&out, VIDEO).len(), 1);
    assert_eq!(out.len(), 2, "nothing of the audio: {out:?}");

    // The track turns into something the predicate declines: it leaves.
    let mpeg2 = OpaqueConfig {
        kind: Kind::Video,
        format: OpaqueFormat::Ts {
            stream_type: 0x02,
            descriptors: Bytes::new(),
        },
    };
    let info = TrackInfo::new::<Opaque>(VIDEO, mpeg2, Timescale::MPEG);
    chain.push(TrackEvent::Added(info), &mut out);
    assert!(matches!(out.last(), Some(TrackEvent::Removed(VIDEO))));
    let frame = Frame::<Opaque>::new(at(2_000), Bytes::from_static(&[0, 0, 1, 0xb3]));
    chain.push(TrackEvent::frame(VIDEO, frame), &mut out);
    chain.push(TrackEvent::Removed(VIDEO), &mut out);
    assert_eq!(out.len(), 3, "dropped, and removed only once");
}

#[test]
fn late_items_are_dropped_and_a_jump_ahead_anchors_anew() {
    let start = Instant::now();
    let wall = Rc::new(Cell::new(start));
    let clock = {
        let wall = wall.clone();
        move || wall.get()
    };
    let mut chain = drop_late_with(Duration::from_millis(200), clock);
    let mut out = Vec::new();
    let mut push =
        |pts: i64, seen: u64, flags: FrameFlags, out: &mut Vec<Frame<H264>>| {
            wall.set(start + Duration::from_millis(seen));
            chain.push(picture(pts, &[SLICE]).with_flags(flags), out);
        };
    let plain = FrameFlags::NONE;
    push(0, 0, plain, &mut out); // anchors
    push(40, 40, plain, &mut out);
    push(80, 400, plain, &mut out); // 320 ms late
    push(120, 410, plain, &mut out); // 290 ms late
    push(600, 420, plain, &mut out); // 180 ms early: kept, still anchored
    push(1_000, 430, plain, &mut out); // 570 ms early: anchors anew
    push(1_040, 500, plain, &mut out); // 30 ms late, against the new anchor
    push(1_080, 800, plain, &mut out); // 280 ms late
    push(9_000, 810, FrameFlags::DISCONTINUITY, &mut out); // anchors anew
    push(9_040, 850, plain, &mut out);
    let kept: Vec<_> = out.iter().map(|frame| frame.pts).collect();
    assert_eq!(
        kept,
        [
            at(0),
            at(40),
            at(600),
            at(1_000),
            at(1_040),
            at(9_000),
            at(9_040)
        ]
    );
    assert_eq!(chain.dropped(), 3);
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

#[test]
fn an_optional_stage_runs_or_passes_its_inputs_through() {
    /// Doubles each input, and emits a 0 when flushed.
    struct Double;

    impl Stage for Double {
        type In = u32;
        type Out = u32;

        fn push(&mut self, input: u32, out: &mut impl Emit<u32>) {
            out.emit(2 * input);
        }

        fn flush(&mut self, out: &mut impl Emit<u32>) {
            out.emit(0);
        }
    }

    let run = |stage: Option<Double>| {
        let mut chain = stage.then(None::<Double>);
        let mut out = Vec::new();
        for input in [1, 2, 3] {
            chain.push(input, &mut out);
        }
        chain.flush(&mut out);
        out
    };
    assert_eq!(run(Some(Double)), [2, 4, 6, 0], "run, flush included");
    assert_eq!(run(None), [1, 2, 3], "left out");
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
