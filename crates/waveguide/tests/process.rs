//! Processing between hubs: a stage over a broadcast of one hub, published
//! as a broadcast of another.

mod common;

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use common::{clip, demux, tracks, until};
use lumen::frame::FrameFlags;
use lumen::stage::{Emit, Stage};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackId};
use radiant::{Hub, HubConfig, Interleave, Lag};
use waveguide::{RunError, Shutdown, Supervisor};

/// A hub whose rebase only shifts, as processed broadcasts want.
fn shifted() -> Hub {
    Hub::with_timeline(HubConfig::default(), || {
        Rebase::new(RebaseConfig {
            max_step: Duration::from_secs(86_400),
            ..RebaseConfig::default()
        })
    })
}

/// Passes events through, holding each frame back until the next event or
/// the flush, as a decoder holds pictures, and counts the frames.
struct Hold {
    frames: Arc<AtomicUsize>,
    held: Option<TrackEvent>,
}

impl Hold {
    fn new(frames: &Arc<AtomicUsize>) -> Self {
        Self {
            frames: frames.clone(),
            held: None,
        }
    }
}

impl Stage for Hold {
    type In = TrackEvent;
    type Out = TrackEvent;

    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<TrackEvent>) {
        if let Some(held) = self.held.take() {
            out.emit(held);
        }
        if matches!(event, TrackEvent::Frame(..)) {
            self.frames.fetch_add(1, Ordering::SeqCst);
            self.held = Some(event);
        } else {
            out.emit(event);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<TrackEvent>) {
        if let Some(held) = self.held.take() {
            out.emit(held);
        }
    }
}

/// What a spawned run returned, within five seconds.
async fn finish(
    running: tokio::task::JoinHandle<Result<(), RunError>>,
) -> Result<(), RunError> {
    tokio::time::timeout(Duration::from_secs(5), running)
        .await
        .expect("the runtime to stop")
        .expect("the runtime not to panic")
}

/// Everything a reader gets until its broadcast ends, within five seconds.
async fn collect(mut events: Interleave) -> Vec<TrackEvent> {
    let mut all = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(event) = events.next().await {
            all.push(event);
        }
    })
    .await
    .expect("the broadcast to end");
    all
}

/// Each track's frames, as presentation times from the track's first, and
/// flags.
fn timelines(events: &[TrackEvent]) -> BTreeMap<TrackId, Vec<(i64, FrameFlags)>> {
    let mut tracks: BTreeMap<TrackId, Vec<(i64, FrameFlags)>> = BTreeMap::new();
    let mut firsts = BTreeMap::new();
    for event in events {
        if let TrackEvent::Frame(id, frame) = event {
            let pts = frame.pts().ticks();
            let first = *firsts.entry(*id).or_insert(pts);
            tracks
                .entry(*id)
                .or_default()
                .push((pts - first, frame.flags()));
        }
    }
    tracks
}

fn frames(events: &[TrackEvent]) -> usize {
    events
        .iter()
        .filter(|event| matches!(event, TrackEvent::Frame(..)))
        .count()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_lossless_process_takes_every_frame_and_ends_with_its_source() {
    let (source, target) = (Hub::new(HubConfig::default()), shifted());
    let counted = Arc::new(AtomicUsize::new(0));
    let mut runtime = Supervisor::new(Shutdown::new());
    let stage = counted.clone();
    runtime.process(
        (&source, "cam"),
        (&target, "cam"),
        Lag::Lossless,
        move || {
            // Slow, as loading models is: the source runs ahead meanwhile.
            std::thread::sleep(Duration::from_millis(200));
            Ok::<_, Infallible>(Hold::new(&stage))
        },
    );
    let original = source
        .subscribe("cam")
        .expect("open")
        .interleave(Lag::Lossless);
    let processed = target
        .subscribe("cam")
        .expect("open")
        .interleave(Lag::Lossless);
    let running = tokio::spawn(runtime.run());

    // The whole clip at once, a frame of it marked as a discontinuity, and
    // the source ends.
    let mut events = demux(clip());
    let sent = frames(&events);
    let marked = events
        .iter_mut()
        .filter_map(|event| match event {
            TrackEvent::Frame(_, frame) => Some(frame),
            _ => None,
        })
        .nth(40)
        .expect("a 41st frame");
    *marked.flags_mut() |= FrameFlags::DISCONTINUITY;
    let mut publisher = source.publish("cam").expect("publish");
    for event in events {
        publisher.emit(event);
    }
    drop(publisher);

    let (original, processed) = (collect(original).await, collect(processed).await);
    finish(running)
        .await
        .expect("a clean end, with no shutdown");
    assert_eq!(frames(&original), sent, "the clip, whole");
    assert_eq!(frames(&processed), sent, "every frame");
    assert_eq!(counted.load(Ordering::SeqCst), frames(&original));

    let (original, processed) = (timelines(&original), timelines(&processed));
    let discontinuous = |tracks: &BTreeMap<TrackId, Vec<(i64, FrameFlags)>>| {
        tracks
            .values()
            .flatten()
            .filter(|(_, flags)| flags.contains(FrameFlags::DISCONTINUITY))
            .count()
    };
    assert_eq!(discontinuous(&original), 1, "the source keeps its mark");
    assert_eq!(
        discontinuous(&processed),
        0,
        "the processed broadcast drops it"
    );
    for (id, original) in &original {
        let times = |track: &[(i64, FrameFlags)]| {
            track.iter().map(|(t, _)| *t).collect::<Vec<_>>()
        };
        assert_eq!(
            times(&processed[id]),
            times(original),
            "track {id}: the same timeline, shifted"
        );
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn a_live_process_follows_its_source_into_its_next_broadcast() {
    let (source, target) = (Hub::new(HubConfig::default()), shifted());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let counted = Arc::new(AtomicUsize::new(0));
    let stage = counted.clone();
    runtime.process((&source, "cam"), (&target, "cam"), Lag::Live, move || {
        Ok::<_, Infallible>(Hold::new(&stage))
    });
    let running = tokio::spawn(runtime.run());
    let events: Vec<TrackEvent> = demux(clip()).into_iter().take(60).collect();

    for session in 0..2 {
        let processed = target
            .subscribe("cam")
            .expect("open")
            .interleave(Lag::Lossless);
        let mut publisher = source.publish("cam").expect("publish");
        for event in events.iter().cloned() {
            publisher.emit(event);
        }
        until("the processed broadcast", || tracks(&target, "cam") > 0).await;
        drop(publisher);
        let processed = collect(processed).await;
        assert!(
            frames(&processed) > 0,
            "session {session} came through: {processed:?}"
        );
    }

    shutdown.trigger();
    finish(running).await.expect("a clean shutdown");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_process_flushes_its_stage_on_shutdown() {
    let (source, target) = (Hub::new(HubConfig::default()), shifted());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let counted = Arc::new(AtomicUsize::new(0));
    let stage = counted.clone();
    runtime.process(
        (&source, "cam"),
        (&target, "cam"),
        Lag::Sequential,
        move || Ok::<_, Infallible>(Hold::new(&stage)),
    );
    let processed = target
        .subscribe("cam")
        .expect("open")
        .interleave(Lag::Lossless);
    let running = tokio::spawn(runtime.run());

    // The tracks go first, and the frames once the process has passed them
    // on: it has opened its readers by then, so they read from the first
    // frame rather than join at the newest group. Sequential readers then
    // take every frame, however far ahead the source runs.
    let mut publisher = source.publish("cam").expect("publish");
    let events = demux(clip());
    let announced = events
        .iter()
        .take_while(|event| matches!(event, TrackEvent::Added(_)))
        .count();
    assert!(announced >= 2, "the clip's tables come first");
    for event in &events[..announced] {
        publisher.emit(event.clone());
    }
    until("the process to announce the tracks", || {
        tracks(&target, "cam") == announced
    })
    .await;
    for event in events.into_iter().skip(announced) {
        publisher.emit(event);
    }
    // The source stays up, so the interleave holds back the tail of each
    // track that runs past the others; the stage has seen the rest, and
    // holds one.
    until("the stage to see frames", || {
        counted.load(Ordering::SeqCst) > 20
    })
    .await;
    shutdown.trigger();
    let processed = collect(processed).await;
    finish(running).await.expect("a clean shutdown");
    drop(publisher);
    assert_eq!(
        frames(&processed),
        counted.load(Ordering::SeqCst),
        "everything the stage saw, the frame it held included"
    );
}
