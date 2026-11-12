//! The runtime's outputs, with fake transports and real files: a file job
//! that copies its broadcast frame for frame, failures, servers that route
//! subscribers to live broadcasts, pushes that dial again, and shutdown.

mod common;

use std::time::Duration;

use bdtss::framing::TsMux;
use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, Codec, H264, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::track::{TrackEvent, TrackId};
use radiant::{Config, Disconnect, Hub, HubConfig, Publish};
use waveguide::{Backoff, FileInput, FileOutput, RunError, Shutdown, Supervisor, route};

const VIDEO: TrackId = TrackId(256);
const AUDIO: TrackId = TrackId(257);
const CUES: TrackId = TrackId(500);

fn frames<C: Codec>(events: &[TrackEvent], track: TrackId) -> Vec<Frame<C>> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(id, frame) if *id == track => {
                C::try_from_any(frame.clone()).ok()
            }
            _ => None,
        })
        .collect()
}

fn codecs(events: &[TrackEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => {
                Some(format!("+{} {}", info.id, info.params.name()))
            }
            _ => None,
        })
        .collect()
}

/// A file in the target's scratch space, removed if it is there.
fn scratch(name: &str) -> std::path::PathBuf {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("waveguide");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join(name);
    let _ = std::fs::remove_file(&path);
    path
}

fn clip_path() -> &'static str {
    concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts")
}

/// What a run returned, within ten seconds.
async fn finish(
    running: tokio::task::JoinHandle<Result<(), RunError>>,
) -> Result<(), RunError> {
    tokio::time::timeout(Duration::from_secs(10), running)
        .await
        .expect("the runtime to stop")
        .expect("the runtime not to panic")
}

/// Checks that `copy` has `source`'s frames, timed on one shifted
/// timeline.
fn same_frames(source: &[TrackEvent], copy: &[TrackEvent]) {
    let video = (frames::<H264>(source, VIDEO), frames::<H264>(copy, VIDEO));
    let audio = (frames::<Aac>(source, AUDIO), frames::<Aac>(copy, AUDIO));
    assert_eq!((video.1.len(), audio.1.len()), (16, 25));
    let shift = video.1[0].dts().since(video.0[0].dts());
    for (want, got) in video.0.iter().zip(&video.1) {
        assert_eq!(got.dts().since(want.dts()), shift);
        assert_eq!(got.pts.since(want.pts), shift);
        assert_eq!(got.flags, want.flags);
        assert_eq!(got.payload.units(), want.payload.units());
    }
    for (want, got) in audio.0.iter().zip(&audio.1) {
        assert_eq!(got.pts.since(want.pts), shift, "one timeline");
        assert_eq!(got.payload, want.payload);
    }
    let cues = (frames::<Scte35>(source, CUES), frames::<Scte35>(copy, CUES));
    assert_eq!(cues.1.len(), 1);
    assert_eq!(cues.1[0].payload, cues.0[0].payload);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_file_job_copies_its_broadcast_frame_for_frame() {
    // A retention far smaller than the clip: only the back-pressure on the
    // input keeps the copy whole.
    let hub = Hub::new(HubConfig {
        broadcast: Config {
            retain_groups: 1,
            sync_group_frames: 1,
            max_group_frames: 2,
        },
        ..HubConfig::default()
    });
    let path = scratch("copy.ts");
    let mut runtime = Supervisor::new(Shutdown::new());
    runtime.read("job", FileInput::new(clip_path()), chain, &hub);
    runtime.write("job", FileOutput::create(&path), TsMux::new, &hub);
    tokio::time::timeout(Duration::from_secs(10), runtime.run())
        .await
        .expect("the job to finish")
        .unwrap();

    let copy = demux(Bytes::from(std::fs::read(&path).unwrap()));
    assert_eq!(codecs(&copy), ["+256 H264", "+257 Aac", "+500 Scte35"]);
    same_frames(&demux(clip()), &copy);
    assert_eq!(
        frames::<H264>(&copy, VIDEO)[0].dts().ticks(),
        90_000,
        "the timeline starts at 1 s"
    );
    assert!(
        hub.get("job").is_none(),
        "the broadcast ended with its input"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn an_output_that_fails_stops_the_runtime() {
    let hub = Hub::new(HubConfig::default());
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(Shutdown::new());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    runtime.write(
        "live/cam1",
        FileOutput::create("/nonexistent/dir/cam1.ts"),
        TsMux::new,
        &hub,
    );
    let running = tokio::spawn(runtime.run());
    let session = callers.call("cam1");
    session.send_all(clip());
    let error = finish(running).await.unwrap_err();
    assert!(
        matches!(error, RunError::Output { ref output, .. } if output == "write live/cam1"),
        "{error}"
    );
    assert!(session.is_closed(), "the inputs stop with it");
}

#[tokio::test(flavor = "multi_thread")]
async fn servers_route_subscribers_to_live_broadcasts() {
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let (subscribers, server) = server();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    runtime.serve(server, route::stream_id("live/"), TsMux::new, &hub);
    let running = tokio::spawn(runtime.run());

    let early = subscribers.subscribe("cam1");
    until("a subscriber to nothing to be closed", || early.is_closed()).await;

    let publisher = callers.call("cam1");
    publisher.send(clip().slice(..TABLES));
    until("the broadcast", || tracks(&hub, "live/cam1") == 3).await;
    let viewer = subscribers.subscribe("/live/cam1");
    for _ in 0..1_000 {
        publisher.send_all(clip().slice(TABLES..));
        if viewer.len() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    // The broadcast ends with its publisher, and so does the session.
    drop(publisher);
    until("the viewer's session to end", || viewer.is_closed()).await;

    let events = demux(viewer.bytes());
    assert_eq!(codecs(&events), ["+256 H264", "+257 Aac", "+500 Scte35"]);
    let video = frames::<H264>(&events, VIDEO);
    assert!(
        video[0].flags.contains(FrameFlags::KEY),
        "it joins at a keyframe"
    );
    assert!(video.windows(2).all(|pair| pair[0].dts() < pair[1].dts()));
    assert!(!frames::<Aac>(&events, AUDIO).is_empty());

    shutdown.trigger();
    finish(running).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn pushes_dial_when_their_broadcast_is_live_and_again_after_failures() {
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let (dials, queue, pusher) = pusher(1);
    let backoff = Backoff {
        initial: Duration::from_millis(1),
        max: Duration::from_millis(4),
    };
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    runtime.push("live/cam1", pusher, backoff, TsMux::new, &hub);
    let running = tokio::spawn(runtime.run());

    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        dials.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "nothing to push"
    );

    // The first dial is refused, the second session fails at its first
    // write, and the third gets the stream.
    let (failed, failing) = sink(Some(0));
    let (pushed, good) = sink(None);
    queue.send(failing).unwrap();
    queue.send(good).unwrap();
    let publisher = callers.call("cam1");
    publisher.send(clip().slice(..TABLES));
    until("the broadcast", || tracks(&hub, "live/cam1") == 3).await;
    for _ in 0..1_000 {
        publisher.send_all(clip().slice(TABLES..));
        if pushed.len() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(failed.is_closed() && failed.len() == 0);
    drop(publisher);
    until("the pushed session to end with its broadcast", || {
        pushed.is_closed()
    })
    .await;
    let events = demux(pushed.bytes());
    assert_eq!(codecs(&events), ["+256 H264", "+257 Aac", "+500 Scte35"]);
    assert!(!frames::<H264>(&events, VIDEO).is_empty());

    // The broadcast starts again, and the push dials again.
    let (again, session) = sink(None);
    queue.send(session).unwrap();
    let publisher = callers.call("cam1");
    for _ in 0..1_000 {
        publisher.send_all(clip());
        if again.len() > 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert!(again.len() > 0);
    assert_eq!(dials.load(std::sync::atomic::Ordering::SeqCst), 4);

    shutdown.trigger();
    finish(running).await.unwrap();
    assert!(
        again.is_closed(),
        "shutdown ends the push with its broadcast"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_lets_files_finish_what_their_broadcasts_hold() {
    // A kept broadcast never ends by itself: the file is written whole on
    // shutdown.
    let hub = Hub::new(HubConfig {
        publish: Publish::Reject,
        disconnect: Disconnect::Keep,
        broadcast: Config {
            retain_groups: 1,
            sync_group_frames: 1,
            max_group_frames: 2,
        },
    });
    let path = scratch("recording.ts");
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    runtime.write("live/cam1", FileOutput::create(&path), TsMux::new, &hub);
    let running = tokio::spawn(runtime.run());

    let session = callers.call("cam1");
    session.send_all(clip());
    let ended = session.end();
    until("the session to end", || ended.is_closed()).await;
    assert!(hub.get("live/cam1").is_some(), "kept");
    shutdown.trigger();
    finish(running).await.unwrap();

    let copy = demux(Bytes::from(std::fs::read(&path).unwrap()));
    same_frames(&demux(clip()), &copy);
}
