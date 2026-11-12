//! The runtime end to end, with fake transports: routed sessions that
//! publish the clip, refusals, a reconnect that keeps readers connected,
//! pulls that dial again, failures, panics, and shutdown.

mod common;

use std::io;
use std::sync::atomic::Ordering;
use std::time::Duration;

use bdtss::framing::TsDemux;
use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, H264};
use lumen::frame::FrameFlags;
use lumen::stage::{Emit, Inline, Stage};
use lumen::track::{TrackEvent, TrackId};
use radiant::{
    Disconnect, End, Hub, HubConfig, HubEvent, HubEvents, Lag, Publish, Publisher,
    TrackReader,
};
use waveguide::{Backoff, FileInput, RunError, Shutdown, Supervisor, route};

const VIDEO: TrackId = TrackId(256);
const AUDIO: TrackId = TrackId(257);

fn hub(publish: Publish, disconnect: Disconnect) -> Hub {
    Hub::new(HubConfig {
        publish,
        disconnect,
        ..HubConfig::default()
    })
}

/// Opens a session for `stream_id`, sends the clip's tables, and waits for
/// its broadcast to list their tracks.
async fn publish_tables(
    callers: &Callers<Feed>,
    hub: &Hub,
    stream_id: &str,
    name: &str,
) -> Sender {
    let session = callers.call(stream_id);
    session.send(clip().slice(..TABLES));
    until("the clip's tracks", || tracks(hub, name) == 3).await;
    session
}

fn readers(hub: &Hub, name: &str) -> (TrackReader<H264>, TrackReader<Aac>) {
    let broadcast = hub.get(name).expect("live");
    (
        broadcast.track(VIDEO, Lag::Sequential).unwrap(),
        broadcast.track(AUDIO, Lag::Sequential).unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn routed_sessions_publish_their_broadcasts() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let session = publish_tables(&callers, &hub, "cam1", "live/cam1").await;
    let (mut video, mut audio) = readers(&hub, "live/cam1");
    session.send_all(clip().slice(TABLES..));
    // The session ends, and under Disconnect::End so does its broadcast.
    drop(session);

    let video_frames = drain(&mut video).await;
    assert_eq!(video_frames.len(), 16);
    assert_eq!(video_frames[0].0, 90_000, "the timeline starts at 1 s");
    assert!(video_frames.windows(2).all(|pair| pair[0].0 < pair[1].0));
    assert_eq!(video.end(), Some(End::Closed));
    assert_eq!(drain(&mut audio).await.len(), 25);
    until("the broadcast to end", || hub.get("live/cam1").is_none()).await;

    shutdown.trigger();
    finish(running).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn refused_sessions_are_closed() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let anonymous = callers.call("");
    until("the unrouted session to close", || anonymous.is_closed()).await;

    let first = publish_tables(&callers, &hub, "cam1", "live/cam1").await;
    let second = callers.call("/live/cam1");
    until("the second publisher to be refused", || second.is_closed()).await;
    assert!(!first.is_closed(), "the first publisher stays");

    shutdown.trigger();
    finish(running).await.unwrap();
    assert!(first.is_closed(), "shutdown closes the sessions");
}

#[tokio::test(flavor = "multi_thread")]
async fn a_reconnecting_publisher_takes_its_broadcast_back() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let first = publish_tables(&callers, &hub, "cam1", "live/cam1").await;
    let (mut video, _) = readers(&hub, "live/cam1");
    first.send_all(clip().slice(TABLES..));
    // A live session holds its last frames until more arrive, or it ends.
    drop(first);
    let before = ready(&mut video, 16).await;

    // The encoder reconnects and sends the clip again: its clock restarts.
    let second = callers.call("cam1");
    second.send_all(clip());
    drop(second);
    let after = ready(&mut video, 16).await;
    let frames = [before, after].concat();
    assert_eq!(frames.len(), 32, "the reader never ended");
    assert!(
        frames.windows(2).all(|pair| pair[0].0 < pair[1].0),
        "the timeline goes on: {frames:?}"
    );
    let flagged: Vec<usize> = frames
        .iter()
        .enumerate()
        .filter(|(_, (_, flags))| flags.contains(FrameFlags::DISCONTINUITY))
        .map(|(n, _)| n)
        .collect();
    assert_eq!(flagged, [16], "the first frame after the reconnect");

    shutdown.trigger();
    finish(running).await.unwrap();
    assert!(
        hub.get("live/cam1").is_none(),
        "shutdown ends kept broadcasts"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn pulls_dial_again_after_failures_and_sessions() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let shutdown = Shutdown::new();
    let (dials, queue, dialer) = dialer(2);
    let backoff = Backoff {
        initial: Duration::from_millis(1),
        max: Duration::from_millis(4),
    };
    let mut events = hub.watch();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.pull("pull/cam2", dialer, backoff, chain, &hub);
    let running = tokio::spawn(runtime.run());

    let mut seen = Vec::new();
    for _ in 0..2 {
        let (sender, input) = feed();
        queue.send(input).unwrap();
        sender.send(clip().slice(..TABLES));
        until("the pulled tracks", || tracks(&hub, "pull/cam2") == 3).await;
        seen.push(event(&mut events).await);
        drop(sender); // the remote ends the session
        until("the session's broadcast to end", || {
            hub.get("pull/cam2").is_none()
        })
        .await;
        seen.push(event(&mut events).await);
    }
    assert_eq!(
        seen,
        ["+pull/cam2", "-pull/cam2", "+pull/cam2", "-pull/cam2"]
    );
    // Two failures, two sessions, and the dial that waits for a third.
    until("the next dial", || dials.load(Ordering::SeqCst) == 5).await;

    shutdown.trigger();
    finish(running).await.unwrap();
}

/// The next change to a hub, as `+name` or `-name`.
async fn event(events: &mut HubEvents) -> String {
    match tokio::time::timeout(Duration::from_secs(5), events.next()).await {
        Ok(Some(HubEvent::Started { name, .. })) => format!("+{name}"),
        Ok(Some(HubEvent::Ended(name))) => format!("-{name}"),
        other => panic!("expected a hub event, got {other:?}"),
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

#[tokio::test(flavor = "multi_thread")]
async fn a_missing_file_fails_the_runtime() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    runtime.read(
        "files/missing",
        FileInput::new("/nonexistent/clip.ts"),
        chain,
        &hub,
    );
    let error = runtime.run().await.unwrap_err();
    assert!(
        matches!(error, RunError::Input { ref input, .. } if input == "read files/missing")
    );
    assert!(shutdown.is_triggered(), "and the other inputs with it");
    drop(callers);
}

#[tokio::test(flavor = "multi_thread")]
async fn a_failing_listener_stops_the_runtime() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let session = publish_tables(&callers, &hub, "cam1", "live/cam1").await;
    callers.fail(io::Error::new(
        io::ErrorKind::ConnectionAborted,
        "socket closed",
    ));
    let error = finish(running).await.unwrap_err();
    assert!(matches!(error, RunError::Input { .. }), "{error}");
    assert!(session.is_closed());
    assert!(hub.names().is_empty(), "its broadcasts end too");
}

/// A chain that panics for broadcast `live/bad`.
struct Fragile {
    demux: TsDemux,
    explode: bool,
}

impl Stage for Fragile {
    type In = Bytes;
    type Out = TrackEvent;

    fn push(&mut self, chunk: Bytes, out: &mut impl Emit<TrackEvent>) {
        assert!(!self.explode, "a chain bug");
        self.demux.push(chunk, out);
    }

    fn flush(&mut self, out: &mut impl Emit<TrackEvent>) {
        self.demux.flush(out);
    }
}

impl Inline for Fragile {}

#[tokio::test(flavor = "multi_thread")]
async fn a_panicking_session_ends_only_itself() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    let fragile = |publisher: &Publisher| Fragile {
        demux: chain(publisher),
        explode: publisher.name() == "live/bad",
    };
    runtime.ingest(listener, route::stream_id("live/"), fragile, &hub);
    let running = tokio::spawn(runtime.run());

    let bad = callers.call("bad");
    bad.send(clip().slice(..TABLES));
    // The panic unwinds the session, whose publisher leaves the broadcast
    // waiting, as a disconnect does.
    until("the panicking session to be gone", || {
        hub.get("live/bad")
            .is_some_and(|broadcast| broadcast.catalog().borrow().tracks.is_empty())
    })
    .await;
    let good = publish_tables(&callers, &hub, "good", "live/good").await;
    assert!(!good.is_closed(), "the listener goes on");

    shutdown.trigger();
    finish(running).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn shutdown_closes_sessions_and_ends_broadcasts() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let shutdown = Shutdown::new();
    let (callers, listener) = listener();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let session = publish_tables(&callers, &hub, "cam1", "live/cam1").await;
    let (mut video, _) = readers(&hub, "live/cam1");
    shutdown.trigger();
    finish(running).await.unwrap();
    assert!(session.is_closed());
    assert!(drain(&mut video).await.is_empty());
    assert_eq!(video.end(), Some(End::Closed));
    assert!(hub.publish("live/cam1").is_err(), "the hub is closed");
}
