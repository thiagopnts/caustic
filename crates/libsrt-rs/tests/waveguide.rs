//! Native SRT through the waveguide runtime over loopback: a caller
//! publishes the clip into a hub through the listener, a pull input dials a
//! remote listener for it, a server hands it to a caller that asks, and a
//! push sends it to a remote listener.

#![cfg(feature = "waveguide")]

use std::time::Duration;

use bdtss::framing::{TsDemux, TsMux};
use bytes::Bytes;
use libsrt_rs::config::TransType;
use libsrt_rs::waveguide::{SrtCaller, SrtListener};
use libsrt_rs::{Config, Listener, default_config, dial};
use lumen::codec::{Aac, Codec, H264};
use lumen::stage::Stage;
use lumen::track::{TrackEvent, TrackId};
use radiant::{Hub, HubConfig, Lag, Publisher, TrackReader};
use tokio::net::UdpSocket;
use waveguide::{Backoff, Shutdown, Supervisor, route};

const VIDEO: TrackId = TrackId(256);
const AUDIO: TrackId = TrackId(257);
/// The clip's SDT, PAT, and PMT.
const TABLES: usize = 3 * 188;

fn clip() -> Bytes {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
    Bytes::from(std::fs::read(path).expect("read the clip"))
}

/// File mode: no delivery delay, and closing delivers what was sent.
fn config() -> Config {
    let mut config = default_config();
    config.trans_type = TransType::File;
    config
}

fn chain(publisher: &Publisher) -> TsDemux {
    TsDemux::new().continuing(publisher.tracks())
}

async fn until(what: &str, condition: impl Fn() -> bool) {
    for _ in 0..1_000 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("timed out waiting for {what}");
}

fn listed(hub: &Hub, name: &str) -> usize {
    hub.get(name)
        .map_or(0, |broadcast| broadcast.catalog().borrow().tracks.len())
}

async fn count<C: Codec>(reader: &mut TrackReader<C>) -> usize {
    let mut frames = 0;
    let all = async {
        while reader.next().await.is_some() {
            frames += 1;
        }
    };
    tokio::time::timeout(Duration::from_secs(10), all)
        .await
        .expect("the track to end");
    frames
}

/// Video and audio readers of `name`, from its first frames.
fn readers(hub: &Hub, name: &str) -> (TrackReader<H264>, TrackReader<Aac>) {
    let broadcast = hub.get(name).expect("live");
    (
        broadcast.track(VIDEO, Lag::Sequential).unwrap(),
        broadcast.track(AUDIO, Lag::Sequential).unwrap(),
    )
}

#[tokio::test(flavor = "multi_thread")]
async fn callers_publish_through_the_listener() {
    let socket = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let address = socket.local_addr().unwrap();
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let listener = SrtListener::from_std(socket, config());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let running = tokio::spawn(runtime.run());

    let mut caller_config = config();
    caller_config.stream_id = "#!::r=live/cam1,m=publish".into();
    let local = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = dial(local, address, &caller_config).await.unwrap();
    let clip = clip();
    caller.write(&clip[..TABLES]).await.unwrap();
    until("the clip's tracks", || listed(&hub, "live/cam1") == 3).await;
    let (mut video, mut audio) = readers(&hub, "live/cam1");
    for chunk in clip[TABLES..].chunks(1316) {
        caller.write(chunk).await.unwrap();
    }
    // Closing ends the session, and the broadcast with it.
    caller.close().await;
    assert_eq!(count(&mut video).await, 16);
    assert_eq!(count(&mut audio).await, 25);

    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn pulls_dial_a_remote_listener() {
    let mut remote =
        Listener::bind(UdpSocket::bind("127.0.0.1:0").await.unwrap(), config()).unwrap();
    let address = remote.local_addr();
    let (go, ready) = tokio::sync::oneshot::channel::<()>();
    let server = tokio::spawn(async move {
        let conn = remote.accept().await.expect("the pull's call");
        let clip = clip();
        conn.write(&clip[..TABLES]).await.unwrap();
        ready.await.unwrap();
        for chunk in clip[TABLES..].chunks(1316) {
            conn.write(chunk).await.unwrap();
        }
        conn.close().await;
    });

    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let mut caller_config = config();
    caller_config.stream_id = "#!::r=live/cam1,m=request".into();
    let backoff = Backoff {
        initial: Duration::from_millis(10),
        max: Duration::from_millis(50),
    };
    runtime.pull(
        "pull/cam1",
        SrtCaller::new(address, caller_config),
        backoff,
        chain,
        &hub,
    );
    let running = tokio::spawn(runtime.run());

    until("the pulled tracks", || listed(&hub, "pull/cam1") == 3).await;
    let (mut video, mut audio) = readers(&hub, "pull/cam1");
    go.send(()).unwrap();
    assert_eq!(count(&mut video).await, 16);
    assert_eq!(count(&mut audio).await, 25);
    server.await.unwrap();

    // The remote is gone; the pull keeps dialing until shutdown.
    shutdown.trigger();
    running.await.unwrap().unwrap();
}

/// The frames of each track a transport stream demuxes to: video, then
/// audio.
fn demuxed(ts: &[u8]) -> (usize, usize) {
    let mut demux = TsDemux::new();
    let mut events = Vec::new();
    demux.push(Bytes::copy_from_slice(ts), &mut events);
    demux.flush(&mut events);
    let count = |track| {
        events
            .iter()
            .filter(|event| matches!(event, TrackEvent::Frame(id, _) if *id == track))
            .count()
    };
    (count(VIDEO), count(AUDIO))
}

/// Reads a connection until its peer closes it. File mode reads a byte
/// stream, so only the whole is made of whole packets.
async fn receive(conn: libsrt_rs::Conn) -> Vec<u8> {
    let mut received = Vec::new();
    while let Some(message) = conn.read().await {
        received.extend_from_slice(&message);
    }
    assert_eq!(received.len() % 188, 0, "whole packets");
    received
}

/// Publishes the clip's tables as `live/cam1` through the listener at
/// `address`, and waits for its broadcast.
async fn publish_tables(address: std::net::SocketAddr, hub: &Hub) -> libsrt_rs::Conn {
    let mut config = config();
    config.stream_id = "#!::r=live/cam1,m=publish".into();
    let local = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = dial(local, address, &config).await.unwrap();
    caller.write(&clip()[..TABLES]).await.unwrap();
    until("the clip's tracks", || listed(hub, "live/cam1") == 3).await;
    caller
}

#[tokio::test(flavor = "multi_thread")]
async fn listeners_serve_broadcasts_to_callers() {
    let ingest = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let serve = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let (ingest_address, serve_address) =
        (ingest.local_addr().unwrap(), serve.local_addr().unwrap());
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    let listener = SrtListener::from_std(ingest, config());
    runtime.ingest(listener, route::stream_id("live/"), chain, &hub);
    let server = SrtListener::from_std(serve, config());
    runtime.serve(server, route::stream_id("live/"), TsMux::new, &hub);
    let running = tokio::spawn(runtime.run());

    let publisher = publish_tables(ingest_address, &hub).await;
    let mut request = config();
    request.stream_id = "#!::r=live/cam1,m=request".into();
    let local = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let viewer = dial(local, serve_address, &request).await.unwrap();
    let received = tokio::spawn(receive(viewer));
    // The viewer receives the broadcast from its newest groups: the clip's
    // one GOP whole, and audio from the group it joined.
    tokio::time::sleep(Duration::from_millis(100)).await;
    for chunk in clip()[TABLES..].chunks(1316) {
        publisher.write(chunk).await.unwrap();
    }
    // The broadcast ends with its publisher, and so does the viewer's
    // session.
    publisher.close().await;
    let received = tokio::time::timeout(Duration::from_secs(10), received)
        .await
        .expect("the server to close the viewer")
        .unwrap();
    let (video, audio) = demuxed(&received);
    assert_eq!(video, 16);
    assert!(audio > 0);

    shutdown.trigger();
    running.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn pushes_reach_a_remote_listener() {
    let mut remote =
        Listener::bind(UdpSocket::bind("127.0.0.1:0").await.unwrap(), config()).unwrap();
    let remote_address = remote.local_addr();
    let ingest = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
    let ingest_address = ingest.local_addr().unwrap();
    let hub = Hub::new(HubConfig::default());
    let shutdown = Shutdown::new();
    let mut runtime = Supervisor::new(shutdown.clone());
    runtime.ingest(
        SrtListener::from_std(ingest, config()),
        route::stream_id("live/"),
        chain,
        &hub,
    );
    let mut push = config();
    push.stream_id = "#!::r=cam1,m=publish".into();
    let backoff = Backoff {
        initial: Duration::from_millis(10),
        max: Duration::from_millis(50),
    };
    runtime.push(
        "live/cam1",
        SrtCaller::new(remote_address, push),
        backoff,
        TsMux::new,
        &hub,
    );
    let running = tokio::spawn(runtime.run());

    let publisher = publish_tables(ingest_address, &hub).await;
    let pushed = remote.accept().await.expect("the push's call");
    assert_eq!(pushed.stream_id(), "#!::r=cam1,m=publish");
    let received = tokio::spawn(receive(pushed));
    tokio::time::sleep(Duration::from_millis(100)).await;
    for chunk in clip()[TABLES..].chunks(1316) {
        publisher.write(chunk).await.unwrap();
    }
    publisher.close().await;
    let received = tokio::time::timeout(Duration::from_secs(10), received)
        .await
        .expect("the push to end with its broadcast")
        .unwrap();
    let (video, audio) = demuxed(&received);
    assert_eq!(video, 16);
    assert!(audio > 0);

    shutdown.trigger();
    running.await.unwrap().unwrap();
}
