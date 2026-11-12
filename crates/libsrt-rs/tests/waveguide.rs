//! Native SRT through the waveguide runtime over loopback: a caller
//! publishes the clip into a hub through the listener, and a pull input
//! dials a remote listener for it.

#![cfg(feature = "waveguide")]

use std::time::Duration;

use bdtss::framing::TsDemux;
use bytes::Bytes;
use libsrt_rs::config::TransType;
use libsrt_rs::waveguide::{SrtCaller, SrtListener};
use libsrt_rs::{Config, Listener, default_config, dial};
use lumen::codec::{Aac, Codec, H264};
use lumen::track::TrackId;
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
