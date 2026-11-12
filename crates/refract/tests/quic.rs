//! Broadcasts over QUIC on the loopback, between waveguide runtimes: a MoQ
//! server with a certificate of its own serves one hub, and a client that
//! pins the certificate's fingerprint pulls into another. The clip goes in
//! at a live source's pace, on the real clock.

#![cfg(feature = "waveguide")]

mod common;

use std::time::Duration;

use common::*;
use lumen::codec::{Aac, H264, Scte35};
use lumen::track::TrackEvent;
use radiant::{Hub, HubConfig, Lag};
use refract::moq_tokio;
use waveguide::{RunError, Shutdown, Supervisor};

/// What a spawned run returned, within five seconds.
async fn finish(
    running: tokio::task::JoinHandle<Result<(), RunError>>,
) -> Result<(), RunError> {
    tokio::time::timeout(Duration::from_secs(5), running)
        .await
        .expect("the runtime to stop")
        .expect("the runtime not to panic")
}

/// A server on the loopback with a certificate of its own, a client that
/// pins its fingerprint, and the URL that reaches the server.
fn loopback() -> (moq_tokio::Server, moq_tokio::Client, url::Url) {
    let mut listen = moq_tokio::listen::Config::default();
    listen.bind = Some("127.0.0.1:0".parse().unwrap());
    listen.tls.generate = vec!["localhost".into()];
    let server = listen.init(Default::default()).unwrap();
    let port = server.local_addr().unwrap().port();
    let mut connect = moq_tokio::connect::Config::default();
    connect.tls.fingerprint = server.certificates().fingerprints();
    let client = connect.init(Default::default()).unwrap();
    let url = format!("moqt://127.0.0.1:{port}").parse().unwrap();
    (server, client, url)
}

/// Asserts that `copy` is the clip: its tracks, frames, and decode times.
fn same_clip(copy: &[TrackEvent]) {
    let source = demux(clip());
    assert_eq!(
        added(copy),
        ["+256 H264 -", "+257 Aac eng", "+500 Scte35 -"]
    );
    let (want, got) = (frames::<H264>(&source, VIDEO), frames::<H264>(copy, VIDEO));
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(got.payload.units(), want.payload.units());
        // Each decodes as far ahead of its presentation as it did at the
        // encoder.
        assert_eq!(delta(got.pts, got.dts()), delta(want.pts, want.dts()));
    }
    assert_eq!(
        frames::<Aac>(copy, AUDIO).len(),
        frames::<Aac>(&source, AUDIO).len()
    );
    assert_eq!(frames::<Scte35>(copy, CUES).len(), 1);
}

#[tokio::test(flavor = "multi_thread")]
async fn broadcasts_cross_quic_to_a_client_pinning_the_server() {
    let (a, b) = (
        Hub::new(HubConfig::default()),
        Hub::new(HubConfig::default()),
    );
    let (server, client, url) = loopback();
    let (serving, pulling) = (Shutdown::new(), Shutdown::new());
    let mut server_side = Supervisor::new(serving.clone());
    refract::waveguide::serve(&mut server_side, server, &a);
    let mut client_side = Supervisor::new(pulling.clone());
    refract::waveguide::pull(&mut client_side, client, url, &b);
    // Held from its first frame, before QUIC brings any in.
    let copy = b.subscribe("live/cam1").unwrap().interleave(Lag::Lossless);
    let server_side = tokio::spawn(server_side.run());
    let client_side = tokio::spawn(client_side.run());

    publish_clip(a.publish("live/cam1").unwrap()).await;
    same_clip(&collect(copy).await);

    pulling.trigger();
    finish(client_side).await.unwrap();
    serving.trigger();
    finish(server_side).await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn broadcasts_pushed_over_quic_come_into_the_servers_hub() {
    let (a, b) = (
        Hub::new(HubConfig::default()),
        Hub::new(HubConfig::default()),
    );
    let (server, client, url) = loopback();
    let (pushing, serving) = (Shutdown::new(), Shutdown::new());
    let mut server_side = Supervisor::new(serving.clone());
    refract::waveguide::serve(&mut server_side, server, &b);
    let mut client_side = Supervisor::new(pushing.clone());
    refract::waveguide::push(&mut client_side, client, url, &a);
    // Held from its first frame, before QUIC brings any in.
    let copy = b.subscribe("live/cam1").unwrap().interleave(Lag::Lossless);
    let server_side = tokio::spawn(server_side.run());
    let client_side = tokio::spawn(client_side.run());

    publish_clip(a.publish("live/cam1").unwrap()).await;
    same_clip(&collect(copy).await);

    pushing.trigger();
    finish(client_side).await.unwrap();
    serving.trigger();
    finish(server_side).await.unwrap();
}
