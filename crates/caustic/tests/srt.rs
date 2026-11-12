//! SRT in and out over the loopback. An encoder publishes a feed to a
//! relay's SRT listener at the pace of its PCRs, a player asks the relay's
//! other listener for it, and what the player receives is demuxed and held
//! against the feed. The
//! relay's listeners come from each SRT stack, and the encoder and player
//! are surto's, so libsrt's runs meet surto too.

#![cfg(feature = "srt")]

mod common;

use std::net::SocketAddr;
use std::time::Duration;

use caustic::broadcast::{Disconnect, Hub, HubConfig, Publisher};
use caustic::codec::{Aac, H264, H265, Scte35};
use caustic::runtime::{Input, Listener, Output, RunError, Shutdown, Supervisor, route};
use caustic::srt::config::TransType;
use caustic::srt::{Config, Conn, default_config, dial};
use caustic::time::FrameRate;
use caustic::track::TrackEvent;
use caustic::ts::Bytes;
use caustic::ts::framing::{TsDemux, TsMux};
use common::*;
use tokio::net::UdpSocket;
use tokio::task::JoinHandle;

const NAME: &str = "live/cam1";

/// File mode, which has no delivery delay and delivers what was sent before
/// it closes, with `stream_id`.
fn config(stream_id: &str) -> Config {
    let mut config = default_config();
    config.trans_type = TransType::File;
    config.stream_id = stream_id.into();
    config
}

async fn until(what: &str, condition: impl Fn() -> bool) {
    for _ in 0..2_000 {
        if condition() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("timed out waiting for {what}");
}

/// A relay on the loopback: SRT in, a hub, and SRT out.
struct Relay {
    hub: Hub,
    ingest: SocketAddr,
    serve: SocketAddr,
    shutdown: Shutdown,
    running: JoinHandle<Result<(), RunError>>,
}

impl Relay {
    /// A relay whose listeners `listen` makes, and whose hub follows
    /// `policy`.
    fn start<L>(listen: fn(std::net::UdpSocket, Config) -> L, policy: HubConfig) -> Self
    where
        L: Listener,
        L::Session: Input + Output,
    {
        let ingest = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let serve = std::net::UdpSocket::bind("127.0.0.1:0").unwrap();
        let (ingest_address, serve_address) =
            (ingest.local_addr().unwrap(), serve.local_addr().unwrap());
        let hub = Hub::new(policy);
        let shutdown = Shutdown::new();
        let mut runtime = Supervisor::new(shutdown.clone());
        runtime.ingest(
            listen(ingest, config("")),
            route::stream_id("live/"),
            |publisher: &Publisher| TsDemux::new().continuing(publisher.tracks()),
            &hub,
        );
        runtime.serve(
            listen(serve, config("")),
            route::stream_id("live/"),
            TsMux::new,
            &hub,
        );
        Self {
            hub,
            ingest: ingest_address,
            serve: serve_address,
            shutdown,
            running: tokio::spawn(runtime.run()),
        }
    }

    fn listed(&self) -> usize {
        self.hub
            .get(NAME)
            .map_or(0, |broadcast| broadcast.catalog().borrow().tracks.len())
    }

    /// An encoder's session for `cam1` that has sent the tables `feed`
    /// starts with, once the hub lists the tracks they declare.
    async fn publish(&self, feed: &Bytes) -> Conn {
        let local = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let encoder = dial(local, self.ingest, &config("cam1")).await.unwrap();
        let tables = tables(feed);
        encoder.write(&feed[..tables]).await.unwrap();
        let declared = lifecycle(&demux(feed.slice(..tables))).len();
        until("the feed's tracks", || self.listed() == declared).await;
        encoder
    }

    /// What a player that asks for `cam1` receives, until the relay closes
    /// its session.
    async fn play(&self) -> JoinHandle<Bytes> {
        let local = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let player = dial(local, self.serve, &config("cam1")).await.unwrap();
        let received = tokio::spawn(async move {
            let mut received = Vec::new();
            while let Some(message) = player.read().await {
                received.extend_from_slice(&message);
            }
            Bytes::from(received)
        });
        // Its session subscribes from the broadcast's newest groups: let it
        // do so before the first frame.
        tokio::time::sleep(Duration::from_millis(100)).await;
        received
    }

    /// Waits until no session publishes the broadcast: until then, the hub
    /// refuses another publisher.
    async fn until_unpublished(&self) {
        until("the session to end", || self.hub.publish(NAME).is_ok()).await;
    }

    async fn stop(self) {
        self.shutdown.trigger();
        tokio::time::timeout(Duration::from_secs(10), self.running)
            .await
            .expect("the relay to stop")
            .unwrap()
            .unwrap();
    }
}

/// Sends the rest of `feed`, after its tables, as an encoder does: in
/// SRT-sized messages, at the pace of its PCRs. Then closes the session.
async fn send_rest(encoder: Conn, feed: &Bytes) {
    let mut paced = Chunks::of(&feed.slice(tables(feed)..));
    while let Some(piece) = paced.read().await.unwrap() {
        encoder.write(&piece).await.unwrap();
    }
    encoder.close().await;
}

/// What the player received, within ten seconds.
async fn received(player: JoinHandle<Bytes>) -> Bytes {
    let received = tokio::time::timeout(Duration::from_secs(10), player)
        .await
        .expect("the relay to close the player's session")
        .unwrap();
    assert_eq!(received.len() % 188, 0, "whole packets");
    received
}

/// `feed` through a relay: what its player received, and that demuxed.
async fn relayed<L>(
    listen: fn(std::net::UdpSocket, Config) -> L,
    feed: &Bytes,
) -> (Bytes, Vec<TrackEvent>)
where
    L: Listener,
    L::Session: Input + Output,
{
    let relay = Relay::start(listen, HubConfig::default());
    let encoder = relay.publish(feed).await;
    let player = relay.play().await;
    send_rest(encoder, feed).await;
    // The broadcast ends with its session, and the player's session with it.
    let received = received(player).await;
    relay.stop().await;
    let events = demux(received.clone());
    (received, events)
}

async fn audio_only_feeds_cross<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let feed = only(&[AUDIO]);
    let (ts, events) = relayed(listen, &feed).await;
    assert_eq!(lifecycle(&events), ["+257 Aac eng"]);
    let (got, want) = (
        frames::<Aac>(&events, AUDIO),
        frames::<Aac>(&demux(feed), AUDIO),
    );
    assert_eq!(units(&got), units(&want));
    assert_eq!(timing(&got), timing(&want));
    // Without video, the PCR rides on the audio.
    assert_eq!(pcr_pids(&ts), [257]);
}

async fn video_only_feeds_cross<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let feed = only(&[VIDEO]);
    let (ts, events) = relayed(listen, &feed).await;
    assert_eq!(lifecycle(&events), ["+256 H264 -"]);
    let (got, want) = (
        frames::<H264>(&events, VIDEO),
        frames::<H264>(&demux(feed), VIDEO),
    );
    assert_eq!(units(&got), units(&want));
    assert_eq!(timing(&got), timing(&want));
    assert_eq!(pcr_pids(&ts), [256]);
}

async fn pmt_changes_cross<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let feed = with_pmt_changes();
    let source = demux(feed.clone());
    let mut want = CLIP_TRACKS.to_vec();
    want.extend(["+258 Aac spa", "-257"]);
    assert_eq!(lifecycle(&source), want, "the feed's PMT versions");

    let (_, events) = relayed(listen, &feed).await;
    assert_eq!(lifecycle(&events), want);
    for track in [AUDIO, DUB] {
        assert_eq!(
            units(&frames::<Aac>(&events, track)),
            units(&frames::<Aac>(&source, track)),
            "track {track}"
        );
    }
    assert_eq!(frames::<H264>(&events, VIDEO).len(), 16);
}

async fn silent_pids_cross<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let feed = with_silent_dub();
    let (_, events) = relayed(listen, &feed).await;
    // The relay's PMT mirrors the encoder's, silent dub and all.
    assert_eq!(lifecycle(&events), lifecycle(&demux(feed)));
    assert!(lifecycle(&events).contains(&"+258 Aac spa".to_owned()));
    assert!(frames::<Aac>(&events, DUB).is_empty());
    assert_eq!(frames::<H264>(&events, VIDEO).len(), 16);
    assert_eq!(frames::<Aac>(&events, AUDIO).len(), 25);
}

async fn reconnects_continue<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let relay = Relay::start(
        listen,
        HubConfig {
            disconnect: Disconnect::Keep,
            ..HubConfig::default()
        },
    );
    let feed = clip_with_pcrs();
    let encoder = relay.publish(&feed).await;
    let player = relay.play().await;
    send_rest(encoder, &feed).await;
    relay.until_unpublished().await;
    // The encoder comes back and sends the same feed, timestamps and all.
    let encoder = relay.publish(&feed).await;
    send_rest(encoder, &feed).await;
    relay.until_unpublished().await;
    assert!(relay.hub.end(NAME));
    let events = demux(received(player).await);
    relay.stop().await;

    // One broadcast throughout: no track left, and none joined again.
    assert_eq!(lifecycle(&events), CLIP_TRACKS);
    let video = frames::<H264>(&events, VIDEO);
    assert_eq!(video.len(), 32);
    assert_eq!(frames::<Aac>(&events, AUDIO).len(), 50);
    assert_eq!(frames::<Scte35>(&events, CUES).len(), 2);
    // The second session's timeline carries on from the first's.
    assert!(
        video.windows(2).all(|pair| pair[0].dts() < pair[1].dts()),
        "decode times rise throughout"
    );
    // Its first picture follows the first session's last. The cue that
    // opens its timeline knows nothing of video's reorder delay, so video
    // resumes up to two frames later than one frame on.
    let gap = session_gap(&video);
    assert!(
        (3_750..=3 * 3_750).contains(&gap),
        "{gap} ticks between the sessions"
    );
}

async fn drop_frame_material_crosses<L>(listen: fn(std::net::UdpSocket, Config) -> L)
where
    L: Listener,
    L::Session: Input + Output,
{
    let feed = drop_frame();
    let (_, events) = relayed(listen, &feed).await;
    assert_eq!(lifecycle(&events), ["+256 H265 -"]);
    assert_eq!(timecodes::<H265>(&events, VIDEO), LABELS);
    let (got, want) = (
        frames::<H265>(&events, VIDEO),
        frames::<H265>(&demux(feed), VIDEO),
    );
    assert_eq!(timing(&got), timing(&want));
    assert_eq!(frame_rate(&got), Some(FrameRate::FPS_29_97));
}

/// The tests, over the listeners of one SRT stack.
macro_rules! over {
    ($stack:ident, $from_std:path) => {
        mod $stack {
            #[tokio::test(flavor = "multi_thread")]
            async fn audio_only_feeds_cross() {
                super::audio_only_feeds_cross($from_std).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn video_only_feeds_cross() {
                super::video_only_feeds_cross($from_std).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn pmt_changes_cross() {
                super::pmt_changes_cross($from_std).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn silent_pids_cross() {
                super::silent_pids_cross($from_std).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn reconnects_continue() {
                super::reconnects_continue($from_std).await;
            }

            #[tokio::test(flavor = "multi_thread")]
            async fn drop_frame_material_crosses() {
                super::drop_frame_material_crosses($from_std).await;
            }
        }
    };
}

over!(surto, caustic::srt::waveguide::SrtListener::from_std);
#[cfg(feature = "libsrt")]
over!(libsrt, caustic::libsrt::waveguide::SrtListener::from_std);
