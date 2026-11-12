//! Through MoQ in process: a feed published into one hub, out to a moq-net
//! origin as a hang broadcast, read from the origin into another hub, and
//! muxed back into TS as an output would.
//!
//! The feeds go in at the pace of their PCRs, as an encoder sends them, on
//! Tokio's paused clock: each wait lets everything the last piece set off
//! settle, so a track that MoQ lists once it is configured has its reader
//! before its next frame.

#![cfg(feature = "moq")]

mod common;

use std::time::Duration;

use caustic::broadcast::{Disconnect, Hub, HubConfig, Interleave, Lag, Publisher};
use caustic::codec::{Aac, H264, H265, Scte35};
use caustic::frame::FrameFlags;
use caustic::moq::moq_net;
use caustic::runtime::Input;
use caustic::stage::Stage;
use caustic::time::FrameRate;
use caustic::track::TrackEvent;
use caustic::ts::Bytes;
use caustic::ts::framing::TsDemux;
use common::*;
use tokio::task::JoinHandle;
use tokio::time::Instant;

const NAME: &str = "live/cam1";

/// Hub `a`, whose broadcasts go out to MoQ, and hub `b`, which reads them
/// back, with `b`'s copy of `live/cam1` held from its first frame.
fn joined(policy: HubConfig) -> (Hub, Hub, Interleave) {
    let (a, b) = (Hub::new(policy), Hub::new(HubConfig::default()));
    let (origin, driver) =
        moq_net::origin::Producer::new(moq_net::origin::Config::default());
    tokio::spawn(moq_net::time::run(driver));
    tokio::spawn(caustic::moq::serve(a.clone(), origin.clone()));
    let copy = b.subscribe(NAME).unwrap().interleave(Lag::Lossless);
    tokio::spawn(caustic::moq::ingest(origin.consume(), b.clone()));
    (a, b, copy)
}

/// Publishes `feed` into `publisher` as an encoder sends it.
async fn publish(publisher: &mut Publisher, feed: &Bytes) {
    let mut demux = TsDemux::new().continuing(publisher.tracks());
    play(&mut demux, publisher, feed.clone()).await;
    demux.flush(publisher);
}

/// `ts` through `demux` into `publisher`, at the pace of its PCRs.
async fn play(demux: &mut TsDemux, publisher: &mut Publisher, ts: Bytes) {
    let mut paced = Chunks::of(&ts);
    while let Some(piece) = paced.read().await.unwrap() {
        demux.push(piece, publisher);
    }
}

/// Everything `copy` delivers until its broadcast ends, read as it comes,
/// as a live output reads it.
fn collect(mut copy: Interleave) -> JoinHandle<Vec<TrackEvent>> {
    tokio::spawn(async move {
        let mut events = Vec::new();
        while let Some(event) = copy.next().await {
            events.push(event);
        }
        events
    })
}

/// What `collect` gathered, within a minute.
async fn collected(copy: JoinHandle<Vec<TrackEvent>>) -> Vec<TrackEvent> {
    tokio::time::timeout(Duration::from_secs(60), copy)
        .await
        .expect("the copy to end")
        .unwrap()
}

/// `feed` through MoQ: what the far hub delivers, and that muxed into TS.
async fn through_moq(feed: &Bytes) -> (Vec<TrackEvent>, Bytes) {
    let (a, _b, copy) = joined(HubConfig::default());
    let copy = collect(copy);
    let mut publisher = a.publish(NAME).unwrap();
    publish(&mut publisher, feed).await;
    // The broadcast ends with its publisher, and MoQ ends the copy.
    drop(publisher);
    let copy = collected(copy).await;
    let ts = mux(copy.clone());
    (copy, ts)
}

/// The tracks' comings and goings, with those of the first catalog sorted:
/// a hang catalog lists a rendition once it is configured, so their order
/// varies.
fn changes(events: &[TrackEvent], first: usize) -> Vec<String> {
    let mut changes = lifecycle(events);
    changes[..first].sort();
    changes
}

#[tokio::test(start_paused = true)]
async fn audio_only_feeds_cross_moq() {
    let feed = only(&[AUDIO]);
    let (_, ts) = through_moq(&feed).await;
    let out = demux(ts.clone());
    assert_eq!(lifecycle(&out), ["+257 Aac eng"]);
    let (got, want) = (
        frames::<Aac>(&out, AUDIO),
        frames::<Aac>(&demux(feed), AUDIO),
    );
    assert_eq!(units(&got), units(&want));
    assert_eq!(timing(&got), timing(&want));
    // Without video, the PCR rides on the audio.
    assert_eq!(pcr_pids(&ts), [257]);
}

#[tokio::test(start_paused = true)]
async fn video_only_feeds_cross_moq() {
    let feed = only(&[VIDEO]);
    let (_, ts) = through_moq(&feed).await;
    let out = demux(ts);
    assert_eq!(lifecycle(&out), ["+256 H264 -"]);
    let (got, want) = (
        frames::<H264>(&out, VIDEO),
        frames::<H264>(&demux(feed), VIDEO),
    );
    assert_eq!(units(&got), units(&want));
    // MoQ carries presentation times only: the decode times are rebuilt,
    // as the encoder gave them.
    assert_eq!(timing(&got), timing(&want));
}

#[tokio::test(start_paused = true)]
async fn pmt_changes_cross_moq() {
    let feed = with_pmt_changes();
    let source = demux(feed.clone());
    let out = demux(through_moq(&feed).await.1);
    // The catalog follows each PMT version, and the TS out of it does too.
    let mut want = CLIP_TRACKS.to_vec();
    want.extend(["+258 Aac spa", "-257"]);
    assert_eq!(changes(&out, 3), want);
    for track in [AUDIO, DUB] {
        assert_eq!(
            units(&frames::<Aac>(&out, track)),
            units(&frames::<Aac>(&source, track)),
            "track {track}"
        );
    }
    assert_eq!(frames::<H264>(&out, VIDEO).len(), 16);
}

#[tokio::test(start_paused = true)]
async fn silent_pids_hold_the_first_catalog_ten_seconds_and_stay_out() {
    let feed = with_silent_dub();
    let (a, b, copy) = joined(HubConfig::default());
    let copy = collect(copy);
    let catalog = b.subscribe(NAME).unwrap().catalog();
    let start = Instant::now();
    let listed = tokio::spawn(async move {
        let mut catalog = catalog;
        let _ = catalog.wait_for(|catalog| !catalog.tracks.is_empty()).await;
        start.elapsed()
    });
    let mut publisher = a.publish(NAME).unwrap();
    let mut demux_chain = TsDemux::new().continuing(publisher.tracks());
    let tables = tables(&feed);
    demux_chain.push(feed.slice(..tables), &mut publisher);
    // The dub never configures: the first catalog waits for it as long as
    // it may, then goes out without it.
    tokio::time::sleep(Duration::from_secs(11)).await;
    let waited = listed.await.unwrap();
    assert!(
        (Duration::from_secs(10)..Duration::from_secs(11)).contains(&waited),
        "the first catalog went out after {waited:?}"
    );
    play(&mut demux_chain, &mut publisher, feed.slice(tables..)).await;
    demux_chain.flush(&mut publisher);
    drop(publisher);
    let out = demux(mux(collected(copy).await));

    // MoQ lists a rendition only once it is configured: the dub never is.
    let mut tracks = lifecycle(&out);
    tracks.sort();
    assert_eq!(tracks, CLIP_TRACKS);
    assert_eq!(frames::<H264>(&out, VIDEO).len(), 16);
    assert_eq!(frames::<Aac>(&out, AUDIO).len(), 25);
}

#[tokio::test(start_paused = true)]
async fn reconnects_continue_over_moq() {
    let (a, _b, copy) = joined(HubConfig {
        disconnect: Disconnect::Keep,
        ..HubConfig::default()
    });
    let copy = collect(copy);
    let feed = clip_with_pcrs();
    for _ in 0..2 {
        // The encoder's session, and then the one it comes back with, with
        // the same feed, timestamps and all.
        let mut publisher = a.publish(NAME).unwrap();
        publish(&mut publisher, &feed).await;
    }
    assert!(a.end(NAME));
    let copy = collected(copy).await;
    let out = demux(mux(copy.clone()));

    // One broadcast throughout, on MoQ and in the TS out of it.
    assert_eq!(changes(&out, 3), CLIP_TRACKS);
    let video = frames::<H264>(&copy, VIDEO);
    assert_eq!(video.len(), 32);
    assert_eq!(frames::<Aac>(&copy, AUDIO).len(), 50);
    assert_eq!(frames::<Scte35>(&copy, CUES).len(), 2);
    // The second session's timeline carries on from the first's, and MoQ
    // marks where it took over.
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
    let audio = frames::<Aac>(&copy, AUDIO);
    for (track, frames) in [("video", flags(&video)), ("audio", flags(&audio))] {
        let half = frames.len() / 2;
        assert!(
            !frames[..half].contains(&true)
                && frames[half]
                && !frames[half + 1..].contains(&true),
            "{track}: only the takeover's first frame is a discontinuity"
        );
    }
}

/// Whether each frame is flagged as a discontinuity.
fn flags<C: caustic::codec::Codec>(frames: &[caustic::frame::Frame<C>]) -> Vec<bool> {
    frames
        .iter()
        .map(|frame| frame.flags.contains(FrameFlags::DISCONTINUITY))
        .collect()
}

#[tokio::test(start_paused = true)]
async fn drop_frame_material_crosses_moq() {
    let feed = drop_frame();
    let (copy, ts) = through_moq(&feed).await;
    let out = demux(ts);
    assert_eq!(lifecycle(&out), ["+256 H265 -"]);
    // The catalog's frame rate is a float, which comes back exact.
    let rate = info(&copy, VIDEO).and_then(|info| info.video()?.frame_rate);
    assert_eq!(rate, Some(FrameRate::FPS_29_97));
    // The time code SEI rides in band, so the TS out of MoQ carries it.
    assert_eq!(timecodes::<H265>(&out, VIDEO), LABELS);
    let (got, want) = (
        frames::<H265>(&out, VIDEO),
        frames::<H265>(&demux(feed), VIDEO),
    );
    assert_eq!(units(&got), units(&want));
    assert_eq!(frame_rate(&got), Some(FrameRate::FPS_29_97));
    // Exact NTSC presentation times. The SPS lets the encoder reorder two
    // frames deep, so each frame decodes two frames ahead of its
    // presentation, as such a decoder would schedule it, though this
    // encoder never reordered.
    let presented = |frames: &[caustic::frame::Frame<H265>]| -> Vec<i64> {
        timing(frames).into_iter().map(|(_, pts)| pts).collect()
    };
    assert_eq!(presented(&got), presented(&want));
    assert!(
        got.iter()
            .all(|frame| delta(frame.pts, frame.dts()) == 2 * 3_003)
    );
}
