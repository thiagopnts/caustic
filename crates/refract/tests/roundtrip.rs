//! Broadcasts through an in-process moq-net origin and back: a TS source
//! into one hub, out to MoQ, into another hub, and out again as TS, plus
//! moq-mux's own TS import and export on either side.
//!
//! Sources go in a little at a time, as live ones do, on tokio's paused
//! clock: each pause lets everything the last chunk set off settle, so a
//! track MoQ lists once it is configured has its readers before the
//! broadcast ends.

mod common;

use std::time::Duration;

use bdtss::framing::TsMux;
use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, H264, Scte35};
use lumen::frame::FrameFlags;
use lumen::stage::Stage;
use lumen::track::TrackEvent;
use moq_mux::container::ts;
use radiant::{Hub, HubConfig, Lag};

/// An origin whose driver runs on the test's runtime.
fn origin() -> moq_net::origin::Producer {
    let (origin, driver) =
        moq_net::origin::Producer::new(moq_net::origin::Config::default());
    tokio::spawn(moq_net::time::run(driver));
    origin
}

/// The clip through hub `a`, MoQ, and hub `b`: what `b`'s broadcast
/// delivers.
async fn through_moq() -> Vec<TrackEvent> {
    let (a, b) = (
        Hub::new(HubConfig::default()),
        Hub::new(HubConfig::default()),
    );
    let origin = origin();
    tokio::spawn(refract::serve(a.clone(), origin.clone()));
    // Held from its first frame, before MoQ brings any in.
    let interleave = b.subscribe("live/cam1").unwrap().interleave(Lag::Lossless);
    tokio::spawn(refract::ingest(origin.consume(), b.clone()));

    let publisher = a.publish("live/cam1").unwrap();
    publish_clip(publisher).await;
    // The publisher is gone, so is the broadcast, and MoQ ends the copy.
    collect(interleave).await
}

#[tokio::test(start_paused = true)]
async fn broadcasts_come_back_from_moq_as_they_went() {
    let source = demux(clip());
    let copy = through_moq().await;
    assert_eq!(
        added(&copy),
        ["+256 H264 -", "+257 Aac eng", "+500 Scte35 -"],
        "PIDs and languages survive"
    );

    let (want, got) = (frames::<H264>(&source, VIDEO), frames::<H264>(&copy, VIDEO));
    assert_eq!(got.len(), want.len());
    let config = got[0].config.as_deref().expect("configured");
    assert_eq!(Some(config), want[0].config.as_deref());
    assert!(got[0].flags.contains(FrameFlags::KEY));
    // One timeline, shifted: microseconds on MoQ, exact again at 90 kHz.
    let (got_first, want_first) = (got[0].pts, want[0].pts);
    for (n, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(got.payload.units(), want.payload.units(), "frame {n}");
        assert_eq!(
            delta(got.pts, got_first),
            delta(want.pts, want_first),
            "frame {n}"
        );
    }
    // Decode times are rebuilt from the reorder depth the SPS declares: the
    // encoder's own.
    for (n, (got, want)) in got.iter().zip(&want).enumerate() {
        assert_eq!(
            delta(got.dts(), got_first),
            delta(want.dts(), want_first),
            "frame {n}"
        );
    }

    let (want, got) = (frames::<Aac>(&source, AUDIO), frames::<Aac>(&copy, AUDIO));
    assert_eq!(got.len(), want.len());
    assert!(
        got.iter()
            .zip(&want)
            .all(|(got, want)| got.payload == want.payload)
    );
    assert!(
        got.iter()
            .all(|frame| frame.flags.contains(FrameFlags::KEY))
    );
    let cues = frames::<Scte35>(&copy, CUES);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].payload, frames::<Scte35>(&source, CUES)[0].payload);
}

#[tokio::test(start_paused = true)]
async fn ts_goes_through_moq_and_out_as_ts() {
    let copy = through_moq().await;
    let mut mux = TsMux::new();
    let mut ts = Vec::new();
    for event in copy {
        mux.push(event, &mut ts);
    }
    mux.flush(&mut ts);
    let remuxed = demux(Bytes::from(ts.concat()));
    assert_eq!(
        added(&remuxed),
        ["+256 H264 -", "+257 Aac eng", "+500 Scte35 -"]
    );
    let source = demux(clip());
    let want = frames::<H264>(&source, VIDEO);
    let got = frames::<H264>(&remuxed, VIDEO);
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(&want) {
        assert_eq!(got.payload.units(), want.payload.units());
    }
    assert_eq!(frames::<Aac>(&remuxed, AUDIO).len(), 25);
    assert_eq!(frames::<Scte35>(&remuxed, CUES).len(), 1);
}

#[tokio::test(start_paused = true)]
async fn moq_mux_exports_what_refract_publishes() {
    let hub = Hub::new(HubConfig::default());
    let origin = origin();
    tokio::spawn(refract::serve(hub.clone(), origin.clone()));
    let publisher = hub.publish("live/cam1").unwrap();
    let path = "live/cam1.hang";

    let export = {
        let origin = origin.consume();
        // Announced once the hub's broadcast starts.
        origin.routed(path).await;
        tokio::spawn(async move {
            let source = moq_mux::Source::new(origin, path);
            let mut export =
                ts::Export::with_ts(source, moq_mux::catalog::CatalogFormat::Hang)
                    .await
                    .unwrap()
                    .with_max_age(Duration::from_secs(30));
            let mut bytes = Vec::new();
            while let Ok(Some(chunk)) = export.next().await {
                bytes.extend_from_slice(&chunk.payload);
            }
            bytes
        })
    };
    publish_clip(publisher).await;
    let exported = tokio::time::timeout(Duration::from_secs(10), export)
        .await
        .expect("the export to end")
        .unwrap();
    let events = demux(Bytes::from(exported));
    assert_eq!(
        added(&events),
        ["+256 H264 -", "+257 Aac eng", "+500 Scte35 -"],
        "moq-mux lays the program out as its PMT did"
    );
    let source = demux(clip());
    let video = frames::<H264>(&events, VIDEO);
    assert_eq!(video.len(), frames::<H264>(&source, VIDEO).len());
    assert!(video[0].is_key());
    // moq-mux starts the program at the first keyframe, so what comes
    // before it stays out: the clip's first audio frame, and its cue.
    assert_eq!(
        frames::<Aac>(&events, AUDIO).len(),
        frames::<Aac>(&source, AUDIO).len() - 1
    );
}

#[tokio::test(start_paused = true)]
async fn refract_ingests_what_moq_mux_imports() {
    let origin = origin();
    let hub = Hub::new(HubConfig::default());
    let interleave = hub
        .subscribe("files/clip")
        .unwrap()
        .interleave(Lag::Lossless);
    tokio::spawn(refract::ingest(origin.consume(), hub.clone()));

    // moq-dev's own TS import publishes the clip.
    let mut broadcast = origin
        .publish("files/clip.hang", Default::default())
        .unwrap();
    let config = moq_mux::catalog::Config::default()
        .with_catalog(hang::Catalog::<ts::Ext>::default());
    let mut catalog = moq_mux::catalog::Producer::new(&mut broadcast, config).unwrap();
    let mut import = ts::Import::new(broadcast.clone(), catalog.reserve());
    for chunk in clip().chunks(CHUNK) {
        import.decode(chunk).unwrap();
        tokio::time::sleep(PACE).await;
    }
    import.finish().unwrap();
    catalog.finish().unwrap();
    broadcast.close();

    let events = collect(interleave).await;
    let names = added(&events);
    assert!(
        names.iter().any(|name| name.starts_with("+256 H264")),
        "{names:?}"
    );
    assert!(
        names.iter().any(|name| name.starts_with("+257 Aac")),
        "{names:?}"
    );
    let video = frames::<H264>(&events, VIDEO);
    assert!(!video.is_empty());
    assert!(video[0].is_key());
    assert!(
        video[0]
            .payload
            .units()
            .iter()
            .any(|unit| cleave::h264::nal_type(unit[0]) == cleave::h264::NAL_SPS),
        "avc3 carries its parameter sets in-band"
    );
    assert!(!frames::<Aac>(&events, AUDIO).is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_broadcast_published_again_comes_back_again() {
    let (a, b) = (
        Hub::new(HubConfig::default()),
        Hub::new(HubConfig::default()),
    );
    let origin = origin();
    tokio::spawn(refract::serve(a.clone(), origin.clone()));
    tokio::spawn(refract::ingest(origin.consume(), b.clone()));
    // A source that reconnects at once, as an encoder does: each session
    // comes back whole.
    let mut copies = Vec::new();
    for _ in 0..2 {
        copies.push(b.subscribe("live/cam1").unwrap().interleave(Lag::Lossless));
        publish_clip(a.publish("live/cam1").unwrap()).await;
    }
    let source = frames::<H264>(&demux(clip()), VIDEO).len();
    for copy in copies {
        assert_eq!(frames::<H264>(&collect(copy).await, VIDEO).len(), source);
    }
}
