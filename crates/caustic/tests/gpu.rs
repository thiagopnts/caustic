//! A transcode on the GPU between hubs, end to end: the bundled clip's
//! H.264 decoded on NVDEC and encoded again on NVENC by `process`, its audio
//! and cue passed through, and every track's timeline kept, so the outputs
//! play in sync. It returns early where there is no NVIDIA driver or device,
//! as on CI.

#![cfg(feature = "cuda")]

mod common;

use std::collections::BTreeMap;
use std::time::Duration;

use caustic::broadcast::{Hub, HubConfig, Interleave, Lag};
use caustic::codec::{CodecParams, H264, Kind};
use caustic::gpu::cuda::{AnyDecoder, Device, Encoder, EncoderConfig, Error};
use caustic::runtime::{RunError, Shutdown, Supervisor};
use caustic::stage::{Emit, Stage, transcode};
use caustic::timeline::{Rebase, RebaseConfig};
use caustic::track::{TrackEvent, TrackId, TrackInfo};
use caustic::ts::framing::TsDemux;
use common::clip;

/// Whether GPU 0 is there to transcode on.
fn gpu() -> bool {
    match Device::open(0) {
        Ok(_) => true,
        Err(Error::Load { .. } | Error::NoDevice { .. }) => false,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

/// Everything a reader gets until its broadcast ends, within ten seconds.
async fn collect(mut events: Interleave) -> Vec<TrackEvent> {
    let mut all = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(event) = events.next().await {
            all.push(event);
        }
    })
    .await
    .expect("the broadcast to end");
    all
}

/// Each track's presentation times, in order.
fn presented(events: &[TrackEvent]) -> BTreeMap<TrackId, Vec<i64>> {
    let mut tracks: BTreeMap<TrackId, Vec<i64>> = BTreeMap::new();
    for event in events {
        if let TrackEvent::Frame(id, frame) = event {
            tracks
                .entry(*id)
                .or_default()
                .push(frame.pts().rescale(caustic::time::Timescale::MPEG).ticks());
        }
    }
    for times in tracks.values_mut() {
        times.sort_unstable();
    }
    tracks
}

/// The last announcement of each track.
fn announced(events: &[TrackEvent]) -> BTreeMap<TrackId, TrackInfo> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => Some((info.id, info.clone())),
            _ => None,
        })
        .collect()
}

#[tokio::test(flavor = "multi_thread")]
async fn a_gpu_transcode_between_hubs_keeps_every_track_in_step() {
    if !gpu() {
        return;
    }
    let source = Hub::new(HubConfig::default());
    let transcoded = Hub::with_timeline(HubConfig::default(), || {
        Rebase::new(RebaseConfig {
            max_step: Duration::from_secs(86_400),
            ..RebaseConfig::default()
        })
    });
    let mut runtime = Supervisor::new(Shutdown::new());
    runtime.process(
        (&source, "cam"),
        (&transcoded, "cam"),
        Lag::Lossless,
        || {
            let device = Device::open(0)?;
            Ok::<_, Error>(transcode::<H264, _, _>(move |track| {
                (track.kind() == Kind::Video).then(|| {
                    let rate = track.video().and_then(|video| video.frame_rate);
                    AnyDecoder::new(&device, track).expect("NVDEC").then(
                        Encoder::<H264>::new(
                            &device,
                            EncoderConfig::new(2_000_000, rate),
                        )
                        .expect("NVENC"),
                    )
                })
            }))
        },
    );
    let original = source
        .subscribe("cam")
        .expect("open")
        .interleave(Lag::Lossless);
    let processed = transcoded
        .subscribe("cam")
        .expect("open")
        .interleave(Lag::Lossless);
    let running = tokio::spawn(runtime.run());

    let mut events = Vec::new();
    let mut demux = TsDemux::new();
    demux.push(clip(), &mut events);
    demux.flush(&mut events);
    let mut publisher = source.publish("cam").expect("publish");
    for event in events {
        publisher.emit(event);
    }
    drop(publisher);
    let (original, processed) = (collect(original).await, collect(processed).await);
    let ended: Result<(), RunError> =
        tokio::time::timeout(Duration::from_secs(10), running)
            .await
            .expect("the runtime to stop")
            .expect("the runtime not to panic");
    ended.expect("a clean end");

    let (before, after) = (announced(&original), announced(&processed));
    let video = before
        .values()
        .find(|info| info.kind() == Kind::Video)
        .map(|info| info.id)
        .expect("a video track");
    assert!(matches!(before[&video].params, CodecParams::H264(_)));
    assert!(
        matches!(after[&video].params, CodecParams::H264(Some(_))),
        "the same track, H.264 from NVENC, configured by its first keyframe: {:?}",
        after[&video]
    );
    for (id, info) in &before {
        if *id != video {
            assert_eq!(&after[id], info, "track {id} as it was");
        }
    }

    // Every frame, each track's timeline shifted by one and the same amount,
    // so the outputs play in sync.
    let (before, after) = (presented(&original), presented(&processed));
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>()
    );
    let shift = after[&video][0] - before[&video][0];
    for (id, times) in &before {
        assert_eq!(after[id].len(), times.len(), "track {id}: every frame");
        let shifted: Vec<i64> = times.iter().map(|time| time + shift).collect();
        assert_eq!(after[id], shifted, "track {id}: in step with the video");
    }
}
