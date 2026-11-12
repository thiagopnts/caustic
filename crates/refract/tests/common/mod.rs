//! What the integration tests share: the clip, its tracks, and a live
//! source's pace.

#![allow(dead_code)]

use std::time::Duration;

use bdtss::framing::TsDemux;
use bytes::Bytes;
use lumen::codec::Codec;
use lumen::frame::Frame;
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::track::{TrackEvent, TrackId};
use radiant::{Interleave, Publisher};

pub const VIDEO: TrackId = TrackId(256);
pub const AUDIO: TrackId = TrackId(257);
pub const CUES: TrackId = TrackId(500);
/// The clip's SDT, PAT, and PMT.
pub const TABLES: usize = 3 * 188;
/// How much of a source goes in at a time, and the pause before the next.
pub const CHUNK: usize = 16 * 188;
pub const PACE: Duration = Duration::from_millis(10);

pub fn clip() -> Bytes {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
    Bytes::from(std::fs::read(path).expect("read the clip"))
}

pub fn demux(ts: Bytes) -> Vec<TrackEvent> {
    let mut demux = TsDemux::new();
    let mut events = Vec::new();
    demux.push(ts, &mut events);
    demux.flush(&mut events);
    events
}

pub fn frames<C: Codec>(events: &[TrackEvent], track: TrackId) -> Vec<Frame<C>> {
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

/// The tracks the events announce, sorted: a hang catalog lists a media
/// rendition only once it is configured, so the order varies.
pub fn added(events: &[TrackEvent]) -> Vec<String> {
    let mut added: Vec<String> = events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => Some(format!(
                "+{} {} {}",
                info.id,
                info.params.name(),
                info.language.as_deref().unwrap_or("-")
            )),
            _ => None,
        })
        .collect();
    added.sort();
    added.dedup();
    added
}

/// Everything `interleave` delivers until its broadcast ends, within ten
/// seconds.
pub async fn collect(mut interleave: Interleave) -> Vec<TrackEvent> {
    let all = async {
        let mut events = Vec::new();
        while let Some(event) = interleave.next().await {
            events.push(event);
        }
        events
    };
    tokio::time::timeout(Duration::from_secs(10), all)
        .await
        .expect("the broadcast to end")
}

/// Publishes the clip into `publisher`: its tables, which give every track
/// a carrier to MoQ, then the rest, a chunk at a time.
pub async fn publish_clip(mut publisher: Publisher) {
    let clip = clip();
    let mut demux = TsDemux::new().continuing(publisher.tracks());
    demux.push(clip.slice(..TABLES), &mut publisher);
    tokio::time::sleep(PACE).await;
    for at in (TABLES..clip.len()).step_by(CHUNK) {
        demux.push(clip.slice(at..clip.len().min(at + CHUNK)), &mut publisher);
        tokio::time::sleep(PACE).await;
    }
    demux.flush(&mut publisher);
}

/// `at` after `first`, in 90 kHz ticks.
pub fn delta(at: Timestamp, first: Timestamp) -> i64 {
    Timestamp::new(at.since(first), at.scale())
        .rescale(Timescale::MPEG)
        .ticks()
}
