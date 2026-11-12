//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use bytes::Bytes;
use lumen::codec::{
    Aac, AacConfig, AudioParams, AvcConfig, Codec, H264, NalUnits, VideoParams,
};
use lumen::frame::Frame;
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

pub const VIDEO: TrackId = TrackId(0x100);
pub const AUDIO_1: TrackId = TrackId(0x101);
pub const AUDIO_2: TrackId = TrackId(0x102);
pub const AUDIO_3: TrackId = TrackId(0x103);
pub const CUES: TrackId = TrackId(0x1f0);

pub const IDR: &[u8] = &[0x65, 0x88];
pub const SLICE: &[u8] = &[0x41, 0x9a];
pub const SEI: &[u8] = &[0x06, 0x04, 0x47];

/// `ms` milliseconds on the 90 kHz clock.
pub fn at(ms: i64) -> Timestamp {
    Timestamp::new(ms * 90, Timescale::MPEG)
}

/// `ticks` of the 90 kHz clock.
pub fn ticks(ticks: i64) -> Timestamp {
    Timestamp::new(ticks, Timescale::MPEG)
}

pub fn video(height: u32) -> VideoParams {
    VideoParams {
        width: height * 16 / 9,
        height,
        frame_rate: Some(FrameRate::FPS_29_97),
    }
}

pub fn avc(height: u32) -> AvcConfig {
    AvcConfig {
        record: Bytes::from_static(&[1, 0x64, 0, 0x28]),
        video: video(height),
    }
}

pub fn aac() -> AacConfig {
    AacConfig {
        audio_specific_config: Bytes::from_static(&[0x11, 0x90]),
        audio: AudioParams {
            sample_rate: 48_000,
            channels: 2,
            frame_samples: Some(1_024),
        },
    }
}

pub fn h264_track(id: TrackId) -> TrackInfo {
    TrackInfo::new::<H264>(id, avc(1080), Timescale::MPEG)
}

pub fn aac_track(id: TrackId) -> TrackInfo {
    TrackInfo::new::<Aac>(id, aac(), Timescale::MPEG)
}

/// An H.264 access unit at `ms` made of `units`; a keyframe when it holds
/// an IDR slice.
pub fn picture(ms: i64, units: &[&'static [u8]]) -> Frame<H264> {
    let frame = Frame::new(
        at(ms),
        NalUnits::new(units.iter().map(|unit| Bytes::from_static(unit)).collect()),
    );
    if units.contains(&IDR) {
        frame.key()
    } else {
        frame
    }
}

/// An AAC frame at `ms`.
pub fn audio(ms: i64) -> Frame<Aac> {
    Frame::new(at(ms), Bytes::from_static(&[0x21, 0x10])).key()
}

/// The `C` frames of `track` among `events`.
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

/// The tracks `events` announce, in order.
pub fn announced(events: &[TrackEvent]) -> Vec<TrackInfo> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => Some(info.clone()),
            _ => None,
        })
        .collect()
}
