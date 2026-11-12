//! Fixtures shared by the integration tests.

#![allow(dead_code)]

use std::pin::pin;
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use lumen::codec::{Aac, AacConfig, AudioParams, AvcConfig, H264, NalUnits, VideoParams};
use lumen::frame::Frame;
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::track::{TrackId, TrackInfo};
use radiant::TrackChange;

pub const VIDEO: TrackId = TrackId(0x100);
pub const AUDIO_1: TrackId = TrackId(0x101);
pub const AUDIO_2: TrackId = TrackId(0x102);
pub const AUDIO_3: TrackId = TrackId(0x103);
pub const AUDIO_4: TrackId = TrackId(0x104);
pub const CUES: TrackId = TrackId(0x1f0);

pub const IDR: &[u8] = &[0x65, 0x88];
pub const SLICE: &[u8] = &[0x41, 0x9a];

/// `ms` milliseconds on the 90 kHz clock.
pub fn at(ms: i64) -> Timestamp {
    Timestamp::new(ms * 90, Timescale::MPEG)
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

/// An H.264 access unit at `ms`: an IDR picture, or a slice that depends on
/// one.
pub fn picture(ms: i64, key: bool) -> Frame<H264> {
    let unit = if key { IDR } else { SLICE };
    let frame = Frame::new(at(ms), NalUnits::new(vec![Bytes::from_static(unit)]));
    if key { frame.key() } else { frame }
}

/// A GOP: a keyframe at `start_ms` and `deltas` pictures 40 ms apart.
pub fn gop(start_ms: i64, deltas: i64) -> Vec<Frame<H264>> {
    let mut gop = vec![picture(start_ms, true)];
    gop.extend((1..=deltas).map(|i| picture(start_ms + i * 40, false)));
    gop
}

/// An AAC frame at `ms`.
pub fn audio(ms: i64) -> Frame<Aac> {
    Frame::new(at(ms), Bytes::from_static(&[0x21, 0x10])).key()
}

/// The track a change adds.
pub fn added(change: Option<TrackChange>) -> TrackId {
    match change {
        Some(TrackChange::Added(entry)) => entry.info.id,
        other => panic!("expected an addition, got {other:?}"),
    }
}

/// Polls `future` once: its output if it is ready now, `None` if it would
/// wait.
pub fn now<F: Future>(future: F) -> Option<F::Output> {
    let mut future = pin!(future);
    match future
        .as_mut()
        .poll(&mut Context::from_waker(Waker::noop()))
    {
        Poll::Ready(output) => Some(output),
        Poll::Pending => None,
    }
}
