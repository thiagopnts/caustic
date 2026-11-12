//! AAC framing over encoder output: raw access units timed by exact sample
//! counts, the `AudioSpecificConfig`, and frames split across chunks.

#![cfg(feature = "lumen")]

mod common;

use bytes::Bytes;
use cleave::aac;
use cleave::framing::AdtsParser;
use common::*;
use lumen::codec::Aac;
use lumen::frame::{Frame, FrameFlags};
use lumen::time::Timescale;

fn summary(frames: &[Frame<Aac>]) -> Vec<(i64, FrameFlags, Bytes)> {
    frames
        .iter()
        .map(|frame| (frame.pts.ticks(), frame.flags, frame.payload.clone()))
        .collect()
}

#[test]
fn frames_are_timed_by_their_sample_counts() {
    let stream = fixture("aac_44100.adts");
    let frames = parse(AdtsParser::new(), &stream);
    assert_eq!(frames.len(), 23);
    let config = frames[0].config.as_ref().expect("configured");
    assert_eq!(
        &config.audio_specific_config[..],
        &[0x12, 0x08],
        "AAC-LC, 44.1 kHz, mono"
    );
    assert_eq!(
        (config.audio.sample_rate, config.audio.channels),
        (44_100, 1)
    );
    for (n, frame) in frames.iter().enumerate() {
        // 2089.8 ticks per frame, each frame placed from its sample count.
        assert_eq!(
            frame.pts,
            config.audio.frame_time(n as i64, Timescale::MPEG).unwrap()
        );
        assert_eq!(frame.flags, FrameFlags::KEY);
    }
    let steps: Vec<i64> = frames
        .windows(2)
        .map(|w| w[1].pts.since(w[0].pts))
        .collect();
    assert!(steps.iter().all(|&step| step == 2_089 || step == 2_090));
    assert!(frames[1..].iter().all(|frame| frame.config.is_none()));
}

#[test]
fn payloads_are_raw_access_units() {
    let stream = fixture("aac_44100.adts");
    let frames = parse(AdtsParser::new(), &stream);
    let adts: Vec<aac::AdtsFrame> = aac::adts_frames(&stream).collect();
    assert_eq!(adts.len(), frames.len());
    for (frame, adts) in frames.iter().zip(&adts) {
        assert_eq!(&frame.payload[..], &stream[adts.payload_range()]);
        assert_eq!(
            frame.payload.as_ptr(),
            stream[adts.payload_range()].as_ptr(),
            "shared"
        );
    }
}

#[test]
fn any_chunking_yields_the_same_frames() {
    let stream = fixture("aac_44100.adts");
    let want = summary(&parse(AdtsParser::new(), &stream));
    for size in [1, 6, 13, 188, 1_000] {
        let frames = parse_in(AdtsParser::new(), &stream, size);
        assert_eq!(summary(&frames), want, "{size}-byte chunks");
    }
}
