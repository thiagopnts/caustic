//! H.264 framing over encoder output: access units on the exact 59.94 fps
//! grid, keyframes, configurations, PES timing, captions, and chunking.

#![cfg(feature = "lumen")]

mod common;

use bytes::Bytes;
use cleave::framing::{Chunk, Extract, H264Parser};
use common::*;
use lumen::codec::H264;
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::CaptionData;
use lumen::stage::Stage;
use lumen::time::{FrameRate, Timescale};

type Summary = Vec<(i64, FrameFlags, Vec<Bytes>)>;

fn summary(frames: &[Frame<H264>]) -> Summary {
    frames
        .iter()
        .map(|frame| {
            (
                frame.pts.ticks(),
                frame.flags,
                frame.payload.units().to_vec(),
            )
        })
        .collect()
}

/// The fixture's access units, each re-serialized as one PES payload would
/// carry it.
fn access_units() -> Vec<Bytes> {
    parse(H264Parser::new(), &fixture("h264_5994.h264"))
        .iter()
        .map(|frame| annexb(frame.payload.units()))
        .collect()
}

#[test]
fn access_units_land_on_the_exact_5994_grid() {
    let frames = parse(H264Parser::new(), &fixture("h264_5994.h264"));
    assert_eq!(frames.len(), 12);
    for (n, frame) in frames.iter().enumerate() {
        // Each from its index, so 1501.5-tick periods never drift.
        assert_eq!(
            frame.pts,
            FrameRate::FPS_59_94.frame_time(n as i64, Timescale::MPEG)
        );
        assert_eq!(frame.dts, None);
    }
    let steps: Vec<i64> = frames
        .windows(2)
        .map(|w| w[1].pts.since(w[0].pts))
        .collect();
    assert_eq!(&steps[..4], &[1_502, 1_501, 1_502, 1_501]);
    let keys: Vec<usize> = (0..frames.len()).filter(|&n| frames[n].is_key()).collect();
    assert_eq!(keys, [0, 6]);
}

#[test]
fn the_first_keyframe_carries_the_configuration() {
    let frames = parse(H264Parser::new(), &fixture("h264_5994.h264"));
    let config = frames[0].config.as_ref().expect("configured");
    assert_eq!((config.video.width, config.video.height), (176, 100));
    assert_eq!(config.video.frame_rate, Some(FrameRate::FPS_59_94));
    // avcC: Constrained Baseline at level 1.2, then the stream's own SPS.
    assert_eq!(&config.record[..6], &[1, 66, 0xC0, 12, 0xFF, 0xE1]);
    let sps = &frames[0].payload.units()[0];
    assert_eq!(&config.record[8..8 + sps.len()], &sps[..]);
    assert!(
        frames[1..].iter().all(|frame| frame.config.is_none()),
        "the second GOP repeats the same parameter sets"
    );
}

#[test]
fn any_chunking_yields_the_same_frames() {
    let stream = fixture("h264_5994.h264");
    let want = summary(&parse(H264Parser::new(), &stream));
    for size in [1, 7, 188, 1_000, 4_096] {
        let frames = parse_in(H264Parser::new(), &stream, size);
        assert_eq!(summary(&frames), want, "{size}-byte chunks");
    }
}

#[test]
fn whole_chunks_share_their_bytes() {
    let stream = fixture("h264_5994.h264");
    let range = stream.as_ptr_range();
    let frames = parse(H264Parser::new(), &stream);
    let units = frames.iter().flat_map(|frame| frame.payload.units());
    assert!(units.into_iter().all(|unit| range.contains(&unit.as_ptr())));
}

#[test]
fn pes_timestamps_stamp_the_access_unit_they_start() {
    let units = access_units();
    let mut parser = H264Parser::new();
    let mut frames = Vec::new();
    let mut n = 0;
    while n < units.len() {
        let mut data = units[n].to_vec();
        if n == 2 {
            // One PES carrying two access units: the second has no PTS.
            data.extend_from_slice(&units[3]);
        }
        let offset = n as i64 * 1_000;
        let chunk = Chunk::new(Bytes::from(data))
            .with_pts(at(900_000 + offset))
            .with_dts(at(898_000 + offset));
        parser.push(chunk, &mut frames);
        n += if n == 2 { 2 } else { 1 };
    }
    parser.flush(&mut frames);
    let times: Vec<(i64, i64)> = frames
        .iter()
        .map(|frame| (frame.pts.ticks(), frame.dts().ticks()))
        .collect();
    assert_eq!(times.len(), 12);
    assert_eq!(
        &times[..5],
        &[
            (900_000, 898_000),
            (901_000, 899_000),
            (902_000, 900_000),
            (903_502, 901_502), // one 59.94 frame after the third
            (904_000, 902_000),
        ]
    );
    assert_eq!(times[11], (911_000, 909_000));
}

#[test]
fn complete_chunks_emit_their_access_unit_at_once() {
    let mut parser = H264Parser::new();
    let mut frames = Vec::new();
    for (n, unit) in access_units().into_iter().enumerate() {
        parser.push(Chunk::new(unit).complete(), &mut frames);
        assert_eq!(frames.len(), n + 1);
    }
}

#[test]
fn chunk_flags_pass_to_the_frame_they_stamp() {
    let units = access_units();
    let mut parser = H264Parser::new();
    let mut frames = Vec::new();
    parser.push(Chunk::new(units[0].clone()).with_pts(at(0)), &mut frames);
    let damaged = Chunk::new(units[1].clone())
        .with_pts(at(1_502))
        .with_flags(FrameFlags::CORRUPT | FrameFlags::DISCONTINUITY);
    parser.push(damaged, &mut frames);
    parser.flush(&mut frames);
    assert_eq!(frames[0].flags, FrameFlags::KEY);
    assert_eq!(
        frames[1].flags,
        FrameFlags::CORRUPT | FrameFlags::DISCONTINUITY
    );
}

#[test]
fn a53_captions_decode_to_their_text() {
    let stream = fixture("h264_608_painton.h264");
    let frames = parse(H264Parser::new().extract(Extract::CAPTIONS), &stream);
    assert_eq!(frames.len(), 8);
    let captions: Vec<&CaptionData> =
        frames.iter().filter_map(|frame| frame.meta.get()).collect();
    assert_eq!(captions.len(), 8);
    assert_eq!(decode_608(captions), "Two");
    // The SEI stays in the bitstream.
    assert!(
        frames
            .iter()
            .all(|frame| frame.payload.units().iter().any(|u| u[0] == 0x06))
    );

    let plain = parse(H264Parser::new(), &stream);
    assert!(
        plain.iter().all(|frame| frame.meta.is_empty()),
        "not asked for"
    );
}
