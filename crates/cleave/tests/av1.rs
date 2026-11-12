//! AV1 framing over encoder output: temporal units, key frames, the av1C
//! configuration, metadata OBUs, and chunking.

#![cfg(feature = "lumen")]

mod common;

use bytes::Bytes;
use cleave::av1;
use cleave::framing::{Av1Parser, Chunk, Extract};
use common::*;
use lumen::codec::Av1;
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::CaptionData;
use lumen::stage::Stage;
use lumen::time::FrameRate;
use lumen::timecode::Timecode;

fn summary(frames: &[Frame<Av1>]) -> Vec<(i64, FrameFlags, Bytes)> {
    frames
        .iter()
        .map(|frame| (frame.pts.ticks(), frame.flags, frame.payload.clone()))
        .collect()
}

/// The fixture's temporal units, each with its temporal delimiter.
fn temporal_units() -> Vec<Vec<u8>> {
    let stream = fixture("av1_25.obu");
    let mut units: Vec<Vec<u8>> = Vec::new();
    for obu in av1::obus(&stream) {
        if obu.obu_type == av1::OBU_TEMPORAL_DELIMITER {
            units.push(Vec::new());
        }
        units.last_mut().unwrap().extend_from_slice(obu.bytes);
    }
    units
}

#[test]
fn temporal_units_become_frames() {
    let frames = parse(
        Av1Parser::new().with_frame_rate(FrameRate::FPS_25),
        &fixture("av1_25.obu"),
    );
    assert_eq!(frames.len(), 6);
    let pts: Vec<i64> = frames.iter().map(|frame| frame.pts.ticks()).collect();
    assert_eq!(pts, [0, 3_600, 7_200, 10_800, 14_400, 18_000]);
    let keys: Vec<usize> = (0..frames.len()).filter(|&n| frames[n].is_key()).collect();
    assert_eq!(keys, [0, 3]);
    for frame in &frames {
        let types: Vec<u8> = av1::obus(&frame.payload).map(|obu| obu.obu_type).collect();
        assert!(!types.contains(&av1::OBU_TEMPORAL_DELIMITER), "{types:?}");
        assert_eq!(types.last(), Some(&av1::OBU_FRAME));
    }
}

#[test]
fn the_sequence_header_configures_the_track() {
    let frames = parse(Av1Parser::new(), &fixture("av1_25.obu"));
    let config = frames[0].config.as_ref().expect("configured");
    assert_eq!((config.video.width, config.video.height), (160, 90));
    assert_eq!(
        config.video.frame_rate, None,
        "libaom wrote no timing information"
    );
    // av1C: Main profile, level 2.0, 8-bit 4:2:0, then the sequence header.
    assert_eq!(&config.record[..4], &[0x81, 0x00, 0x0C, 0x00]);
    let sequence_header = av1::obus(&frames[0].payload).next().unwrap();
    assert_eq!(sequence_header.obu_type, av1::OBU_SEQUENCE_HEADER);
    assert_eq!(&config.record[4..], sequence_header.bytes);
    assert!(
        frames[1..].iter().all(|frame| frame.config.is_none()),
        "the repeated sequence header is unchanged"
    );
}

#[test]
fn any_chunking_yields_the_same_frames() {
    let stream = fixture("av1_25.obu");
    let want = summary(&parse(Av1Parser::new(), &stream));
    for size in [1, 3, 100, 700] {
        let frames = parse_in(Av1Parser::new(), &stream, size);
        assert_eq!(summary(&frames), want, "{size}-byte chunks");
    }
}

#[test]
fn whole_temporal_units_stay_shared() {
    let stream = fixture("av1_25.obu");
    let range = stream.as_ptr_range();
    let frames = parse(Av1Parser::new(), &stream);
    assert!(
        frames
            .iter()
            .all(|frame| range.contains(&frame.payload.as_ptr()))
    );
}

#[test]
fn complete_chunks_emit_their_temporal_unit_at_once() {
    let mut parser = Av1Parser::new();
    let mut frames = Vec::new();
    for (n, unit) in temporal_units().into_iter().enumerate() {
        parser.push(
            Chunk::new(Bytes::from(unit))
                .with_pts(at(n as i64 * 3_000))
                .complete(),
            &mut frames,
        );
        assert_eq!(frames.len(), n + 1);
        assert_eq!(frames[n].pts.ticks(), n as i64 * 3_000);
    }
}

/// A metadata OBU of `metadata_type` with a byte-aligned payload.
fn metadata_obu(metadata_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut body = vec![metadata_type];
    body.extend_from_slice(payload);
    body.push(0x80); // trailing_bits
    let mut obu = vec![(av1::OBU_METADATA << 3) | 0x02, body.len() as u8];
    obu.extend_from_slice(&body);
    obu
}

#[test]
fn metadata_obus_carry_timecode_and_captions() {
    let mut w = BitWriter::default();
    clock_timestamp(&mut w, (1, 2, 3, 4), false);
    w.bits(0, 5); // time_offset_length
    let timecode = metadata_obu(av1::METADATA_TIMECODE as u8, &w.finish());
    let captions =
        metadata_obu(av1::METADATA_ITUT_T35 as u8, &a53(&[[0xFC, 0x94, 0x2C]]));

    let mut units = temporal_units();
    let delimiter = 2; // the temporal delimiter OBU's two bytes
    units[1].splice(
        delimiter..delimiter,
        timecode.iter().chain(&captions).copied(),
    );
    let stream = Bytes::from(units.concat());

    let frames = parse(Av1Parser::new().extract(Extract::ALL), &stream);
    assert_eq!(frames.len(), 6);
    let timecode = frames[1].meta.get::<Timecode>().expect("timecode");
    assert_eq!(timecode.to_string(), "01:02:03:04");
    assert_eq!(timecode.counting().fps(), 25, "the fallback rate");
    let cc = frames[1].meta.get::<CaptionData>().expect("captions");
    assert_eq!(&cc.cc_data[..], &[0xFC, 0x94, 0x2C]);
    assert!(
        stream.as_ptr_range().contains(&cc.cc_data.as_ptr()),
        "shared with the OBU"
    );
    // The metadata OBUs stay in the payload.
    let types: Vec<u8> = av1::obus(&frames[1].payload)
        .map(|obu| obu.obu_type)
        .collect();
    assert_eq!(
        types,
        [av1::OBU_METADATA, av1::OBU_METADATA, av1::OBU_FRAME]
    );
}
