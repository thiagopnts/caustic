//! H.265 framing over encoder output: the exact 29.97 fps grid from the SPS
//! VUI, IRAP keyframes, discardable pictures, configurations, `time_code`
//! SEI, captions, and chunking.

#![cfg(feature = "lumen")]

mod common;

use bytes::Bytes;
use cleave::framing::{Extract, H265Parser};
use common::*;
use lumen::codec::H265;
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::CaptionData;
use lumen::time::{FrameRate, Timescale};
use lumen::timecode::Timecode;

fn summary(frames: &[Frame<H265>]) -> Vec<(i64, FrameFlags, Vec<Bytes>)> {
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

#[test]
fn access_units_land_on_the_exact_2997_grid() {
    let frames = parse(H265Parser::new(), &fixture("hevc_2997.h265"));
    assert_eq!(frames.len(), 12);
    for (n, frame) in frames.iter().enumerate() {
        assert_eq!(
            frame.pts,
            FrameRate::FPS_29_97.frame_time(n as i64, Timescale::MPEG)
        );
    }
    assert_eq!(frames[1].pts.ticks(), 3_003);
}

#[test]
fn irap_pictures_are_keys_and_trail_n_pictures_discardable() {
    let frames = parse(H265Parser::new(), &fixture("hevc_2997.h265"));
    let (key, none, discardable) =
        (FrameFlags::KEY, FrameFlags::NONE, FrameFlags::DISCARDABLE);
    let gop = [key, none, none, discardable, discardable, none];
    let flags: Vec<FrameFlags> = frames.iter().map(|frame| frame.flags).collect();
    assert_eq!(flags, [gop, gop].concat());
}

#[test]
fn the_first_keyframe_carries_the_configuration() {
    let frames = parse(H265Parser::new(), &fixture("hevc_2997.h265"));
    let config = frames[0].config.as_ref().expect("configured");
    assert_eq!((config.video.width, config.video.height), (160, 90));
    assert_eq!(
        config.video.frame_rate,
        Some(FrameRate::FPS_29_97),
        "from the SPS VUI"
    );
    // hvcC: Main profile at level 1 (30), then the VPS, SPS, and PPS arrays.
    assert_eq!(
        (config.record[0], config.record[1], config.record[12]),
        (1, 0x01, 30)
    );
    assert_eq!(config.record[22], 3);
    assert!(frames[1..].iter().all(|frame| frame.config.is_none()));
}

#[test]
fn the_sps_declares_its_reorder_depth() {
    let frames = parse(H265Parser::new(), &fixture("hevc_2997.h265"));
    let record = &frames[0].config.as_ref().expect("configured").record;
    let sps = cleave::config::hevc_parameter_sets(record)
        .and_then(|sets| {
            sets.into_iter()
                .find(|nal| cleave::h265::nal_type(nal[0]) == cleave::h265::NAL_SPS)
        })
        .and_then(cleave::h265::Sps::parse)
        .expect("an SPS");
    assert_eq!(sps.max_num_reorder_pics, Some(2));
}

#[test]
fn any_chunking_yields_the_same_frames() {
    let stream = fixture("hevc_2997.h265");
    let want = summary(&parse(H265Parser::new(), &stream));
    for size in [1, 5, 188, 2_000] {
        let frames = parse_in(H265Parser::new(), &stream, size);
        assert_eq!(summary(&frames), want, "{size}-byte chunks");
    }
}

/// A prefix SEI NAL unit with one `time_code` message.
fn time_code_sei(label: (u64, u64, u64, u64)) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.bits(1, 2); // num_clock_ts
    w.bits(1, 1); // clock_timestamp_flag
    w.bits(0, 1); // units_field_based_flag
    clock_timestamp(&mut w, label, true);
    w.bits(0, 5); // time_offset_length
    let payload = w.finish();
    let mut message = vec![136, payload.len() as u8];
    message.extend_from_slice(&payload);
    message.push(0x80);
    let mut nal = vec![39 << 1, 0x01];
    nal.extend_from_slice(&escape(&message));
    nal
}

#[test]
fn time_code_sei_becomes_drop_frame_timecode() {
    let stream = fixture("hevc_2997.h265");
    let frames = parse(H265Parser::new(), &stream);
    // Frame 1 gains a time_code SEI ahead of its slice.
    let mut units: Vec<Vec<Bytes>> = frames
        .iter()
        .map(|frame| frame.payload.units().to_vec())
        .collect();
    units[1].insert(0, Bytes::from(time_code_sei((10, 56, 34, 12))));
    let stream = annexb(&units.concat());

    let frames = parse(H265Parser::new().extract(Extract::TIMECODE), &stream);
    assert_eq!(frames.len(), 12);
    let timecode = frames[1].meta.get::<Timecode>().expect("timecode");
    assert_eq!(timecode.to_string(), "10:56:34;12");
    assert_eq!(timecode.counting().fps(), 30);
    assert!(frames[0].meta.is_empty() && frames[2].meta.is_empty());
}

#[test]
fn a53_captions_decode_to_their_text() {
    let frames = parse(
        H265Parser::new().extract(Extract::CAPTIONS),
        &fixture("h265_608_painton.h265"),
    );
    assert_eq!(frames.len(), 8);
    assert!(frames.iter().all(|frame| frame.is_key()));
    let captions = frames
        .iter()
        .filter_map(|frame| frame.meta.get::<CaptionData>());
    assert_eq!(decode_608(captions), "Two");
}
