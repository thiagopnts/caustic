//! A real transport stream through `bdtss` and the parsers: H.264 High with
//! B-frames and AAC-LC, stamped from their PES headers.

#![cfg(feature = "lumen")]

mod common;

use bdtss::{DataKind, Demuxer, Pes, StreamType};
use cleave::framing::{AdtsParser, Chunk, H264Parser};
use common::*;
use lumen::stage::Stage;
use lumen::time::FrameRate;

fn chunk(pes: Pes) -> Chunk {
    let mut chunk = Chunk::new(pes.data);
    if let Some(pts) = pes.pts {
        chunk = chunk.with_pts(at(pts.0));
    }
    if let Some(dts) = pes.dts {
        chunk = chunk.with_dts(at(dts.0));
    }
    chunk
}

#[test]
fn pes_packets_become_timed_frames() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
    let file = std::fs::File::open(path).expect("open the clip");
    let (mut video_pid, mut audio_pid) = (None, None);
    let (mut video, mut audio) = (H264Parser::new(), AdtsParser::new());
    let (mut pictures, mut sounds, mut pes_times) = (Vec::new(), Vec::new(), Vec::new());
    for unit in Demuxer::new(file) {
        let unit = unit.expect("read the clip");
        match unit.kind {
            DataKind::Pmt(pmt) => {
                for es in &pmt.elementary_streams {
                    match es.stream_type {
                        StreamType::H264 => video_pid = Some(es.pid),
                        StreamType::AdtsAac => audio_pid = Some(es.pid),
                        _ => {}
                    }
                }
            }
            DataKind::Pes(pes) if Some(unit.pid) == video_pid => {
                let times = (pes.pts.map(|t| t.0), pes.dts.or(pes.pts).map(|t| t.0));
                pes_times.push(times);
                video.push(chunk(pes), &mut pictures);
            }
            DataKind::Pes(pes) if Some(unit.pid) == audio_pid => {
                audio.push(chunk(pes), &mut sounds)
            }
            _ => {}
        }
    }
    video.flush(&mut pictures);
    audio.flush(&mut sounds);

    // One access unit per PES, each stamped from its own header: B-frames
    // keep their reordered PTS and their DTS.
    assert_eq!(pictures.len(), 16);
    let times: Vec<_> = pictures
        .iter()
        .map(|frame| (Some(frame.pts.ticks()), Some(frame.dts().ticks())))
        .collect();
    assert_eq!(times, pes_times);
    assert_eq!(
        times[..2],
        [
            (Some(133_500), Some(126_000)),
            (Some(148_500), Some(129_750))
        ]
    );
    assert!(pictures[0].is_key());
    let config = pictures[0].config.as_ref().expect("configured");
    assert_eq!((config.video.width, config.video.height), (1920, 1080));
    assert_eq!(config.video.frame_rate, Some(FrameRate::FPS_24));
    assert_eq!(config.record[1], 100, "High profile");
    assert_eq!(
        &config.record[config.record.len() - 4..],
        &[0xFD, 0xF8, 0xF8, 0x00]
    );

    // AAC frames within a PES follow the first by 1024 samples at 48 kHz.
    assert_eq!(sounds.len(), 25);
    let pts: Vec<i64> = sounds.iter().map(|frame| frame.pts.ticks()).collect();
    let expected: Vec<i64> = (0..25).map(|n| 131_580 + n * 1_920).collect();
    assert_eq!(pts, expected);
    let config = sounds[0].config.as_ref().expect("configured");
    assert_eq!(
        &config.audio_specific_config[..],
        &[0x11, 0x90],
        "AAC-LC, 48 kHz, stereo"
    );
}
