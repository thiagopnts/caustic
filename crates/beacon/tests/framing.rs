//! Cues through lumen's rebase stage: after rebasing, every splice lands on
//! the rebased time of the frame it pointed at, across discontinuities, the
//! 33-bit wrap, and timescales.

#![cfg(feature = "lumen")]

mod common;

use beacon::framing::{retime, splice_time};
use beacon::{SpliceCommand, SpliceInfoSection, SpliceTime};
use bytes::Bytes;
use common::*;
use lumen::codec::{AnyFrame, H264, NalUnits, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

const VIDEO: TrackId = TrackId(0x100);
const CUES: TrackId = TrackId(0x1F0);
/// One frame at 25 fps, in 90 kHz ticks.
const FRAME: i64 = 3_600;

fn ticks(ticks: i64) -> Timestamp {
    Timestamp::new(ticks, Timescale::MPEG)
}

fn rebase() -> Rebase {
    let mut rebase = Rebase::new(RebaseConfig::default()).retime::<Scte35>(retime);
    for info in [
        TrackInfo::declared::<H264>(VIDEO, Timescale::MPEG),
        TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG),
    ] {
        rebase.push(TrackEvent::Added(info), &mut Vec::new());
    }
    rebase
}

/// Runs one frame through `rebase`.
fn rebased(rebase: &mut Rebase, track: TrackId, frame: AnyFrame) -> AnyFrame {
    let mut out = Vec::new();
    rebase.push(TrackEvent::Frame(track, frame), &mut out);
    match out.pop() {
        Some(TrackEvent::Frame(_, frame)) => frame,
        other => panic!("expected a frame, got {other:?}"),
    }
}

/// A video frame at `source` on the program clock, after rebasing.
fn picture(rebase: &mut Rebase, source: i64) -> Timestamp {
    let frame = Frame::<H264>::new(ticks(source), NalUnits::default());
    rebased(rebase, VIDEO, AnyFrame::H264(frame)).pts()
}

/// A `time_signal` cue arriving at `arrival`, for a splice at `pts_time`,
/// after rebasing.
fn cue(rebase: &mut Rebase, arrival: Timestamp, pts_time: u64) -> Frame<Scte35> {
    let section = SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(pts_time)),
        ..Default::default()
    };
    let frame = Frame::<Scte35>::new(arrival, Bytes::from(section.encode().unwrap()));
    match rebased(rebase, CUES, AnyFrame::Scte35(frame)) {
        AnyFrame::Scte35(cue) => cue,
        other => panic!("expected a cue, got {other:?}"),
    }
}

/// Where a rebased cue splices.
fn splice(cue: &Frame<Scte35>) -> Timestamp {
    let section = SpliceInfoSection::decode(&cue.payload).expect("a valid section");
    splice_time(&section, cue.pts).expect("a splice time")
}

#[test]
fn a_splice_lands_on_its_frame_after_rebasing() {
    let mut rebase = rebase();
    let start = 10 * 3_600 * 90_000; // ten hours into the program clock
    let source: Vec<i64> = (0..100).map(|n| start + n * FRAME).collect();
    let mut rebased = Vec::new();
    let mut cues = Vec::new();
    for (n, &pts) in source.iter().enumerate() {
        rebased.push(picture(&mut rebase, pts));
        if n == 10 {
            // Two seconds ahead of frame 60.
            cues.push(cue(&mut rebase, ticks(pts), source[60] as u64));
        }
    }
    assert_eq!(rebased[0], ticks(90_000));
    let [cue] = &cues[..] else { unreachable!() };
    assert_eq!(cue.pts, rebased[10]);
    assert_eq!(splice(cue), rebased[60]);
    let section = SpliceInfoSection::decode(&cue.payload).unwrap();
    assert_eq!(
        section.pts_adjustment,
        (90_000 - start).rem_euclid(1 << 33) as u64
    );
    assert!(!cue.flags.contains(FrameFlags::CORRUPT));
}

#[test]
fn cues_after_a_clock_restart_follow_the_new_epoch() {
    let mut rebase = rebase();
    for n in 0..50 {
        picture(&mut rebase, 900_000 + n * FRAME);
    }
    // The encoder restarts its clock at 2 s, and video splices one frame on.
    let restart = 180_000;
    let first = picture(&mut rebase, restart);
    assert_eq!(rebase.epochs(), 2);
    let cue = cue(
        &mut rebase,
        ticks(restart + FRAME),
        (restart + 25 * FRAME) as u64,
    );
    let target = (1..30)
        .map(|n| picture(&mut rebase, restart + n * FRAME))
        .nth(24)
        .unwrap();
    assert_eq!(splice(&cue), target);
    assert_eq!(target.since(first), 25 * FRAME);
}

#[test]
fn splices_across_the_33_bit_wrap_land_on_unwrapped_frames() {
    let mut rebase = rebase();
    // The demuxer unwraps PTS, so the timeline runs past 2^33 while the
    // section's pts_time wraps back to near zero.
    let modulus = 1_i64 << 33;
    let start = modulus - 50 * FRAME;
    let target_source = start + 80 * FRAME;
    let mut rebased = Vec::new();
    let mut cues = Vec::new();
    for n in 0..100 {
        let pts = start + n * FRAME;
        rebased.push(picture(&mut rebase, pts));
        if n == 40 {
            let wrapped = (target_source % modulus) as u64;
            assert!(wrapped < 31 * FRAME as u64);
            cues.push(cue(&mut rebase, ticks(pts), wrapped));
        }
    }
    assert_eq!(splice(&cues[0]), rebased[80]);
}

#[test]
fn shifts_in_other_timescales_round_to_the_90_khz_clock() {
    // A cue track on a microsecond clock, as a MoQ source might carry.
    let mut rebase = Rebase::new(RebaseConfig::default()).retime::<Scte35>(retime);
    let arrival = Timestamp::new(36_000_000_000, Timescale::MICROS); // 10 h
    let cue = cue(&mut rebase, arrival, 36_000 * 90_000 + 4 * 90_000);
    assert_eq!(cue.pts, ticks(90_000));
    assert_eq!(splice(&cue), ticks(5 * 90_000));
}

#[test]
fn a_cue_that_fails_its_crc_is_flagged_and_left_alone() {
    let mut rebase = rebase();
    picture(&mut rebase, 900_000);
    let mut damaged = SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(1_000_000)),
        ..Default::default()
    }
    .encode()
    .unwrap();
    damaged[16] ^= 0x40;
    let frame = Frame::<Scte35>::new(ticks(903_600), Bytes::from(damaged.clone()));
    let AnyFrame::Scte35(cue) = rebased(&mut rebase, CUES, AnyFrame::Scte35(frame))
    else {
        panic!("expected the cue");
    };
    assert_eq!(cue.pts, ticks(93_600), "the frame itself still moves");
    assert_eq!(cue.payload, damaged);
    assert!(cue.flags.contains(FrameFlags::CORRUPT));
}

#[test]
fn the_hook_works_on_frames_directly() {
    let section = SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
        ..Default::default()
    };
    let payload = Bytes::from(section.encode().unwrap());
    let mut cue = Frame::<Scte35>::new(ticks(0), payload.clone());
    // A shift that rounds to no ticks changes nothing.
    retime(&mut cue, Timestamp::new(5, Timescale::MICROS));
    assert_eq!(cue.payload, payload);
    retime(&mut cue, ticks(-450_000));
    assert_eq!(splice(&cue), ticks(450_000));
    assert!(crc_ok(&cue.payload));
}

#[test]
fn commands_without_a_splice_time_have_none_on_the_timeline() {
    let null = SpliceInfoSection::default();
    assert_eq!(splice_time(&null, ticks(90_000)), None);
}
