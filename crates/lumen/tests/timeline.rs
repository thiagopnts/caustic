//! One timeline per broadcast: rebasing, discontinuities, reconnects, and
//! payload retiming.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, AnyFrame, H264, NalUnits, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

/// Runs `event` through `rebase` and returns the rebased decode time.
fn rebased(rebase: &mut Rebase, event: TrackEvent) -> i64 {
    let mut out = Vec::new();
    rebase.push(event, &mut out);
    match out.pop() {
        Some(TrackEvent::Frame(_, frame)) => frame.dts().ticks(),
        other => panic!("expected a frame, got {other:?}"),
    }
}

fn v(source: i64) -> TrackEvent {
    TrackEvent::frame(
        VIDEO,
        Frame::<H264>::new(ticks(source), NalUnits::default()),
    )
}

fn a(id: TrackId, source: i64) -> TrackEvent {
    TrackEvent::frame(id, Frame::<Aac>::new(ticks(source), Bytes::new()).key())
}

fn announce(rebase: &mut Rebase, info: TrackInfo) {
    rebase.push(TrackEvent::Added(info), &mut Vec::new());
}

#[test]
fn the_first_frame_lands_at_the_headroom_and_av_offsets_survive() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    announce(&mut rebase, h264_track(VIDEO));
    announce(&mut rebase, aac_track(AUDIO_1));
    // The source clock reads ten hours in. Video arrives first; audio's
    // first frame is 20 ms earlier.
    let ten_hours = 10 * 3_600 * 90_000;
    assert_eq!(
        rebased(&mut rebase, v(ten_hours)),
        90_000,
        "1 s of headroom"
    );
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, ten_hours - 1_800)), 88_200);
    assert_eq!(rebase.epochs(), 1);
}

#[test]
fn presentation_and_decode_times_shift_together() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    let frame =
        Frame::<H264>::new(ticks(906_000), NalUnits::default()).with_dts(ticks(900_000));
    let mut out = Vec::new();
    rebase.push(TrackEvent::frame(VIDEO, frame), &mut out);
    let Some(TrackEvent::Frame(_, frame)) = out.pop() else {
        panic!("expected a frame");
    };
    assert_eq!((frame.pts(), frame.dts()), (ticks(96_000), ticks(90_000)));
}

#[test]
fn discontinuities_splice_every_track_into_one_epoch() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    announce(&mut rebase, h264_track(VIDEO));
    announce(&mut rebase, aac_track(AUDIO_1));
    announce(
        &mut rebase,
        TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG),
    );
    assert_eq!(rebased(&mut rebase, v(1_800_000)), 90_000);
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 1_798_200)), 88_200);
    assert_eq!(rebased(&mut rebase, v(1_803_600)), 93_600);
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 1_800_120)), 90_120);

    // The encoder restarts its clock at 5 s. Video crosses first and lands
    // one frame (40 ms) after its previous frame.
    assert_eq!(rebased(&mut rebase, v(450_000)), 97_200);
    // Audio still in flight from before the restart keeps the old offset...
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 1_802_040)), 92_040);
    // ...and its first frame after the restart follows video into the new
    // epoch, 20 ms before it, as in the source.
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 448_200)), 95_400);
    assert_eq!(rebase.epochs(), 2);

    // A cue a second later is not a discontinuity: sparse tracks follow.
    let cue = Frame::<Scte35>::new(ticks(540_000), Bytes::new());
    assert_eq!(rebased(&mut rebase, TrackEvent::frame(CUES, cue)), 187_200);
    // A track announced after the restart joins the current epoch.
    announce(&mut rebase, aac_track(AUDIO_2));
    assert_eq!(rebased(&mut rebase, a(AUDIO_2, 450_000)), 97_200);

    // A reconnect flags its first frame, so even a plausible step splices.
    assert_eq!(rebased(&mut rebase, v(453_600)), 100_800);
    let reconnect = Frame::<H264>::new(ticks(633_600), NalUnits::default())
        .with_flags(FrameFlags::DISCONTINUITY);
    assert_eq!(
        rebased(&mut rebase, TrackEvent::frame(VIDEO, reconnect)),
        104_400
    );
    assert_eq!(rebase.epochs(), 3);
}

#[test]
fn forward_leaps_beyond_the_maximum_step_splice_too() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    assert_eq!(rebased(&mut rebase, v(0)), 90_000);
    assert_eq!(rebased(&mut rebase, v(3_600)), 93_600);
    // Four seconds of loss is a gap: real time passed, so it stays.
    assert_eq!(rebased(&mut rebase, v(3_600 + 360_000)), 453_600);
    // Ten seconds forward is a jump. It is spliced one frame on, not one gap
    // on: the gap does not count as the frame duration.
    assert_eq!(rebased(&mut rebase, v(363_600 + 900_000)), 457_200);
    assert_eq!(rebase.epochs(), 2);
}

#[test]
fn a_returning_track_rejoins_the_current_epoch() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    assert_eq!(rebased(&mut rebase, v(900_000)), 90_000);
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 900_000)), 90_000);
    rebase.push(TrackEvent::Removed(AUDIO_1), &mut Vec::new());
    assert_eq!(rebased(&mut rebase, v(903_600)), 93_600);

    // A later PMT brings the audio PID back ten seconds on, on the program
    // clock. It rejoins as a new lane, not as a discontinuity of its old one.
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 1_800_000)), 990_000);
    assert_eq!(rebase.epochs(), 1);
}

#[test]
fn retimers_move_payload_times_with_their_frames() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    // The hook stamps the shift it saw into the payload, in its timescale.
    let mut rebase =
        Rebase::new(RebaseConfig::default()).retime::<Scte35>(move |cue, shift| {
            counted.fetch_add(1, Ordering::Relaxed);
            let stamp = format!("{}@{}", shift.ticks(), shift.scale().hz());
            cue.payload = Bytes::from(stamp);
        });
    announce(&mut rebase, h264_track(VIDEO));
    announce(
        &mut rebase,
        TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG),
    );
    let ten_hours = 10 * 3_600 * 90_000;
    assert_eq!(rebased(&mut rebase, v(ten_hours)), 90_000);

    let mut cue = |time: Timestamp| {
        let mut out = Vec::new();
        rebase.push(
            TrackEvent::frame(CUES, Frame::<Scte35>::new(time, Bytes::new())),
            &mut out,
        );
        match out.pop() {
            Some(TrackEvent::Frame(_, AnyFrame::Scte35(cue))) => cue,
            other => panic!("expected a cue, got {other:?}"),
        }
    };
    let shifted = cue(ticks(ten_hours + 9_000));
    assert_eq!(shifted.pts, ticks(99_000));
    assert_eq!(shifted.payload, format!("{}@90000", 90_000 - ten_hours));
    // A cue on another clock rate gets the shift in its own timescale.
    let micros = Timestamp::new(ten_hours / 9 * 100, Timescale::MICROS);
    let shifted = cue(micros);
    assert_eq!(shifted.pts, ticks(90_000));
    assert_eq!(
        shifted.payload,
        format!("{}@1000000", (90_000 - ten_hours) / 9 * 100)
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    assert!(format!("{rebase:?}").contains("Retimer(\"Scte35\")"));
}

#[test]
fn retimers_skip_frames_that_stay_in_place() {
    let calls = Arc::new(AtomicUsize::new(0));
    let counted = calls.clone();
    let mut rebase =
        Rebase::new(RebaseConfig::default()).retime::<Scte35>(move |_, _| {
            counted.fetch_add(1, Ordering::Relaxed);
        });
    // A source already starting at the headroom needs no shift.
    assert_eq!(rebased(&mut rebase, v(90_000)), 90_000);
    let cue = Frame::<Scte35>::new(ticks(99_000), Bytes::from_static(b"cue"));
    assert_eq!(rebased(&mut rebase, TrackEvent::frame(CUES, cue)), 99_000);
    assert_eq!(calls.load(Ordering::Relaxed), 0);
}

#[test]
fn a_break_splices_the_timeline_at_its_first_frame_whatever_the_track() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    announce(&mut rebase, h264_track(VIDEO));
    announce(&mut rebase, aac_track(AUDIO_1));
    announce(
        &mut rebase,
        TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG),
    );
    // A break before any frame has nothing to splice.
    let mut out = Vec::new();
    rebase.push(TrackEvent::Discontinuity, &mut out);
    assert!(matches!(out[..], [TrackEvent::Discontinuity]), "passed on");
    assert_eq!(rebased(&mut rebase, v(900_000)), 90_000);
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 901_800)), 91_800);
    assert_eq!(rebased(&mut rebase, v(903_600)), 93_600);
    assert_eq!(rebase.epochs(), 1);

    // The source reconnects with its clock back at zero. Its first frame,
    // a cue, opens the epoch where the media ends, a video frame after the
    // latest, and a track the old session did not have joins it.
    rebase.push(TrackEvent::Discontinuity, &mut Vec::new());
    let cue = Frame::<Scte35>::new(ticks(0), Bytes::new());
    assert_eq!(rebased(&mut rebase, TrackEvent::frame(CUES, cue)), 97_200);
    announce(&mut rebase, aac_track(AUDIO_2));
    assert_eq!(rebased(&mut rebase, a(AUDIO_2, 0)), 97_200);
    assert_eq!(rebase.epochs(), 2);
    // The old tracks join it with their next frames, flagged or not, and
    // the timeline goes on.
    assert_eq!(rebased(&mut rebase, v(3_600)), 100_800);
    assert_eq!(rebased(&mut rebase, a(AUDIO_1, 1_800)), 99_000);
    assert_eq!(rebased(&mut rebase, v(7_200)), 104_400);
    assert_eq!(rebase.epochs(), 2);
}

/// A video frame decoded at `dts` and presented at `pts`.
fn reordered(dts: i64, pts: i64) -> TrackEvent {
    let mut frame = Frame::<H264>::new(ticks(pts), NalUnits::default());
    frame.dts = Some(ticks(dts));
    TrackEvent::frame(VIDEO, frame)
}

/// Runs `event` through `rebase` and returns the rebased decode and
/// presentation times.
fn rebased_both(rebase: &mut Rebase, event: TrackEvent) -> (i64, i64) {
    let mut out = Vec::new();
    rebase.push(event, &mut out);
    match out.pop() {
        Some(TrackEvent::Frame(_, frame)) => (frame.dts().ticks(), frame.pts().ticks()),
        other => panic!("expected a frame, got {other:?}"),
    }
}

#[test]
fn a_break_resumes_after_the_latest_picture_of_reordered_video() {
    let mut rebase = Rebase::new(RebaseConfig::default());
    announce(&mut rebase, h264_track(VIDEO));
    // The old session's last picture is not its last decoded one: the
    // frame decoded second is presented last.
    assert_eq!(
        rebased_both(&mut rebase, reordered(0, 7_200)),
        (90_000, 97_200)
    );
    assert_eq!(
        rebased_both(&mut rebase, reordered(3_600, 14_400)),
        (93_600, 104_400)
    );
    assert_eq!(
        rebased_both(&mut rebase, reordered(7_200, 10_800)),
        (97_200, 100_800)
    );
    // The new session reorders less. Decoding a frame after the old one's
    // last decode would present its first picture with the old one's last;
    // it waits a frame past that picture instead.
    rebase.push(TrackEvent::Discontinuity, &mut Vec::new());
    assert_eq!(
        rebased_both(&mut rebase, reordered(0, 3_600)),
        (104_400, 108_000)
    );
    assert_eq!(
        rebased_both(&mut rebase, reordered(3_600, 7_200)),
        (108_000, 111_600)
    );
}
