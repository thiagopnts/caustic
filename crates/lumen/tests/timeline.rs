//! One timeline per broadcast: rebasing, discontinuities, and reconnects.

mod common;

use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, H264, NalUnits, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Stage;
use lumen::time::Timescale;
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
