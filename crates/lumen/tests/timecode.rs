//! SMPTE timecode, drop-frame counting included.

use lumen::time::FrameRate;
use lumen::timecode::{Counting, Timecode};

#[test]
fn drop_frame_timecode_skips_labels_not_frames() {
    let df = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    assert!(df.is_drop_frame());
    let label = |frame| Timecode::from_frame(frame, df).to_string();
    assert_eq!(label(1_799), "00:00:59;29");
    assert_eq!(label(1_800), "00:01:00;02", ";00 and ;01 do not exist");
    assert_eq!(
        label(17_982),
        "00:10:00;00",
        "every tenth minute keeps them"
    );
    assert_eq!(Timecode::from_label(0, 1, 0, 0, df), None);
    assert_eq!(Timecode::from_label(0, 1, 0, 1, df), None);
    assert_eq!(
        Timecode::from_label(1, 0, 0, 0, df).map(Timecode::frame),
        Some(107_892)
    );
    assert_eq!(
        Timecode::from_label(23, 59, 59, 29, df)
            .unwrap()
            .offset(1)
            .to_string(),
        "00:00:00;00",
        "wraps at midnight"
    );
    assert_eq!(
        Timecode::from_frame(0, df).offset(-1).to_string(),
        "23:59:59;29"
    );
}

#[test]
fn every_frame_of_a_day_round_trips_through_its_label() {
    let df30 = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    let df60 = Counting::for_rate(FrameRate::FPS_59_94).unwrap();
    for counting in [df30, df60] {
        for frame in 0..counting.frames_per_day() {
            let timecode = Timecode::from_frame(frame, counting);
            let (h, m, s, f) = timecode.label();
            assert_eq!(Timecode::from_label(h, m, s, f, counting), Some(timecode));
        }
    }
}

#[test]
fn drop_frame_exists_only_for_multiples_of_thirty() {
    assert!(Counting::new(30, true).is_some());
    assert!(Counting::new(60, true).is_some());
    assert!(Counting::new(25, true).is_none());
    assert!(Counting::new(24, true).is_none());
    assert!(Counting::new(0, false).is_none());

    // 23.976 counts non-drop at 24; 25 fps never drops.
    let film = Counting::for_rate(FrameRate::FPS_23_976).unwrap();
    assert_eq!((film.fps(), film.is_drop_frame()), (24, false));
    let pal = Counting::for_rate(FrameRate::FPS_25).unwrap();
    assert_eq!(Timecode::from_frame(90_000, pal).to_string(), "01:00:00:00");
}

#[test]
fn labels_out_of_range_are_rejected() {
    let pal = Counting::new(25, false).unwrap();
    assert!(Timecode::from_label(24, 0, 0, 0, pal).is_none());
    assert!(Timecode::from_label(0, 60, 0, 0, pal).is_none());
    assert!(Timecode::from_label(0, 0, 60, 0, pal).is_none());
    assert!(Timecode::from_label(0, 0, 0, 25, pal).is_none());
    let last = Timecode::from_label(23, 59, 59, 24, pal).unwrap();
    assert_eq!(last.to_string(), "23:59:59:24");
    assert_eq!(last.frame(), pal.frames_per_day() - 1);
    assert_eq!(last.counting(), pal);
}
