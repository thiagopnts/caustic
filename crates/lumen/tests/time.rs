//! Exact media time: timestamps, frame rates, and wrapping clocks.

use std::time::Duration;

use lumen::codec::AudioParams;
use lumen::time::{FrameRate, Timescale, Timestamp, Unwrapper};

#[test]
fn timestamps_compare_exactly_across_timescales() {
    let one_second_mpeg = Timestamp::new(90_000, Timescale::MPEG);
    let one_second_micros = Timestamp::new(1_000_000, Timescale::MICROS);
    assert_eq!(one_second_mpeg, one_second_micros);

    // One 90 kHz tick is 11.1 µs: not representable in microseconds, so the
    // comparison must not round.
    let tick = Timestamp::new(1, Timescale::MPEG);
    assert!(tick > Timestamp::new(11, Timescale::MICROS));
    assert!(tick < Timestamp::new(12, Timescale::MICROS));
    assert_eq!(tick.rescale(Timescale::MICROS).ticks(), 11);

    let audio = Timescale::new(48_000).unwrap();
    assert_eq!(
        Timestamp::new(1024, audio).rescale(Timescale::MPEG).ticks(),
        1920
    );
}

#[test]
fn rescaling_rounds_ties_away_from_zero_and_saturates() {
    let halves = Timescale::new(2).unwrap();
    let seconds = Timescale::new(1).unwrap();
    assert_eq!(Timestamp::new(1, halves).rescale(seconds).ticks(), 1);
    assert_eq!(Timestamp::new(-1, halves).rescale(seconds).ticks(), -1);
    assert_eq!(
        Timestamp::new(-1, Timescale::MPEG)
            .rescale(Timescale::MICROS)
            .ticks(),
        -11
    );

    let far = Timestamp::new(i64::MAX, seconds);
    assert_eq!(far.rescale(Timescale::MICROS).ticks(), i64::MAX);
    assert_eq!(far.add_ticks(1).ticks(), i64::MAX);
    assert_eq!(
        Timestamp::new(i64::MIN, seconds).add_ticks(-1).ticks(),
        i64::MIN
    );
}

#[test]
fn durations_convert_both_ways() {
    let half = Timestamp::from_duration(Duration::from_millis(500), Timescale::MPEG);
    assert_eq!(half.ticks(), 45_000);
    assert_eq!(half.as_nanos(), 500_000_000);
    assert_eq!(Timestamp::new(1, Timescale::MPEG).as_nanos(), 11_111);
    let earlier = Timestamp::new(1_000, Timescale::MICROS);
    assert_eq!(half.since(earlier), 44_910);
}

#[test]
fn ntsc_frame_rates_stay_exact() {
    let rate = FrameRate::FPS_59_94;
    let mpeg = Timescale::MPEG;
    let steps: Vec<i64> = (1..=4)
        .map(|n| rate.frame_time(n, mpeg).since(rate.frame_time(n - 1, mpeg)))
        .collect();
    assert_eq!(
        steps,
        [1_502, 1_501, 1_502, 1_501],
        "1501.5 ticks per frame"
    );

    // 60,000 frames last exactly 1,001 seconds...
    let end = rate.frame_time(60_000, mpeg);
    assert_eq!(end, Timestamp::new(1_001 * 90_000, mpeg));
    assert_eq!(rate.frame_at(end), 60_000);
    // ...where adding up a rounded duration drifts by a third of a second.
    let drift = 60_000 * rate.frame_time(1, mpeg).ticks() - end.ticks();
    assert_eq!(drift, 30_000);

    assert!(rate.is_ntsc());
    assert_eq!(rate.nominal(), 60);
    assert_eq!((rate.num(), rate.den()), (60_000, 1_001));
    assert!(!FrameRate::FPS_25.is_ntsc());
}

#[test]
fn frame_rates_are_kept_in_lowest_terms() {
    assert_eq!(FrameRate::new(120_000, 2_002), Some(FrameRate::FPS_59_94));
    assert_eq!(FrameRate::new(50, 2), Some(FrameRate::FPS_25));
    assert_eq!(FrameRate::new(0, 1), None);
    assert_eq!(FrameRate::new(30, 0), None);
    assert_eq!(Timescale::new(0), None);
}

#[test]
fn catalog_floats_snap_back_to_exact_rates() {
    assert_eq!(FrameRate::from_f64(29.97), Some(FrameRate::FPS_29_97));
    assert_eq!(
        FrameRate::from_f64(30_000.0 / 1_001.0),
        Some(FrameRate::FPS_29_97)
    );
    assert_eq!(FrameRate::from_f64(23.976), Some(FrameRate::FPS_23_976));
    assert_eq!(FrameRate::from_f64(30.0), Some(FrameRate::FPS_30));
    assert_eq!(FrameRate::from_f64(12.5), FrameRate::new(25, 2));
    for nonsense in [0.0, -25.0, f64::NAN, f64::INFINITY] {
        assert_eq!(FrameRate::from_f64(nonsense), None, "{nonsense}");
    }
    assert!((FrameRate::FPS_29_97.as_f64() - 29.970_03).abs() < 1e-5);
}

#[test]
fn frame_intervals_give_the_rate_they_were_stamped_at() {
    let at = |ticks| FrameRate::from_interval(ticks, Timescale::MPEG);
    assert_eq!(at(3_003), Some(FrameRate::FPS_29_97));
    assert_eq!(at(3_600), Some(FrameRate::FPS_25));
    assert_eq!(at(1_500), Some(FrameRate::FPS_60));
    // 59.94 fps is 1501.5 ticks, rounded either way, and 23.976 is 3753.75.
    assert_eq!(at(1_501), Some(FrameRate::FPS_59_94));
    assert_eq!(at(1_502), Some(FrameRate::FPS_59_94));
    assert_eq!(at(3_754), Some(FrameRate::FPS_23_976));
    // Not a standard rate: as measured.
    assert_eq!(at(2_000), FrameRate::new(45, 1));
    let millis = Timescale::new(1_000).expect("a timescale");
    assert_eq!(
        FrameRate::from_interval(40, millis),
        Some(FrameRate::FPS_25)
    );
    assert_eq!(at(0), None);
    assert_eq!(at(-3_003), None);
}

#[test]
fn unwrappers_extend_wrapping_clocks() {
    let wrap = 1_u64 << 33;
    let mut pes = Unwrapper::pes();
    assert_eq!(pes.extend(wrap - 3_000), (wrap - 3_000) as i64);
    assert_eq!(pes.extend(500), wrap as i64 + 500);
    // A late frame from before the wrap stays before it.
    assert_eq!(pes.extend(wrap - 1_000), (wrap - 1_000) as i64);

    // Backwards across zero on a 32-bit RTP clock.
    let mut rtp = Unwrapper::rtp();
    assert_eq!(rtp.extend(10), 10);
    assert_eq!(rtp.extend(u64::from(u32::MAX) - 9), -10);

    assert!(Unwrapper::new(0).is_none());
    assert!(Unwrapper::new(63).is_none());
    assert!(Unwrapper::new(62).is_some());
}

#[test]
fn audio_frame_times_come_from_sample_counts() {
    let params = AudioParams {
        sample_rate: 44_100,
        channels: 2,
        frame_samples: Some(1_024),
    };
    let mpeg = Timescale::MPEG;
    // 1024 samples at 44.1 kHz last 2089.8 ticks of 90 kHz...
    let steps: Vec<i64> = (1..=5)
        .map(|n| {
            let (this, previous) =
                (params.frame_time(n, mpeg), params.frame_time(n - 1, mpeg));
            this.unwrap().since(previous.unwrap())
        })
        .collect();
    assert_eq!(steps, [2_090, 2_090, 2_089, 2_090, 2_090]);
    // ...yet 44,100 frames land on exactly 1,024 seconds.
    let end = params.frame_time(44_100, mpeg).unwrap();
    assert_eq!(end, Timestamp::new(1_024 * 90_000, mpeg));

    let native = Timescale::new(44_100).unwrap();
    assert_eq!(
        params.frame_time(1, native).map(Timestamp::ticks),
        Some(1_024)
    );
    assert_eq!(
        params
            .sample_time(441, Timescale::MICROS)
            .map(Timestamp::ticks),
        Some(10_000)
    );
    let variable = AudioParams {
        frame_samples: None,
        ..params
    };
    assert_eq!(variable.frame_time(1, mpeg), None);
    let silent = AudioParams {
        sample_rate: 0,
        ..params
    };
    assert_eq!(silent.sample_time(1, mpeg), None);
}
