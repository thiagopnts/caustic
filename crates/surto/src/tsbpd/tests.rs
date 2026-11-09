//! Tests for the TSBPD timer.

use super::*;
use crate::clock::{Microseconds, Timestamp};

const MS: i64 = Microseconds::MILLISECOND.0;

fn ms(n: i64) -> Microseconds {
    Microseconds(n * MS)
}

#[test]
fn delivery_time_basic() {
    let timer = Timer::new(ms(120), Timestamp(1_000_000));
    // 1.0s + 0.5s + 0.12s = 1.62s
    assert_eq!(timer.delivery_time(500_000), Timestamp(1_620_000));
}

#[test]
fn is_ready() {
    let timer = Timer::new(ms(100), Timestamp(0));
    let pkt = 1_000_000; // 1.0s; delivery = 1.1s
    assert!(!timer.is_ready(pkt, Timestamp(1_000_000)));
    assert!(timer.is_ready(pkt, Timestamp(1_100_001)));
    assert!(timer.is_ready(pkt, Timestamp(1_200_000)));
}

#[test]
fn timestamp_wrap() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    let pre = 0xFFFF_FFF0u32;
    timer.update_wrap(pre);
    let post = 100u32;
    timer.update_wrap(post);

    let delivery_pre = timer.delivery_time(pre);
    let delivery_post = timer.delivery_time(post);
    assert!(delivery_post > delivery_pre);

    let diff = delivery_post.sub(delivery_pre);
    let expected = Microseconds((0xFFFF_FFFFu32 - pre + post + 1) as i64);
    assert!((diff.0 - expected.0).abs() <= 10);
}

#[test]
fn no_spurious_wrap() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.update_wrap(1000);
    timer.update_wrap(2000);
    timer.update_wrap(3000);
    assert_eq!(timer.delivery_time(3000), Timestamp(3000 + 100 * MS));
}

#[test]
fn wrap_state_machine_exit() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.update_wrap(0xFFFF_FFF0);
    timer.update_wrap(100);
    let d1 = timer.delivery_time(100);
    timer.update_wrap(35_000_000); // 35s -> exit
    let d2 = timer.delivery_time(35_000_000);
    assert!(d2 > d1);
    let expected = Timestamp((1i64 << 32) + 35_000_000 + 100 * MS);
    assert_eq!(d2, expected);
}

#[test]
fn drift_correction() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = (i * 10000) as u32;
        let recv = Timestamp(i * 10000 + 50);
        timer.on_ack(pkt, recv, Some(100_000)); // constant RTT -> delta 0
    }
    assert_eq!(timer.drift_offset(), Microseconds(50));
    assert_eq!(
        timer.delivery_time(1_000_000),
        Timestamp(1_000_000 + 100 * MS + 50)
    );
}

#[test]
fn drift_correction_average() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    // 950 samples drift 100, 50 samples drift 200 -> avg 105.
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = (i * 10000) as u32;
        let d = if i % 20 == 0 { 200 } else { 100 };
        timer.on_ack(pkt, Timestamp(i * 10000 + d), None);
    }
    assert_eq!(timer.drift_offset(), Microseconds(105));
}

#[test]
fn drift_rtt_delta_compensation() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = (i * 10000) as u32;
        let (rtt, raw_drift) = if i == 0 {
            (100_000, 50)
        } else {
            (200_000, 50_050)
        };
        timer.on_ack(pkt, Timestamp(i * 10000 + raw_drift), Some(rtt));
    }
    assert_eq!(timer.drift_offset(), Microseconds(50));
}

#[test]
fn drift_overdrift() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = (i * 10000) as u32;
        timer.on_ack(pkt, Timestamp(i * 10000 + 10_000), None);
    }
    assert_eq!(timer.drift_offset(), Microseconds(5000));
    // Time base absorbed 5ms.
    assert_eq!(timer.internal_time_base().time_base, Timestamp(5000));
}

#[test]
fn set_time_base() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.set_time_base(Timestamp(5_000_000));
    assert_eq!(
        timer.delivery_time(1000),
        Timestamp(5_000_000 + 1000 + 100_000)
    );
}

#[test]
fn set_delay() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.set_delay(ms(200));
    assert_eq!(timer.delivery_time(0), Timestamp(200_000));
}

#[test]
fn drift_tracer_disabled() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.set_drift_enabled(false);
    for i in 0..DRIFT_MAX_SAMPLES + 100 {
        let pkt = (i * 10000) as u32;
        timer.on_ack(pkt, Timestamp(i * 10000 + 5000), Some(100_000));
    }
    assert_eq!(timer.drift_offset(), Microseconds(0));
    assert_eq!(
        timer.delivery_time(1_000_000),
        Timestamp(1_000_000 + 100 * MS)
    );
}

#[test]
fn drift_tracer_reenabled() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.set_drift_enabled(false);
    for i in 0..500 {
        let pkt = (i * 10000) as u32;
        timer.on_ack(pkt, Timestamp(i * 10000 + 5000), None);
    }
    timer.set_drift_enabled(true);
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = ((500 + i) * 10000) as u32;
        timer.on_ack(pkt, Timestamp((500 + i) * 10000 + 50), None);
    }
    assert_eq!(timer.drift_offset(), Microseconds(50));
}

#[test]
fn delay_getter() {
    let mut timer = Timer::new(ms(150), Timestamp(0));
    assert_eq!(timer.delay(), ms(150));
    timer.set_delay(ms(300));
    assert_eq!(timer.delay(), ms(300));
}

#[test]
fn internal_time_base() {
    let mut timer = Timer::new(ms(100), Timestamp(5_000_000));
    let tb = timer.internal_time_base();
    assert_eq!(tb.time_base, Timestamp(5_000_000));
    assert!(!tb.wrap_period);
    assert_eq!(tb.drift, Microseconds(0));

    timer.update_wrap(0xFFFF_FFF0);
    assert!(timer.internal_time_base().wrap_period);

    let mut timer2 = Timer::new(ms(100), Timestamp(0));
    for i in 0..DRIFT_MAX_SAMPLES {
        let pkt = (i * 10000) as u32;
        timer2.on_ack(pkt, Timestamp(i * 10000 + 200), None);
    }
    assert_eq!(timer2.internal_time_base().drift, Microseconds(200));
}

#[test]
fn apply_group_drift() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    let tb = GroupTimeBase {
        time_base: Timestamp(10_000_000),
        wrap_period: true,
        drift: Microseconds(500),
    };
    timer.apply_group_drift(tb);
    assert_eq!(timer.internal_time_base(), tb);

    let delivery = timer.delivery_time(100);
    let expected =
        Timestamp(10_000_000).add(Microseconds((1 << 32) + 100 + 100 * MS + 500));
    assert_eq!(delivery, expected);
}

#[test]
fn apply_group_time() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.apply_group_time(
        GroupTimeBase {
            time_base: Timestamp(20_000_000),
            wrap_period: false,
            drift: Microseconds(300),
        },
        ms(250),
    );
    let tb = timer.internal_time_base();
    assert_eq!(tb.time_base, Timestamp(20_000_000));
    assert!(!tb.wrap_period);
    assert_eq!(tb.drift, Microseconds(300));
    assert_eq!(timer.delay(), ms(250));

    let expected = Timestamp(20_000_000).add(Microseconds(1000 + 250 * MS + 300));
    assert_eq!(timer.delivery_time(1000), expected);
}

#[test]
fn apply_group_time_with_wrap() {
    let mut timer = Timer::new(ms(100), Timestamp(0));
    timer.apply_group_time(
        GroupTimeBase {
            time_base: Timestamp(1_000_000),
            wrap_period: true,
            drift: Microseconds(50),
        },
        ms(120),
    );

    let d1 = timer.delivery_time(100);
    let expected =
        Timestamp(1_000_000).add(Microseconds((1 << 32) + 100 + 120 * MS + 50));
    assert_eq!(d1, expected);

    // Large timestamp (> 60s) gets no carryover.
    let d2 = timer.delivery_time(500_000_000);
    let expected2 = Timestamp(1_000_000).add(Microseconds(500_000_000 + 120 * MS + 50));
    assert_eq!(d2, expected2);
}
