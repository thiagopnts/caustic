//! Type-safe time abstractions for SRT.
//!
//! SRT uses microsecond-precision time. On the wire, timestamps are 32-bit
//! unsigned integers that wrap every ~71.6 minutes (`2^32` microseconds). This
//! module provides:
//!
//! - [`Microseconds`] — a signed microsecond duration.
//! - [`Timestamp`] — an absolute point in time (microseconds since an
//!   arbitrary epoch, typically connection start), with helpers for the SRT
//!   32-bit wire format and its wrap-around.
//! - [`Clock`] — a trait abstracting the source of time so the protocol core
//!   can be driven deterministically in tests via [`MockClock`].

use core::cell::Cell;
use core::time::Duration;
use std::time::Instant;

/// A duration in microseconds.
///
/// Signed so that differences between [`Timestamp`]s (which may go negative)
/// are representable.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Microseconds(pub i64);

impl Microseconds {
    /// One millisecond.
    pub const MILLISECOND: Microseconds = Microseconds(1_000);
    /// One second.
    pub const SECOND: Microseconds = Microseconds(1_000 * Self::MILLISECOND.0);
    /// One minute.
    pub const MINUTE: Microseconds = Microseconds(60 * Self::SECOND.0);

    /// Returns the raw microsecond count.
    #[inline]
    pub const fn get(self) -> i64 {
        self.0
    }

    /// Converts to a [`std::time::Duration`].
    ///
    /// Negative durations clamp to zero because [`Duration`] is unsigned.
    #[inline]
    pub const fn to_duration(self) -> Duration {
        if self.0 < 0 {
            Duration::from_micros(0)
        } else {
            Duration::from_micros(self.0 as u64)
        }
    }

    /// Converts a [`std::time::Duration`] to microseconds (saturating).
    #[inline]
    pub fn from_duration(d: Duration) -> Microseconds {
        Microseconds(d.as_micros().min(i64::MAX as u128) as i64)
    }

    /// Returns the absolute value.
    #[inline]
    pub const fn abs(self) -> Microseconds {
        Microseconds(self.0.abs())
    }
}

impl core::ops::Add for Microseconds {
    type Output = Microseconds;
    #[inline]
    fn add(self, rhs: Microseconds) -> Microseconds {
        Microseconds(self.0 + rhs.0)
    }
}

impl core::ops::Sub for Microseconds {
    type Output = Microseconds;
    #[inline]
    fn sub(self, rhs: Microseconds) -> Microseconds {
        Microseconds(self.0 - rhs.0)
    }
}

impl core::ops::Neg for Microseconds {
    type Output = Microseconds;
    #[inline]
    fn neg(self) -> Microseconds {
        Microseconds(-self.0)
    }
}

/// An absolute point in time in microseconds since an arbitrary epoch
/// (typically connection start).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default, Debug)]
pub struct Timestamp(pub i64);

/// `2^32` microseconds — the wrap period for 32-bit SRT wire timestamps.
const SRT_TIMESTAMP_WRAP_PERIOD: Microseconds = Microseconds(1 << 32);

impl Timestamp {
    /// Returns the raw microsecond count since the epoch.
    #[inline]
    pub const fn get(self) -> i64 {
        self.0
    }

    /// Returns `self + d`.
    #[inline]
    pub const fn add(self, d: Microseconds) -> Timestamp {
        Timestamp(self.0 + d.0)
    }

    /// Returns the duration between `self` and `other` (`self - other`).
    #[inline]
    pub const fn sub(self, other: Timestamp) -> Microseconds {
        Microseconds(self.0 - other.0)
    }

    /// Reports whether `self` is before `other`.
    #[inline]
    pub const fn before(self, other: Timestamp) -> bool {
        self.0 < other.0
    }

    /// Reports whether `self` is after `other`.
    #[inline]
    pub const fn after(self, other: Timestamp) -> bool {
        self.0 > other.0
    }

    /// Reports whether this is the zero timestamp.
    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }

    /// Returns the lower 32 bits of the timestamp, as used by the SRT wire
    /// format. SRT timestamps wrap every ~71.6 minutes.
    #[inline]
    pub const fn srt_timestamp(self) -> u32 {
        self.0 as u32
    }

    /// Reconstructs a full [`Timestamp`] from a 32-bit SRT wire timestamp and a
    /// reference timestamp, picking the interpretation closest to the reference
    /// (handling wrap-around).
    pub const fn from_srt_timestamp(srt_ts: u32, reference: Timestamp) -> Timestamp {
        let ref_low = reference.0 as u32;

        // Base = high bits of the reference.
        let base = reference.0 - ref_low as i64;

        // Candidate in the same epoch as the reference.
        let candidate = Timestamp(base + srt_ts as i64);

        let diff = candidate.sub(reference).0;
        let period = SRT_TIMESTAMP_WRAP_PERIOD.0;
        if diff > period / 2 {
            // srt_ts is probably from the previous epoch.
            Timestamp(base - period + srt_ts as i64)
        } else if diff < -period / 2 {
            // srt_ts is probably from the next epoch.
            Timestamp(base + period + srt_ts as i64)
        } else {
            candidate
        }
    }
}

/// Returns the wrap period for 32-bit SRT timestamps (`2^32` microseconds).
#[inline]
pub const fn srt_timestamp_wrap_period() -> Microseconds {
    SRT_TIMESTAMP_WRAP_PERIOD
}

/// Provides the current time.
///
/// Use [`RealClock`] in production and [`MockClock`] in tests.
pub trait Clock {
    /// Returns the current time.
    fn now(&self) -> Timestamp;
}

/// A clock based on the system monotonic clock.
///
/// The epoch is fixed at construction; all timestamps are relative to it.
#[derive(Debug, Clone)]
pub struct RealClock {
    epoch: Instant,
}

impl RealClock {
    /// Returns a clock whose epoch is the moment of creation.
    pub fn new() -> RealClock {
        RealClock {
            epoch: Instant::now(),
        }
    }
}

impl Default for RealClock {
    fn default() -> RealClock {
        RealClock::new()
    }
}

impl Clock for RealClock {
    fn now(&self) -> Timestamp {
        Timestamp(self.epoch.elapsed().as_micros() as i64)
    }
}

/// A clock for testing that advances only when told to.
///
/// Uses interior mutability so it can be shared (e.g. behind an
/// [`std::rc::Rc`]) while still being advanced; it is intentionally not
/// `Sync`.
#[derive(Debug, Default)]
pub struct MockClock {
    now: Cell<Timestamp>,
}

impl MockClock {
    /// Returns a mock clock starting at time 0.
    pub fn new() -> MockClock {
        MockClock {
            now: Cell::new(Timestamp(0)),
        }
    }

    /// Sets the clock to `t`.
    pub fn set(&self, t: Timestamp) {
        self.now.set(t);
    }

    /// Moves the clock forward by `d`.
    pub fn advance(&self, d: Microseconds) {
        self.now.set(self.now.get().add(d));
    }
}

impl Clock for MockClock {
    fn now(&self) -> Timestamp {
        self.now.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn microseconds_duration() {
        assert_eq!(
            Microseconds(1_500_000).to_duration(),
            Duration::from_millis(1500)
        );
    }

    #[test]
    fn microseconds_from_duration() {
        assert_eq!(
            Microseconds::from_duration(Duration::from_secs(2)),
            Microseconds::SECOND + Microseconds::SECOND
        );
    }

    #[test]
    fn microseconds_abs() {
        assert_eq!(Microseconds(-100).abs(), Microseconds(100));
        assert_eq!(Microseconds(100).abs(), Microseconds(100));
        assert_eq!(Microseconds(0).abs(), Microseconds(0));
    }

    #[test]
    fn microseconds_constants() {
        assert_eq!(Microseconds::MILLISECOND, Microseconds(1_000));
        assert_eq!(Microseconds::SECOND, Microseconds(1_000_000));
        assert_eq!(Microseconds::MINUTE, Microseconds(60_000_000));
    }

    #[test]
    fn timestamp_add_sub() {
        let ts = Timestamp(1_000_000);
        let ts2 = ts.add(Microseconds(500_000));
        assert_eq!(ts2, Timestamp(1_500_000));
        assert_eq!(ts2.sub(ts), Microseconds(500_000));
    }

    #[test]
    fn timestamp_comparison() {
        let a = Timestamp(100);
        let b = Timestamp(200);
        assert!(a.before(b));
        assert!(b.after(a));
        assert!(!a.after(b));
    }

    #[test]
    fn timestamp_is_zero() {
        assert!(Timestamp(0).is_zero());
        assert!(!Timestamp(1).is_zero());
    }

    #[test]
    fn srt_timestamp_lower_32_bits() {
        let ts = Timestamp(0x1_FFFF_FFFF); // 33 bits set
        assert_eq!(ts.srt_timestamp(), 0xFFFF_FFFF);
    }

    #[test]
    fn srt_timestamp_wrap_period_value() {
        assert_eq!(srt_timestamp_wrap_period(), Microseconds(1 << 32));
    }

    #[test]
    fn from_srt_timestamp() {
        let period = SRT_TIMESTAMP_WRAP_PERIOD.0;
        let cases = [
            (
                "same epoch, no wrap",
                1000u32,
                Timestamp(500),
                Timestamp(1000),
            ),
            (
                "same epoch, before reference",
                500,
                Timestamp(1000),
                Timestamp(500),
            ),
            (
                "second epoch, no wrap",
                1000,
                Timestamp(period + 500),
                Timestamp(period + 1000),
            ),
            (
                "wrap forward",
                100,
                Timestamp(period - 100),
                Timestamp(period + 100),
            ),
            (
                "wrap backward",
                0xFFFF_FF00,
                Timestamp(period + 100),
                Timestamp(0xFFFF_FF00),
            ),
        ];
        for (name, srt_ts, reference, expected) in cases {
            assert_eq!(
                Timestamp::from_srt_timestamp(srt_ts, reference),
                expected,
                "{name}"
            );
        }
    }

    #[test]
    fn mock_clock() {
        let c = MockClock::new();
        assert_eq!(c.now(), Timestamp(0));

        c.advance(Microseconds(1000));
        assert_eq!(c.now(), Timestamp(1000));

        c.set(Timestamp(5000));
        assert_eq!(c.now(), Timestamp(5000));

        c.advance(Microseconds::SECOND);
        assert_eq!(c.now(), Timestamp(5000).add(Microseconds::SECOND));
    }

    #[test]
    fn real_clock() {
        let c = RealClock::new();
        let t1 = c.now();
        std::thread::sleep(Duration::from_millis(1));
        let t2 = c.now();
        assert!(t2.after(t1), "RealClock should advance with time");
        assert!(
            t2.sub(t1) >= Microseconds(1000),
            "expected >= 1000us, got {:?}",
            t2.sub(t1)
        );
    }
}
