//! 31-bit wrapping sequence-number arithmetic for SRT.
//!
//! SRT sequence numbers are unsigned 31-bit integers that wrap from
//! [`Number::MAX`] (`0x7FFF_FFFF`) back to `0`. Comparison uses a threshold of
//! `MAX/2` to determine ordering across the wrap boundary: if two numbers are
//! within [`Number::THRESHOLD`] of each other, the numerically smaller one is
//! considered "less than" the other; beyond that threshold, the relationship
//! inverts to account for wrapping.
//!
//! Because wrap-aware ordering is not a total order over the whole 31-bit
//! space (it is only locally consistent within a half-period window), this
//! type deliberately does **not** implement [`Ord`]. Use the explicit
//! [`Number::less_than`] / [`Number::distance`] family instead.

use core::fmt;

/// A 31-bit wrapping sequence number as defined by the SRT protocol.
///
/// The wrapped value always stays in `0..=MAX`; arithmetic methods preserve
/// that invariant.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Number(u32);

impl Number {
    /// 31-bit maximum (`2^31 - 1`).
    pub const MAX: Number = Number(0x7FFF_FFFF);

    /// `MAX / 2`, the threshold used for wrap-aware comparison.
    pub const THRESHOLD: Number = Number(0x3FFF_FFFF);

    /// Wraps a raw value into a sequence number.
    ///
    /// Values are expected to already lie in `0..=MAX`; this constructor does
    /// not mask, matching the reference implementation's `Number(uint32)`
    /// conversion.
    #[inline]
    pub const fn new(value: u32) -> Number {
        Number(value)
    }

    /// Returns the raw `u32` value of the sequence number.
    #[inline]
    pub const fn value(self) -> u32 {
        self.0
    }

    /// Returns the next sequence number, wrapping from [`MAX`](Self::MAX) to 0.
    #[inline]
    pub const fn inc(self) -> Number {
        if self.0 >= Number::MAX.0 {
            Number(0)
        } else {
            Number(self.0 + 1)
        }
    }

    /// Returns the previous sequence number, wrapping from 0 to
    /// [`MAX`](Self::MAX).
    #[inline]
    pub const fn dec(self) -> Number {
        if self.0 == 0 {
            Number::MAX
        } else {
            Number(self.0 - 1)
        }
    }

    /// Returns `self + n` with wrapping.
    #[inline]
    pub const fn add(self, n: u32) -> Number {
        let sum = self.0.wrapping_add(n);
        if sum > Number::MAX.0 {
            Number(sum - (Number::MAX.0 + 1))
        } else {
            Number(sum)
        }
    }

    /// Returns `self - n` with wrapping.
    #[inline]
    pub const fn sub(self, n: u32) -> Number {
        if self.0 >= n {
            Number(self.0 - n)
        } else {
            Number((Number::MAX.0 + 1) - (n - self.0))
        }
    }

    /// Returns the signed distance from `self` to `other`: positive if `other`
    /// is ahead of `self`, negative if `other` is behind. The magnitude is
    /// always `<= THRESHOLD`.
    pub const fn distance(self, other: Number) -> i32 {
        let (a, b) = (self.0, other.0);
        if a == b {
            return 0;
        }

        let d = b.abs_diff(a);

        if d <= Number::THRESHOLD.0 {
            // Within threshold: normal ordering.
            if b > a { d as i32 } else { -(d as i32) }
        } else {
            // Beyond threshold: wrapped ordering.
            let wrapped = (Number::MAX.0 - d + 1) as i32;
            if b > a {
                // `other` is numerically larger but logically behind (wrapped).
                -wrapped
            } else {
                // `self` is numerically larger but `other` is logically ahead.
                wrapped
            }
        }
    }

    /// Returns `true` if `self` is logically before `other` in wrap-aware
    /// ordering.
    pub const fn less_than(self, other: Number) -> bool {
        let (a, b) = (self.0, other.0);
        if a == b {
            return false;
        }

        let (d, a_less_numerically) = if a > b { (a - b, false) } else { (b - a, true) };

        if d <= Number::THRESHOLD.0 {
            a_less_numerically
        } else {
            !a_less_numerically
        }
    }

    /// Returns `true` if `self <= other` in wrap-aware ordering.
    #[inline]
    pub const fn less_than_or_equal(self, other: Number) -> bool {
        self.0 == other.0 || self.less_than(other)
    }

    /// Returns `true` if `self` is logically after `other` in wrap-aware
    /// ordering.
    #[inline]
    pub const fn greater_than(self, other: Number) -> bool {
        if self.0 == other.0 {
            false
        } else {
            !self.less_than(other)
        }
    }

    /// Returns `true` if `self >= other` in wrap-aware ordering.
    #[inline]
    pub const fn greater_than_or_equal(self, other: Number) -> bool {
        self.0 == other.0 || self.greater_than(other)
    }
}

impl From<u32> for Number {
    #[inline]
    fn from(value: u32) -> Number {
        Number(value)
    }
}

impl From<Number> for u32 {
    #[inline]
    fn from(n: Number) -> u32 {
        n.0
    }
}

impl fmt::Debug for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Number({})", self.0)
    }
}

impl fmt::Display for Number {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: Number = Number::MAX;
    const THRESHOLD: Number = Number::THRESHOLD;

    // Convenience for terse test tables.
    const fn n(v: u32) -> Number {
        Number::new(v)
    }

    #[test]
    fn inc() {
        let cases = [
            (n(0), n(1)),
            (n(1), n(2)),
            (n(100), n(101)),
            (MAX.sub(1), MAX),
            (MAX, n(0)), // wrap
        ];
        for (input, expected) in cases {
            assert_eq!(input.inc(), expected, "({input}).inc()");
        }
    }

    #[test]
    fn dec() {
        let cases = [
            (n(1), n(0)),
            (n(2), n(1)),
            (n(100), n(99)),
            (MAX, MAX.sub(1)),
            (n(0), MAX), // wrap
        ];
        for (input, expected) in cases {
            assert_eq!(input.dec(), expected, "({input}).dec()");
        }
    }

    #[test]
    fn add() {
        let cases = [
            (n(0), 0, n(0)),
            (n(0), 1, n(1)),
            (n(0), 100, n(100)),
            (MAX.sub(1), 1, MAX),
            (MAX, 1, n(0)),         // wrap
            (MAX.sub(5), 10, n(4)), // wrap across boundary
            (n(0), MAX.value(), MAX),
            (n(1), MAX.value(), n(0)), // 1 + MAX wraps to 0
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.add(b), expected, "({a}).add({b})");
        }
    }

    #[test]
    fn sub() {
        let cases = [
            (n(0), 0, n(0)),
            (n(1), 1, n(0)),
            (n(100), 50, n(50)),
            (n(0), 1, MAX),         // wrap
            (n(5), 10, MAX.sub(4)), // wrap across boundary
            (MAX, MAX.value(), n(0)),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.sub(b), expected, "({a}).sub({b})");
        }
    }

    #[test]
    fn distance() {
        let cases = [
            // Same value.
            (n(0), n(0), 0),
            (n(100), n(100), 0),
            (MAX, MAX, 0),
            // Normal ordering (no wrap).
            (n(0), n(1), 1),
            (n(0), n(100), 100),
            (n(100), n(200), 100),
            (n(1), n(0), -1),
            (n(200), n(100), -100),
            // Near threshold.
            (n(0), THRESHOLD, THRESHOLD.value() as i32),
            (THRESHOLD, n(0), -(THRESHOLD.value() as i32)),
            // Wrap-around: b just past the wrap from a's perspective.
            (MAX.sub(5), n(5), 11),
            (n(5), MAX.sub(5), -11),
            // Large wrap-around.
            (MAX, n(0), 1),
            (n(0), MAX, -1),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.distance(b), expected, "({a}).distance({b})");
        }
    }

    #[test]
    fn less_than() {
        let cases = [
            (n(0), n(0), false),
            (n(100), n(100), false),
            (n(0), n(1), true),
            (n(1), n(0), false),
            (n(100), n(200), true),
            (n(200), n(100), false),
            (MAX, n(0), true), // wrap: MAX is before 0
            (n(0), MAX, false),
            (MAX.sub(5), n(5), true),
            (n(5), MAX.sub(5), false),
            (n(0), THRESHOLD, true),
            (THRESHOLD, n(0), false),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.less_than(b), expected, "({a}).less_than({b})");
        }
    }

    #[test]
    fn less_than_or_equal() {
        let cases = [
            (n(0), n(0), true),
            (n(0), n(1), true),
            (n(1), n(0), false),
            (MAX, n(0), true),
            (n(0), MAX, false),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.less_than_or_equal(b), expected, "({a}).le({b})");
        }
    }

    #[test]
    fn greater_than() {
        let cases = [
            (n(0), n(0), false),
            (n(1), n(0), true),
            (n(0), n(1), false),
            (n(0), MAX, true), // 0 > MAX (MAX wraps before 0)
            (MAX, n(0), false),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.greater_than(b), expected, "({a}).gt({b})");
        }
    }

    #[test]
    fn inc_dec_roundtrip() {
        for v in [
            n(0),
            n(1),
            n(100),
            Number::new(MAX.value() / 2),
            MAX.sub(1),
            MAX,
        ] {
            assert_eq!(v.inc().dec(), v, "({v}).inc().dec()");
            assert_eq!(v.dec().inc(), v, "({v}).dec().inc()");
        }
    }

    #[test]
    fn add_sub_roundtrip() {
        let cases = [
            (n(0), 1u32),
            (n(0), 100),
            (MAX.sub(5), 10),
            (MAX, 1),
            (n(100), MAX.value()),
        ];
        for (start, off) in cases {
            assert_eq!(
                start.add(off).sub(off),
                start,
                "({start}).add({off}).sub({off})"
            );
        }
    }

    #[test]
    fn value() {
        assert_eq!(Number::new(42).value(), 42);
    }

    /// Deterministic samples of the 31-bit space and its wrapping boundaries.
    fn sample_pairs() -> impl Iterator<Item = (u32, u32)> {
        const POINTS: &[u32] = &[
            0,
            1,
            2,
            5,
            10,
            1000,
            2000,
            0x3FFF_FFFE,
            0x3FFF_FFFF,
            0x4000_0000,
            0x7FFF_FFFE,
            0x7FFF_FFFF,
        ];
        POINTS
            .iter()
            .flat_map(|&a| POINTS.iter().map(move |&b| (a, b)))
    }

    #[test]
    fn fuzz_distance_consistency() {
        for (a, b) in sample_pairs() {
            let na = Number::new(a & 0x7FFF_FFFF);
            let nb = Number::new(b & 0x7FFF_FFFF);

            let d = na.distance(nb);

            // If a < b, distance should be positive.
            if na.less_than(nb) && na != nb {
                assert!(d > 0, "less_than({na}, {nb}) but distance={d}");
            }
            // Distance from self is 0.
            assert_eq!(na.distance(na), 0, "distance({na}, {na})");
            // Antisymmetry.
            assert_eq!(nb.distance(na), -d, "distance antisymmetry for ({na},{nb})");
        }
    }

    #[test]
    fn fuzz_add_sub_roundtrip() {
        for (base, offset) in sample_pairs() {
            let base = base & 0x7FFF_FFFF;
            let offset = offset & 0x7FFF_FFFF;
            let nb = Number::new(base);
            assert_eq!(
                nb.add(offset).sub(offset),
                nb,
                "({nb}).add({offset}).sub({offset})"
            );
        }
    }

    // --- C++ SRT compatibility --------------------------------------------

    /// `CSeqNo::seqoff` — offset from `seq1` to `seq2` with 31-bit wrapping.
    fn seq_off(seq1: u32, seq2: u32) -> i64 {
        (seq2.wrapping_sub(seq1).wrapping_add(0x8000_0000) & 0x7FFF_FFFF) as i64
    }

    /// `CSeqNo::seqlen` — inclusive length from `seq1` to `seq2`.
    fn cpp_seq_len(seq1: u32, seq2: u32) -> i64 {
        seq_off(seq1, seq2) + 1
    }

    /// `CSeqNo::seqcmp(a, b) == a - b` (signed, within threshold) `== -a.distance(b)`.
    fn seqcmp(a: Number, b: Number) -> i32 {
        -a.distance(b)
    }

    #[test]
    fn cppcompat_constants() {
        assert_eq!(MAX.value(), 0x7FFF_FFFF);
        assert_eq!(THRESHOLD.value(), 0x3FFF_FFFF);
    }

    #[test]
    fn cppcompat_seqcmp() {
        assert_eq!(seqcmp(n(0x7FFF_FFFF), n(0x7FFF_FFFF)), 0);
        assert_eq!(seqcmp(n(128), n(1)), 127);
        assert_eq!(seqcmp(n(1), n(128)), -127);
    }

    #[test]
    fn cppcompat_inc_seq() {
        let cases = [
            (n(1), n(2)),
            (n(125), n(126)),
            (n(0x7FFF_FFFF), n(0)),
            (n(0x3FFF_FFFF), n(0x4000_0000)),
        ];
        for (input, expected) in cases {
            assert_eq!(input.inc(), expected);
        }
    }

    #[test]
    fn cppcompat_dec_seq() {
        let cases = [
            (n(1), n(0)),
            (n(125), n(124)),
            (n(0), n(0x7FFF_FFFF)),
            (n(0x4000_0000), n(0x3FFF_FFFF)),
        ];
        for (input, expected) in cases {
            assert_eq!(input.dec(), expected);
        }
    }

    #[test]
    fn cppcompat_inc_seq_offset() {
        let cases = [
            (n(1), 1, n(2)),
            (n(125), 1, n(126)),
            (n(0x7FFF_FFFF), 1, n(0)),
            (n(0x3FFF_FFFF), 1, n(0x4000_0000)),
            (n(0x3FFF_FFFF), 0x3FFF_FFFF, n(0x7FFF_FFFE)),
            (n(0x3FFF_FFFF), 0x4000_0000, n(0x7FFF_FFFF)),
            (n(0x3FFF_FFFF), 0x4000_0001, n(0x0000_0000)),
        ];
        for (input, off, expected) in cases {
            assert_eq!(input.add(off), expected);
        }
    }

    #[test]
    fn cppcompat_dec_seq_offset() {
        let cases = [
            (n(1), 1, n(0)),
            (n(125), 1, n(124)),
            (n(0), 1, n(0x7FFF_FFFF)),
            (n(0x4000_0000), 1, n(0x3FFF_FFFF)),
        ];
        for (input, off, expected) in cases {
            assert_eq!(input.sub(off), expected);
        }
    }

    #[test]
    fn cppcompat_flight_span() {
        let cases = [
            (n(125), n(124), 0), // all sent packets acknowledged
            (n(125), n(125), 1),
            (n(125), n(130), 6),
        ];
        for (lastack, curseq, span) in cases {
            let got = if curseq.less_than(lastack) {
                0
            } else {
                cpp_seq_len(lastack.value(), curseq.value())
            };
            assert_eq!(got, span, "flight_span({lastack}, {curseq})");
        }
    }

    #[test]
    fn cppcompat_seq_len() {
        assert_eq!(cpp_seq_len(125, 125), 1);
        assert_eq!(cpp_seq_len(125, 126), 2);
        assert_eq!(cpp_seq_len(0x7FFF_FFFF, 0), 2);
    }
}
