//! Rational media time: [`Timescale`], [`Timestamp`], [`FrameRate`], and the
//! wrap-around [`Unwrapper`].

use std::cmp::Ordering;
use std::num::NonZeroU32;
use std::time::Duration;

/// The tick rate of a media clock, in ticks per second.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Timescale(NonZeroU32);

impl Timescale {
    /// The 90 kHz MPEG system clock that PES timestamps count in.
    pub const MPEG: Self = Self::from_const(90_000);
    /// Microseconds.
    pub const MICROS: Self = Self::from_const(1_000_000);

    const fn from_const(hz: u32) -> Self {
        match NonZeroU32::new(hz) {
            Some(hz) => Self(hz),
            None => panic!("a timescale must be non-zero"),
        }
    }

    /// A timescale of `hz` ticks per second; `None` for zero.
    pub const fn new(hz: u32) -> Option<Self> {
        match NonZeroU32::new(hz) {
            Some(hz) => Some(Self(hz)),
            None => None,
        }
    }

    /// Ticks per second.
    pub const fn hz(self) -> u32 {
        self.0.get()
    }
}

/// An instant on a media timeline, in signed ticks of a [`Timescale`].
///
/// Comparisons are exact across timescales: one 90 kHz tick lies strictly
/// between 11 and 12 microseconds. Converting between timescales rounds only
/// when asked to, through [`rescale`](Self::rescale).
#[derive(Clone, Copy, Debug)]
pub struct Timestamp {
    ticks: i64,
    scale: Timescale,
}

impl Timestamp {
    /// `ticks` of `scale`.
    pub const fn new(ticks: i64, scale: Timescale) -> Self {
        Self { ticks, scale }
    }

    /// `duration` after zero, in `scale`, rounded to the nearest tick.
    pub fn from_duration(duration: Duration, scale: Timescale) -> Self {
        let nanos = i128::try_from(duration.as_nanos()).unwrap_or(i128::MAX / 2);
        let ticks = round_div(nanos * i128::from(scale.hz()), 1_000_000_000);
        Self::new(saturate(ticks), scale)
    }

    /// The raw tick count.
    pub const fn ticks(self) -> i64 {
        self.ticks
    }

    /// The timescale the ticks count in.
    pub const fn scale(self) -> Timescale {
        self.scale
    }

    /// This instant moved by `ticks` of its own timescale, saturating at the
    /// ends of the `i64` range.
    pub const fn add_ticks(self, ticks: i64) -> Self {
        Self {
            ticks: self.ticks.saturating_add(ticks),
            scale: self.scale,
        }
    }

    /// This instant in `scale`, rounded to the nearest tick (ties away from
    /// zero) and saturated to the `i64` range.
    pub fn rescale(self, scale: Timescale) -> Self {
        if scale == self.scale {
            return self;
        }
        let num = i128::from(self.ticks) * i128::from(scale.hz());
        let ticks = round_div(num, i128::from(self.scale.hz()));
        Self::new(saturate(ticks), scale)
    }

    /// The signed distance `self - earlier`, in ticks of `self`'s timescale.
    pub fn since(self, earlier: Self) -> i64 {
        self.ticks.saturating_sub(earlier.rescale(self.scale).ticks)
    }

    /// Nanoseconds since zero, rounded.
    pub fn as_nanos(self) -> i128 {
        round_div(
            i128::from(self.ticks) * 1_000_000_000,
            i128::from(self.scale.hz()),
        )
    }
}

impl Ord for Timestamp {
    fn cmp(&self, other: &Self) -> Ordering {
        let lhs = i128::from(self.ticks) * i128::from(other.scale.hz());
        let rhs = i128::from(other.ticks) * i128::from(self.scale.hz());
        lhs.cmp(&rhs)
    }
}

impl PartialOrd for Timestamp {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Timestamp {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Timestamp {}

/// A frame rate as an exact ratio, so NTSC-family rates such as 29.97
/// (30000/1001) never pass through a float.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FrameRate {
    num: NonZeroU32,
    den: NonZeroU32,
}

impl FrameRate {
    /// 23.976 fps (24000/1001).
    pub const FPS_23_976: Self = Self::from_const(24_000, 1_001);
    /// 24 fps.
    pub const FPS_24: Self = Self::from_const(24, 1);
    /// 25 fps.
    pub const FPS_25: Self = Self::from_const(25, 1);
    /// 29.97 fps (30000/1001).
    pub const FPS_29_97: Self = Self::from_const(30_000, 1_001);
    /// 30 fps.
    pub const FPS_30: Self = Self::from_const(30, 1);
    /// 50 fps.
    pub const FPS_50: Self = Self::from_const(50, 1);
    /// 59.94 fps (60000/1001).
    pub const FPS_59_94: Self = Self::from_const(60_000, 1_001);
    /// 60 fps.
    pub const FPS_60: Self = Self::from_const(60, 1);

    const STANDARD: [Self; 8] = [
        Self::FPS_23_976,
        Self::FPS_24,
        Self::FPS_25,
        Self::FPS_29_97,
        Self::FPS_30,
        Self::FPS_50,
        Self::FPS_59_94,
        Self::FPS_60,
    ];

    const fn from_const(num: u32, den: u32) -> Self {
        match Self::new(num, den) {
            Some(rate) => rate,
            None => panic!("a frame rate must be non-zero"),
        }
    }

    /// `num / den` frames per second, in lowest terms; `None` if either is
    /// zero.
    pub const fn new(num: u32, den: u32) -> Option<Self> {
        let divisor = gcd(num, den);
        if divisor == 0 {
            return None;
        }
        match (
            NonZeroU32::new(num / divisor),
            NonZeroU32::new(den / divisor),
        ) {
            (Some(num), Some(den)) => Some(Self { num, den }),
            _ => None,
        }
    }

    /// Frames, per [`den`](Self::den) seconds.
    pub const fn num(self) -> u32 {
        self.num.get()
    }

    /// Seconds, per [`num`](Self::num) frames.
    pub const fn den(self) -> u32 {
        self.den.get()
    }

    /// Whether this is an NTSC-family rate (n × 1000/1001): 23.976, 29.97,
    /// 59.94.
    pub const fn is_ntsc(self) -> bool {
        self.den.get() == 1_001
    }

    /// The whole-number rate timecode counts at: 30 for 29.97.
    pub const fn nominal(self) -> u32 {
        self.num.get().div_ceil(self.den.get())
    }

    /// When frame `n` of a grid starting at zero is presented, in `scale`,
    /// rounded to the nearest tick.
    ///
    /// Computed from `n` rather than by adding up durations, so rounding
    /// never accumulates: at 59.94 fps a frame lasts 1501.5 ticks of 90 kHz.
    pub fn frame_time(self, n: i64, scale: Timescale) -> Timestamp {
        let num = i128::from(n) * i128::from(scale.hz()) * i128::from(self.den());
        Timestamp::new(saturate(round_div(num, i128::from(self.num()))), scale)
    }

    /// The frame of a grid starting at zero presented closest to `time`.
    pub fn frame_at(self, time: Timestamp) -> i64 {
        let num = i128::from(time.ticks()) * i128::from(self.num());
        let den = i128::from(time.scale().hz()) * i128::from(self.den());
        saturate(round_div(num, den))
    }

    /// The rate as a float, for formats that store one, such as hang's
    /// catalog.
    pub fn as_f64(self) -> f64 {
        f64::from(self.num()) / f64::from(self.den())
    }

    /// The exact rate a float stands for: a standard rate within 0.01 fps
    /// (catalogs write 29.97 for 30000/1001), otherwise the float to a
    /// thousandth of a frame.
    pub fn from_f64(fps: f64) -> Option<Self> {
        if !fps.is_finite() || fps <= 0.0 || fps > 4_000_000.0 {
            return None;
        }
        if let Some(rate) = Self::STANDARD
            .into_iter()
            .find(|rate| (rate.as_f64() - fps).abs() < 0.01)
        {
            return Some(rate);
        }
        // In range: `fps` is positive and at most 4e6, so this is at most 4e9.
        Self::new((fps * 1_000.0).round() as u32, 1_000)
    }

    /// The rate of frames `ticks` of `scale` apart: a standard rate within
    /// half a percent, since a clock rounds NTSC intervals to whole ticks
    /// (59.94 fps alternates 1501 and 1502 ticks of 90 kHz), otherwise the
    /// measured rate to a thousandth of a frame. `None` for an interval that
    /// is not positive.
    pub fn from_interval(ticks: i64, scale: Timescale) -> Option<Self> {
        if ticks <= 0 {
            return None;
        }
        let fps = f64::from(scale.hz()) / ticks as f64;
        let off = |rate: &Self| (rate.as_f64() - fps).abs() / fps;
        match Self::STANDARD
            .into_iter()
            .min_by(|a, b| off(a).total_cmp(&off(b)))
        {
            Some(rate) if off(&rate) < 0.005 => Some(rate),
            _ => Self::from_f64(fps),
        }
    }
}

/// `num / den` rounded to the nearest integer, ties away from zero; `den > 0`.
fn round_div(num: i128, den: i128) -> i128 {
    (num + num.signum() * (den / 2)) / den
}

fn saturate(value: i128) -> i64 {
    i64::try_from(value).unwrap_or(if value < 0 { i64::MIN } else { i64::MAX })
}

const fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Extends a wrapping counter (the 33-bit PES clock, a 32-bit RTP timestamp)
/// into a continuous timeline, assuming consecutive samples are less than
/// half a wrap apart.
#[derive(Clone, Debug)]
pub struct Unwrapper {
    modulus: i64,
    last: Option<i64>,
}

impl Unwrapper {
    /// An unwrapper for the 33-bit PES clock.
    pub const fn pes() -> Self {
        Self {
            modulus: 1 << 33,
            last: None,
        }
    }

    /// An unwrapper for 32-bit RTP timestamps.
    pub const fn rtp() -> Self {
        Self {
            modulus: 1 << 32,
            last: None,
        }
    }

    /// An unwrapper for a counter `bits` wide; `None` outside 1 to 62.
    pub const fn new(bits: u32) -> Option<Self> {
        if bits < 1 || bits > 62 {
            return None;
        }
        Some(Self {
            modulus: 1 << bits,
            last: None,
        })
    }

    /// The continuous value of the next raw sample.
    pub fn extend(&mut self, raw: u64) -> i64 {
        // The mask keeps the value below 2^62, so it fits in an i64.
        let raw = (raw & (self.modulus as u64 - 1)) as i64;
        let Some(last) = self.last else {
            self.last = Some(raw);
            return raw;
        };
        let mut value = last - last.rem_euclid(self.modulus) + raw;
        let half = self.modulus / 2;
        if value - last > half {
            value -= self.modulus;
        } else if last - value > half {
            value += self.modulus;
        }
        self.last = Some(value);
        value
    }
}
