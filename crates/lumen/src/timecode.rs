//! SMPTE ST 12-1 timecode, including drop-frame counting.
//!
//! Drop-frame counting keeps 29.97 and 59.94 fps timecode close to wall time
//! by skipping *labels*, never frames: the first two (four at 59.94) frame
//! numbers of every minute, except every tenth minute.

use std::fmt;

use crate::time::FrameRate;

/// How a timecode counts: its nominal rate and whether it drops labels.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Counting {
    fps: u8,
    drop_frame: bool,
}

impl Counting {
    /// Counting at a nominal `fps`. Drop-frame counting only exists for
    /// multiples of 30 (29.97 and 59.94 fps material); `None` otherwise, or
    /// for zero.
    pub const fn new(fps: u8, drop_frame: bool) -> Option<Self> {
        if fps == 0 || (drop_frame && !fps.is_multiple_of(30)) {
            return None;
        }
        Some(Self { fps, drop_frame })
    }

    /// The conventional counting for `rate`: drop-frame for 29.97 and 59.94,
    /// non-drop otherwise (23.976 counts non-drop at 24).
    pub fn for_rate(rate: FrameRate) -> Option<Self> {
        let fps = u8::try_from(rate.nominal()).ok()?;
        Self::new(fps, rate.is_ntsc() && fps.is_multiple_of(30))
    }

    /// The nominal frames per second.
    pub const fn fps(self) -> u8 {
        self.fps
    }

    /// Whether labels are dropped.
    pub const fn is_drop_frame(self) -> bool {
        self.drop_frame
    }

    /// Frame labels skipped at the start of each minute not divisible by ten.
    const fn dropped(self) -> u32 {
        if self.drop_frame {
            self.fps as u32 / 15
        } else {
            0
        }
    }

    /// Frames in one 24-hour day of this counting.
    pub const fn frames_per_day(self) -> u32 {
        (self.fps as u32 * 600 - 9 * self.dropped()) * 6 * 24
    }
}

/// A SMPTE ST 12-1 time address.
///
/// Stored as the frame count since midnight, so a label that drop-frame
/// counting skips (00:01:00;00) cannot be represented, and arithmetic is
/// exact.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Timecode {
    frame: u32,
    counting: Counting,
}

impl Timecode {
    /// Frame `frame` since midnight, wrapping at 24 hours.
    pub fn from_frame(frame: u32, counting: Counting) -> Self {
        Self {
            frame: frame % counting.frames_per_day(),
            counting,
        }
    }

    /// The timecode labelled `hours:minutes:seconds:frames`; `None` when the
    /// label is out of range or skipped by drop-frame counting.
    pub fn from_label(
        hours: u8,
        minutes: u8,
        seconds: u8,
        frames: u8,
        counting: Counting,
    ) -> Option<Self> {
        let fps = u32::from(counting.fps);
        let [h, m, s, f] = [hours, minutes, seconds, frames].map(u32::from);
        if h >= 24 || m >= 60 || s >= 60 || f >= fps {
            return None;
        }
        let dropped = counting.dropped();
        if s == 0 && f < dropped && m % 10 != 0 {
            return None;
        }
        let minutes = 60 * h + m;
        let frame =
            (h * 3_600 + m * 60 + s) * fps + f - dropped * (minutes - minutes / 10);
        Some(Self { frame, counting })
    }

    /// The label: `(hours, minutes, seconds, frames)`.
    pub fn label(self) -> (u8, u8, u8, u8) {
        let fps = u32::from(self.counting.fps);
        let dropped = self.counting.dropped();
        let mut frame = self.frame;
        if dropped > 0 {
            let per_ten_minutes = fps * 600 - 9 * dropped;
            let per_minute = fps * 60 - dropped;
            let (tens, rest) = (frame / per_ten_minutes, frame % per_ten_minutes);
            frame += 9 * dropped * tens;
            if rest >= dropped {
                frame += dropped * ((rest - dropped) / per_minute);
            }
        }
        // Every part is below its modulus (24, 60, 60, fps), so it fits a u8.
        (
            (frame / (fps * 3_600)) as u8,
            (frame / (fps * 60) % 60) as u8,
            (frame / fps % 60) as u8,
            (frame % fps) as u8,
        )
    }

    /// Frames since midnight.
    pub const fn frame(self) -> u32 {
        self.frame
    }

    /// How this timecode counts.
    pub const fn counting(self) -> Counting {
        self.counting
    }

    /// The timecode `frames` later (earlier when negative), wrapping at
    /// midnight.
    pub fn offset(self, frames: i64) -> Self {
        let day = i64::from(self.counting.frames_per_day());
        Self {
            // `rem_euclid` keeps the value in 0..day, which fits a u32.
            frame: (i64::from(self.frame) + frames).rem_euclid(day) as u32,
            counting: self.counting,
        }
    }
}

impl fmt::Display for Timecode {
    /// `HH:MM:SS:FF`, or `HH:MM:SS;FF` for drop-frame.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (hours, minutes, seconds, frames) = self.label();
        let separator = if self.counting.drop_frame { ';' } else { ':' };
        write!(
            f,
            "{hours:02}:{minutes:02}:{seconds:02}{separator}{frames:02}"
        )
    }
}
