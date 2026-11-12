//! The parsers as `lumen` stages: elementary-stream bytes in, typed frames
//! out.
//!
//! Each parser is an [`Inline`](lumen::stage::Inline) stage from [`Chunk`]s,
//! such as PES payloads or reads from a file, to frames:
//!
//! | Parser | Input | Each frame |
//! |---|---|---|
//! | [`H264Parser`] | H.264 Annex B | one access unit, without AUD and filler NAL units |
//! | [`H265Parser`] | H.265 Annex B | one access unit, without AUD and filler NAL units |
//! | [`Av1Parser`] | AV1 low-overhead OBUs | one temporal unit, without temporal delimiter and padding OBUs |
//! | [`AdtsParser`] | AAC in ADTS | one raw access unit, without its ADTS header |
//!
//! All four share these rules:
//!
//! - **Timing.** A chunk's timestamps belong to the first frame that begins
//!   in it, as a PES packet's belong to the first access unit it starts.
//!   Every other frame is placed after the previous one: one frame period
//!   later, from the stream's frame rate, or exactly as many samples later
//!   for audio. Placement counts from the last stamped frame, so rounding
//!   never accumulates. A stream without any timestamps starts at zero on the
//!   90 kHz clock.
//! - **Flags.** `KEY` marks an IDR or IRAP picture, an H.264 I slice with a
//!   recovery point SEI, an AV1 key frame once a sequence header is known,
//!   and every audio frame. `DISCARDABLE` marks pictures nothing references.
//!   A chunk's `DISCONTINUITY` passes to the frame its timestamps go to,
//!   and its `CORRUPT` to every frame that begins in it.
//! - **Configuration.** `frame.config` carries a configuration on the first
//!   keyframe that has one, and again when the parameter sets, the sequence
//!   header, or the ADTS format change.
//! - **Metadata**, on request through [`Extract`]: SEI and AV1 timecode
//!   become [`Timecode`](lumen::timecode::Timecode), and A/53 captions from
//!   SEI or AV1 ITU-T T.35 metadata become
//!   [`CaptionData`](lumen::meta::CaptionData). The bitstream keeps them
//!   too.
//! - **Zero copy.** Payloads are slices of the chunks. Only a unit that spans
//!   chunks is copied, once.
//!
//! ```
//! use bytes::Bytes;
//! use cleave::framing::{Chunk, H264Parser};
//! use lumen::stage::Stage;
//! use lumen::time::{FrameRate, Timestamp, Timescale};
//!
//! let stream = Bytes::from_static(include_bytes!("../../testdata/h264_5994.h264"));
//! let mut parser = H264Parser::new();
//! let mut frames = Vec::new();
//! parser.push(Chunk::new(stream), &mut frames);
//! parser.flush(&mut frames);
//!
//! assert_eq!(frames.len(), 12);
//! let video = frames[0].config.as_ref().unwrap().video;
//! assert_eq!((video.width, video.height), (176, 100));
//! assert_eq!(video.frame_rate, Some(FrameRate::FPS_59_94));
//! // Without timestamps, frames sit on the 59.94 fps grid: 1501.5 ticks apart.
//! assert_eq!(frames[3].pts, Timestamp::new(4_505, Timescale::MPEG));
//! assert!(frames[0].is_key() && frames[6].is_key());
//! ```

mod adts;
mod av1;
mod nal;

use std::ops::{BitOr, BitOrAssign};

use bytes::{Bytes, BytesMut};
use lumen::frame::FrameFlags;
use lumen::meta::{CaptionData, Metadata};
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::timecode::{Counting, Timecode};

use crate::sei::ClockTimestamp;

pub use adts::AdtsParser;
pub use av1::Av1Parser;
pub use nal::{H264Parser, H265Parser};

/// A piece of an elementary stream: a PES payload, or a read from a file.
#[derive(Clone, Debug)]
pub struct Chunk {
    /// The stream bytes.
    pub data: Bytes,
    /// The presentation timestamp of the first frame that begins here.
    pub pts: Option<Timestamp>,
    /// The decode timestamp of that frame, when it differs from `pts`.
    pub dts: Option<Timestamp>,
    /// `DISCONTINUITY` passes to the frame `pts` goes to, and `CORRUPT` to
    /// every frame that begins in the chunk; other flags are the parser's to
    /// set.
    pub flags: FrameFlags,
    /// Whether the data ends where a frame ends, as a PES packet does when the
    /// next one starts with an access unit. The parser then emits the frame
    /// at once instead of waiting for the next one to begin.
    pub complete: bool,
}

impl Chunk {
    /// A chunk of `data` without timestamps.
    pub fn new(data: Bytes) -> Self {
        Self {
            data,
            pts: None,
            dts: None,
            flags: FrameFlags::NONE,
            complete: false,
        }
    }

    /// Sets the presentation timestamp.
    pub fn with_pts(mut self, pts: Timestamp) -> Self {
        self.pts = Some(pts);
        self
    }

    /// Sets the decode timestamp.
    pub fn with_dts(mut self, dts: Timestamp) -> Self {
        self.dts = Some(dts);
        self
    }

    /// Adds `flags`.
    pub fn with_flags(mut self, flags: FrameFlags) -> Self {
        self.flags |= flags;
        self
    }

    /// Marks the chunk as ending where a frame ends.
    pub fn complete(mut self) -> Self {
        self.complete = true;
        self
    }
}

/// Which metadata parsers extract into frame metadata. Nothing by default:
/// metadata a pipeline does not ask for costs nothing beyond the scan for
/// keyframes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Extract(u8);

impl Extract {
    /// Nothing.
    pub const NONE: Self = Self(0);
    /// SMPTE timecode, from H.264 `pic_timing` SEI, H.265 `time_code` SEI,
    /// and AV1 timecode metadata.
    pub const TIMECODE: Self = Self(1);
    /// A/53 caption data, from SEI or AV1 ITU-T T.35 metadata.
    pub const CAPTIONS: Self = Self(1 << 1);
    /// Every kind.
    pub const ALL: Self = Self(0b11);

    /// Whether every kind in `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for Extract {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Extract {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// A frame's presentation and decode timestamps.
#[derive(Clone, Copy, Debug)]
struct Timing {
    pts: Timestamp,
    dts: Option<Timestamp>,
}

/// Stamps frames: with the timestamps of the chunk they begin in, or after
/// the last stamped frame.
#[derive(Debug, Default)]
struct Clock {
    /// The timestamps of the latest chunk, until a frame takes them.
    pending: Option<Timing>,
    /// Chunk flags, until a frame takes them.
    flags: FrameFlags,
    /// The latest chunk a frame began in is damaged, so every frame that
    /// begins in it may be.
    damaged: bool,
    /// The last stamped frame.
    base: Option<Timing>,
    /// Frames, or samples, since `base`.
    since: i64,
}

impl Clock {
    /// Records the timestamps and flags of a chunk in which a frame begins.
    fn chunk(&mut self, chunk: &Chunk) {
        if let Some(pts) = chunk.pts.or(chunk.dts) {
            self.pending = Some(Timing {
                pts,
                dts: chunk.dts.filter(|&dts| dts != pts),
            });
        }
        if chunk.flags.contains(FrameFlags::DISCONTINUITY) {
            self.flags |= FrameFlags::DISCONTINUITY;
        }
        self.damaged = chunk.flags.contains(FrameFlags::CORRUPT);
    }

    /// Times the next frame, `length` units long, where `offset` converts
    /// units since the last stamped frame into ticks of a timescale.
    fn stamp(
        &mut self,
        length: i64,
        offset: impl Fn(i64, Timescale) -> i64,
    ) -> (Timing, FrameFlags) {
        let timing = match self.pending.take() {
            Some(timing) => {
                self.base = Some(timing);
                self.since = 0;
                timing
            }
            None => {
                let base = *self.base.get_or_insert(Timing {
                    pts: Timestamp::new(0, Timescale::MPEG),
                    dts: None,
                });
                let shift = |at: Timestamp| at.add_ticks(offset(self.since, at.scale()));
                Timing {
                    pts: shift(base.pts),
                    dts: base.dts.map(shift),
                }
            }
        };
        self.since = self.since.saturating_add(length);
        let mut flags = std::mem::take(&mut self.flags);
        if self.damaged {
            flags |= FrameFlags::CORRUPT;
        }
        (timing, flags)
    }

    /// Times the next video frame at `rate`.
    fn stamp_frame(&mut self, rate: FrameRate) -> (Timing, FrameFlags) {
        self.stamp(1, |frames, scale| rate.frame_time(frames, scale).ticks())
    }
}

/// Resolves a clock timestamp into a [`Timecode`]. A partial timestamp takes
/// the fields it leaves out from `previous`; the counting follows the frame
/// rate, at 30 for drop-frame labels on a rate that cannot drop.
fn to_timecode(
    stamp: ClockTimestamp,
    previous: &mut Option<ClockTimestamp>,
    rate: FrameRate,
) -> Option<Timecode> {
    let stamp = stamp.complete(*previous);
    let (hours, minutes, seconds, frames) = stamp.label()?;
    *previous = Some(stamp);
    let nominal = rate.nominal();
    let fps = if stamp.drop_frame && !nominal.is_multiple_of(30) {
        30
    } else {
        nominal
    };
    let counting = Counting::new(u8::try_from(fps).ok()?, stamp.drop_frame)?;
    Timecode::from_label(
        hours,
        minutes,
        seconds,
        u8::try_from(frames).ok()?,
        counting,
    )
}

/// Adds caption triplets to a frame's metadata, after any it already has.
fn add_captions(meta: &mut Metadata, cc_data: Bytes) {
    let cc_data = match meta.get::<CaptionData>() {
        Some(existing) => {
            let mut joined =
                BytesMut::with_capacity(existing.cc_data.len() + cc_data.len());
            joined.extend_from_slice(&existing.cc_data);
            joined.extend_from_slice(&cc_data);
            joined.freeze()
        }
        None => cc_data,
    };
    meta.insert(CaptionData { cc_data });
}

/// Where the bytes of one frame's payload come from: one contiguous slice of
/// a chunk, or, once that breaks, a buffer of their own.
#[derive(Debug, Default)]
enum Payload {
    #[default]
    Empty,
    Run {
        source: Bytes,
        start: usize,
        end: usize,
    },
    Owned(BytesMut),
}

impl Payload {
    /// Appends `source[start..end]`.
    fn append(&mut self, source: &Bytes, start: usize, end: usize) {
        match self {
            Self::Empty => {
                *self = Self::Run {
                    source: source.clone(),
                    start,
                    end,
                }
            }
            Self::Run {
                source: run,
                end: run_end,
                ..
            } if run.as_ptr() == source.as_ptr()
                && run.len() == source.len()
                && *run_end == start =>
            {
                *run_end = end;
            }
            Self::Run {
                source: run,
                start: run_start,
                end: run_end,
            } => {
                let mut owned =
                    BytesMut::with_capacity(*run_end - *run_start + end - start);
                owned.extend_from_slice(&run[*run_start..*run_end]);
                owned.extend_from_slice(&source[start..end]);
                *self = Self::Owned(owned);
            }
            Self::Owned(owned) => owned.extend_from_slice(&source[start..end]),
        }
    }

    fn finish(self) -> Bytes {
        match self {
            Self::Empty => Bytes::new(),
            Self::Run { source, start, end } => source.slice(start..end),
            Self::Owned(owned) => owned.freeze(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_timestamps_go_to_one_frame_and_the_rest_follow() {
        let mut clock = Clock::default();
        let at = |ticks| Timestamp::new(ticks, Timescale::MPEG);
        let chunk = Chunk::new(Bytes::new())
            .with_pts(at(9_000))
            .with_dts(at(6_000))
            .with_flags(FrameFlags::DISCONTINUITY | FrameFlags::KEY);
        clock.chunk(&chunk);
        let (first, flags) = clock.stamp_frame(FrameRate::FPS_59_94);
        assert_eq!((first.pts, first.dts), (at(9_000), Some(at(6_000))));
        assert_eq!(
            flags,
            FrameFlags::DISCONTINUITY,
            "only the chunk flags it forwards"
        );
        let times: Vec<_> = (0..3)
            .map(|_| clock.stamp_frame(FrameRate::FPS_59_94).0)
            .collect();
        let pts: Vec<_> = times.iter().map(|t| t.pts.ticks()).collect();
        assert_eq!(
            pts,
            [10_502, 12_003, 13_505],
            "1501.5 ticks apart, never drifting"
        );
        assert_eq!(times[2].dts, Some(at(10_505)));
        assert_eq!(clock.stamp_frame(FrameRate::FPS_25).1, FrameFlags::NONE);
    }

    #[test]
    fn unstamped_streams_start_at_zero() {
        let mut clock = Clock::default();
        assert_eq!(
            clock.stamp_frame(FrameRate::FPS_25).0.pts,
            Timestamp::new(0, Timescale::MPEG)
        );
        assert_eq!(clock.stamp_frame(FrameRate::FPS_25).0.pts.ticks(), 3_600);
    }

    #[test]
    fn timecode_resolves_partial_stamps_and_counting() {
        let full = ClockTimestamp {
            frames: 28,
            seconds: Some(59),
            minutes: Some(0),
            hours: Some(1),
            drop_frame: true,
            discontinuity: false,
        };
        let mut previous = None;
        let first = to_timecode(full, &mut previous, FrameRate::FPS_29_97).unwrap();
        assert_eq!(first.to_string(), "01:00:59;28");
        let partial = ClockTimestamp {
            frames: 29,
            seconds: None,
            minutes: None,
            hours: None,
            ..full
        };
        let next = to_timecode(partial, &mut previous, FrameRate::FPS_29_97).unwrap();
        assert_eq!(next.to_string(), "01:00:59;29");
        // Drop-frame labels on a 25 fps stream count at 30.
        assert_eq!(
            to_timecode(full, &mut None, FrameRate::FPS_25)
                .unwrap()
                .counting()
                .fps(),
            30
        );
        // A label the counting skips does not exist.
        let skipped = ClockTimestamp {
            frames: 0,
            seconds: Some(0),
            minutes: Some(1),
            ..full
        };
        assert_eq!(to_timecode(skipped, &mut None, FrameRate::FPS_29_97), None);
    }

    #[test]
    fn payloads_stay_shared_while_contiguous() {
        let source = Bytes::from_static(b"abcdefgh");
        let mut payload = Payload::default();
        payload.append(&source, 1, 3);
        payload.append(&source, 3, 5);
        let shared = payload.finish();
        assert_eq!(&shared[..], b"bcde");
        assert_eq!(
            shared.as_ptr(),
            source[1..].as_ptr(),
            "a slice of the source"
        );

        let mut gapped = Payload::default();
        gapped.append(&source, 0, 2);
        gapped.append(&source, 4, 6);
        gapped.append(&Bytes::from_static(b"xy"), 0, 2);
        assert_eq!(&gapped.finish()[..], b"abefxy");
    }

    #[test]
    fn extract_sets_combine() {
        let both = Extract::TIMECODE | Extract::CAPTIONS;
        assert_eq!(both, Extract::ALL);
        assert!(
            both.contains(Extract::CAPTIONS)
                && !Extract::NONE.contains(Extract::TIMECODE)
        );
        assert_eq!(Extract::default(), Extract::NONE);
    }
}
