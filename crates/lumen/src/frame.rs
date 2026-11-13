//! [`Frame`]: one timed unit of a track.

use std::fmt;
use std::ops::{BitOr, BitOrAssign};
use std::sync::Arc;

use crate::codec::Codec;
use crate::meta::Metadata;
use crate::time::Timestamp;

/// Per-frame properties.
#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub struct FrameFlags(u8);

impl FrameFlags {
    /// No flags.
    pub const NONE: Self = Self(0);
    /// A sync point: decoding can start here (an IDR or IRAP picture, an I
    /// slice with a recovery point, any audio frame).
    pub const KEY: Self = Self(1);
    /// Nothing references this frame, so it can be dropped without damage.
    pub const DISCARDABLE: Self = Self(1 << 1);
    /// The payload is known to be damaged: lost packets, a salvaged frame.
    pub const CORRUPT: Self = Self(1 << 2);
    /// The timeline jumps between the previous frame and this one, as after
    /// a reconnect or an encoder restart.
    pub const DISCONTINUITY: Self = Self(1 << 3);

    /// Whether every flag in `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// These flags, with those in `other` cleared.
    pub const fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }
}

/// What is presented at a time: frames, and the pictures decoded from them.
pub trait Timed {
    /// The presentation time.
    fn pts(&self) -> Timestamp;
    /// The frame's properties.
    fn flags(&self) -> FrameFlags;
}

impl BitOr for FrameFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for FrameFlags {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl fmt::Debug for FrameFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const NAMES: [(FrameFlags, &str); 4] = [
            (FrameFlags::KEY, "KEY"),
            (FrameFlags::DISCARDABLE, "DISCARDABLE"),
            (FrameFlags::CORRUPT, "CORRUPT"),
            (FrameFlags::DISCONTINUITY, "DISCONTINUITY"),
        ];
        let mut set = f.debug_set();
        for (flag, name) in NAMES {
            if self.contains(flag) {
                set.entry(&format_args!("{name}"));
            }
        }
        set.finish()
    }
}

/// One timed unit of a `C` track: an access unit, an audio frame, a cue.
pub struct Frame<C: Codec> {
    /// Presentation time.
    pub pts: Timestamp,
    /// Decode time, when it differs from `pts`.
    pub dts: Option<Timestamp>,
    /// Frame properties.
    pub flags: FrameFlags,
    /// Metadata describing this frame, such as timecode and captions.
    pub meta: Metadata,
    /// The codec payload.
    pub payload: C::Payload,
    /// A configuration taking effect at this frame: a mid-stream change, or
    /// a repeat on keyframes for late joiners.
    pub config: Option<Arc<C::Config>>,
}

impl<C: Codec> Timed for Frame<C> {
    fn pts(&self) -> Timestamp {
        self.pts
    }

    fn flags(&self) -> FrameFlags {
        self.flags
    }
}

impl<C: Codec> Frame<C> {
    /// A frame at `pts` carrying `payload`.
    pub fn new(pts: Timestamp, payload: C::Payload) -> Self {
        Self {
            pts,
            dts: None,
            flags: FrameFlags::NONE,
            meta: Metadata::default(),
            payload,
            config: None,
        }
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

    /// Sets a configuration that takes effect at this frame.
    pub fn with_config(mut self, config: Arc<C::Config>) -> Self {
        self.config = Some(config);
        self
    }

    /// Marks the frame as a sync point.
    pub fn key(self) -> Self {
        self.with_flags(FrameFlags::KEY)
    }

    /// Whether the frame is a sync point.
    pub fn is_key(&self) -> bool {
        self.flags.contains(FrameFlags::KEY)
    }

    /// The decode timestamp, defaulting to `pts`.
    pub fn dts(&self) -> Timestamp {
        self.dts.unwrap_or(self.pts)
    }
}

impl<C: Codec> Clone for Frame<C> {
    fn clone(&self) -> Self {
        Self {
            pts: self.pts,
            dts: self.dts,
            flags: self.flags,
            meta: self.meta.clone(),
            payload: self.payload.clone(),
            config: self.config.clone(),
        }
    }
}

impl<C: Codec> fmt::Debug for Frame<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("codec", &C::NAME)
            .field("pts", &self.pts)
            .field("dts", &self.dts)
            .field("flags", &self.flags)
            .field("meta", &self.meta)
            .finish_non_exhaustive()
    }
}
