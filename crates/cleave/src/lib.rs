//! Codec bitstream parsers used in caustic: H.264, H.265, AV1, and AAC.
//!
//! The parsers are sans-I/O, zero-copy where the format allows, and never
//! panic on malformed input:
//!
//! - [`annexb`]: the NAL units of an Annex B byte stream, whole or arriving
//!   in pieces.
//! - [`h264`] and [`h265`]: NAL classification, parameter sets, codec
//!   strings, and the slice-header fields that framing needs.
//! - [`au`]: where access units begin.
//! - [`sei`]: SEI messages, with clock timestamps, A/53 captions, and
//!   recovery points.
//! - [`av1`]: OBUs, sequence headers, key frames, and metadata OBUs.
//! - [`aac`]: ADTS frames and the `AudioSpecificConfig` they describe.
//! - [`config`]: decoder configuration records: avcC, hvcC, and av1C.
//! - [`bits`]: the bit reader underneath.
//! - `framing`, with the `lumen` feature: the parsers as `lumen` stages,
//!   from elementary-stream bytes to typed frames with keyframes,
//!   configurations, timecode, and captions.
//!
//! # Example
//!
//! ```
//! use cleave::{annexb, h264};
//!
//! let stream = include_bytes!("../testdata/h264_5994.h264");
//! let sps = annexb::nal_units(stream)
//!     .find(|nal| h264::nal_type(nal[0]) == h264::NAL_SPS)
//!     .and_then(h264::Sps::parse)
//!     .unwrap();
//! assert_eq!((sps.width, sps.height), (176, 100));
//! assert_eq!(sps.frame_rate(), Some((120_000, 2_002))); // 59.94 fps
//! assert_eq!(sps.codec_string(), "avc1.42C00C");
//! ```
//!
//! # Features
//!
//! - `lumen`: the `framing` module.
//! - `tracing`: metadata-only spans around parameter-set parsing and the
//!   framing parsers.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

pub mod aac;
pub mod annexb;
pub mod au;
pub mod av1;
pub mod bits;
pub mod config;
#[cfg(feature = "lumen")]
pub mod framing;
pub mod h264;
pub mod h265;
pub mod sei;
