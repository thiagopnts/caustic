//! SCTE-35 splice information sections: the cues that signal ad insertion
//! and program boundaries in MPEG transport streams.
//!
//! [`SpliceInfoSection::decode`] parses a binary `splice_info_section`
//! (ANSI/SCTE 35) and [`SpliceInfoSection::encode`] writes one. The
//! `splice_null`, `splice_insert`, and `time_signal` commands and the
//! `segmentation_descriptor` are modelled field for field, and any other
//! command or descriptor is kept verbatim, so decoding and re-encoding a
//! section loses nothing. [`retime`] moves a section's splice times in
//! place, as shifting a stream's timestamps requires.
//!
//! # Decoding
//!
//! Decoding checks the CRC and the declared length, and never panics:
//! malformed input is an [`Error`].
//!
//! ```
//! use beacon::{SegmentationDescriptor, SegmentationType, SpliceDescriptor, SpliceInfoSection};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // A time_signal carrying a Provider Advertisement Start.
//! let bytes = hex(
//!     "fc302700000000000000fff00506fe000dbba00011020f43554549000000017fbf0000300101ee197d02",
//! );
//! let section = SpliceInfoSection::decode(&bytes)?;
//! assert_eq!(section.splice_time(), Some(900_000)); // 10 s on the program clock
//!
//! let SpliceDescriptor::Segmentation(SegmentationDescriptor {
//!     segmentation: Some(segmentation),
//!     ..
//! }) = &section.descriptors[0]
//! else {
//!     panic!("expected a segmentation descriptor");
//! };
//! assert_eq!(segmentation.type_id, SegmentationType::ProviderAdStart);
//! assert_eq!(segmentation.type_id.to_string(), "Provider Advertisement Start");
//!
//! // Re-encoding reproduces the original bytes.
//! assert_eq!(section.encode()?, bytes);
//! # Ok(())
//! # }
//! #
//! # fn hex(s: &str) -> Vec<u8> {
//! #     (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
//! # }
//! ```
//!
//! # Encoding
//!
//! Encoding fails instead of truncating a value that does not fit its field.
//!
//! ```
//! use beacon::{
//!     BreakDuration, Splice, SpliceCommand, SpliceInfoSection, SpliceInsert, SpliceMode,
//!     SpliceTime,
//! };
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // Out of the network at 10 s, for a 30 s break.
//! let section = SpliceInfoSection {
//!     command: SpliceCommand::Insert(SpliceInsert {
//!         event_id: 7,
//!         splice: Some(Splice {
//!             out_of_network: true,
//!             mode: SpliceMode::Program(SpliceTime::at(900_000)),
//!             break_duration: Some(BreakDuration {
//!                 auto_return: true,
//!                 duration: 30 * 90_000,
//!             }),
//!             ..Default::default()
//!         }),
//!     }),
//!     ..Default::default()
//! };
//! let bytes = section.encode()?;
//! assert_eq!(SpliceInfoSection::decode(&bytes)?, section);
//! # Ok(())
//! # }
//! ```
//!
//! # Retiming
//!
//! Splice times refer to the source's PTS clock. A remuxer that shifts the
//! stream's timestamps adds the same shift to each cue's `pts_adjustment`,
//! which is all [`retime`] changes besides the CRC:
//!
//! ```
//! use beacon::SpliceInfoSection;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut bytes = hex(
//!     "fc302700000000000000fff00506fe000dbba00011020f43554549000000017fbf0000300101ee197d02",
//! );
//! // The stream's timestamps move 10 s earlier, and so does its cue.
//! beacon::retime(&mut bytes, -900_000)?;
//! let section = SpliceInfoSection::decode(&bytes)?;
//! assert_eq!(section.pts_adjustment, (1 << 33) - 900_000);
//! assert_eq!(section.splice_time(), Some(0));
//! # Ok(())
//! # }
//! #
//! # fn hex(s: &str) -> Vec<u8> {
//! #     (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap()).collect()
//! # }
//! ```
//!
//! # Features
//!
//! - `lumen`: the `framing` module, which retimes `Frame<Scte35>` cues as
//!   the timeline is rebased and places their splices on it.
//! - `serde`: `Serialize` and `Deserialize` for the data types.
//! - `tracing`: metadata-only spans around decoding, encoding, and retiming.

#![forbid(unsafe_code)]

mod bits;
mod command;
mod crc;
mod descriptor;
mod error;
#[cfg(feature = "lumen")]
pub mod framing;
mod section;

pub use command::{
    BreakDuration, Splice, SpliceCommand, SpliceInsert, SpliceMode, SpliceTime,
};
pub use descriptor::{
    DeliveryRestrictions, Segmentation, SegmentationDescriptor, SegmentationType,
    SpliceDescriptor, SubSegment, Upid,
};
pub use error::{EncodeError, Error};
pub use section::{SpliceInfoSection, retime};
