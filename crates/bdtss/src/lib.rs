//! A small, allocation-conscious **MPEG-TS (transport stream) demuxer**,
//! with the pieces of a muxer.
//!
//! `bdtss` turns a byte stream of 188-byte transport packets into parsed units:
//! the Program Association Table (PAT), Program Map Tables (PMT), private
//! sections such as SCTE-35 cues, and reassembled PES packets with their
//! PTS/DTS timestamps. It handles the continuity-counter reassembly, PSI
//! section assembly with CRC verification, and PES depacketization that a real
//! receiver needs.
//!
//! # Pushing bytes
//!
//! [`PushDemuxer`] is the sans-I/O core: push [`Bytes`] chunks of any size
//! as they arrive, from a socket or a file, and units come out of a callback.
//! Packets are zero-copy slices of the chunks, so a unit that fits in one
//! packet is never copied.
//!
//! # Demuxing a reader
//!
//! The [`Demuxer`] is an [`Iterator`] over [`DemuxerData`] read from any
//! [`Read`](std::io::Read) source, through a [`PushDemuxer`]. Each item is a
//! [`DataKind::Pat`], [`DataKind::Pmt`], [`DataKind::Section`], or
//! [`DataKind::Pes`], tagged with the PID it arrived on. Malformed packets and
//! sections are skipped silently; only an underlying reader error surfaces,
//! as `Some(Err(_))`.
//!
//! ```no_run
//! use bdtss::{Demuxer, DataKind, StreamType};
//!
//! # fn main() -> std::io::Result<()> {
//! let file = std::fs::File::open("stream.ts")?;
//! let mut video_pid = None;
//!
//! for unit in Demuxer::new(file) {
//!     let unit = unit?;
//!     match unit.kind {
//!         DataKind::Pmt(pmt) => {
//!             for es in &pmt.elementary_streams {
//!                 if matches!(es.stream_type, StreamType::H264 | StreamType::Hevc) {
//!                     video_pid = Some(es.pid);
//!                 }
//!             }
//!         }
//!         DataKind::Pes(pes) if Some(unit.pid) == video_pid => {
//!             // `pes.data` is a zero-copy `Bytes` slice; `pes.pts` is 90 kHz.
//!             let _ = (pes.data, pes.pts.map(|t| t.as_micros()));
//!         }
//!         _ => {}
//!     }
//! }
//! # Ok(())
//! # }
//! ```
//!
//! # Intercepting custom PIDs
//!
//! Install a callback with [`Demuxer::with_parser`] to handle PIDs the demuxer
//! doesn't parse itself (SCTE-35, private data). Return
//! [`ParseOutcome::Skip`] to consume the group, or [`ParseOutcome::Continue`]
//! to fall through to standard parsing.
//!
//! ```no_run
//! use bdtss::{Demuxer, ParseOutcome};
//!
//! # fn main() -> std::io::Result<()> {
//! # let file = std::fs::File::open("stream.ts")?;
//! const SCTE35_PID: u16 = 500;
//! let demuxer = Demuxer::new(file).with_parser(|packets| {
//!     if packets.first().map(|p| p.header.pid) == Some(SCTE35_PID) {
//!         // ... handle the splice info ...
//!         ParseOutcome::Skip(Vec::new())
//!     } else {
//!         ParseOutcome::Continue
//!     }
//! });
//! # let _ = demuxer;
//! # Ok(())
//! # }
//! ```
//!
//! # Container framing
//!
//! Raw 188-byte TS is the default. For M2TS/BDAV (192-byte) or DVB-FEC
//! (204-byte) framing, construct with [`Demuxer::with_packet_size`], or sniff
//! the framing from a sample with [`detect_packet_size`].
//!
//! # Low-level parsers
//!
//! The building blocks are public too: [`parse_packet`], [`parse_pes`],
//! [`parse_pat_section`], and [`parse_pmt_section`] each parse one unit and
//! return a [`ParseError`] on malformed input. None of them ever panic.
//!
//! # Writing transport packets
//!
//! [`Pat::to_section`] and [`Pmt::to_section`] encode tables, and a
//! [`Packetizer`] cuts sections and PES packets into transport packets,
//! with a continuity counter per PID and adaptation fields for the PCR,
//! random access points, and stuffing.
//!
//! # Crate features
//!
//! - `lumen` — the `framing` module: `framing::TsDemux`, the stage from
//!   transport stream bytes to the track events of one program, with cleave's
//!   parsers per stream, and `framing::TsMux`, the stage back. Off by
//!   default.
//! - `serde` — derive `serde::Serialize` / `serde::Deserialize` for all public
//!   data types. Off by default.
//! - `tracing` — instrument parsing and reassembly with metadata-only spans.
//!   Off by default.
//! - `waveguide` — the `waveguide` module: `waveguide::Paced`, an input of
//!   the waveguide runtime released at the pace of its PCRs, so a recording
//!   plays out live. Implies `lumen`. Off by default.
//!
//! Diagnostics use [`log`]; applications configure their own logger.

#![forbid(unsafe_code)]

mod accumulator;
mod crc;
mod demuxer;
mod error;
#[cfg(feature = "lumen")]
pub mod framing;
mod mux;
mod packet;
mod pes;
mod psi;
mod push;
#[cfg(feature = "waveguide")]
pub mod waveguide;

pub use demuxer::{
    DataKind, Demuxer, DemuxerData, PacketSize, PacketsParser, ParseOutcome,
    detect_packet_size,
};
pub use error::ParseError;
pub use mux::{AdaptationField, Packetizer, Pcr, PesHeader};
pub use packet::{
    NULL_PID, Packet, PacketHeader, SYNC_BYTE, TS_PACKET_SIZE, parse_packet,
};
pub use pes::{Pes, Timestamp, is_pes_payload, parse_pes};
pub use psi::{
    ElementaryStream, PID_PAT, Pat, PatProgram, Pmt, StreamType, parse_pat_section,
    parse_pmt_section,
};
pub use push::PushDemuxer;

pub use bytes::{Bytes, BytesMut};
