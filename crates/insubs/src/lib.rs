//! Extract and decode CEA-608 and CEA-708 closed captions from H.264 and
//! H.265/HEVC video streams, decode World System Teletext subtitles from DVB
//! transport streams, and transport the styled result over a compact binary
//! codec.
//!
//! The crate has layers that compose but can be used independently:
//!
//! | Layer | What it does | Entry points |
//! |-------|--------------|--------------|
//! | **Extract** | Pull caption bytes out of SEI NAL units | [`extract_captions`], [`extract_captions_hevc`] |
//! | **Decode** | Run the CEA-608 / CEA-708 state machines | [`Cea608Decoder`], [`Cea708Decoder`], [`Cea708Service`] |
//! | **Teletext** | Decode EN 300 706 teletext pages and DVB subtitles | [`teletext::TeletextDecoder`] |
//! | **Codec** | Serialize styled captions for the wire | [`CaptionFrame::serialize`], [`CaptionFrame::deserialize`] |
//!
//! Every decoder — CEA-608, CEA-708, and teletext — emits the same structured
//! [`CaptionFrame`] / [`CaptionRegion`] tree, so downstream rendering and the
//! codec are shared.
//!
//! # Decoding CEA-608
//!
//! ```
//! use insubs::Cea608Decoder;
//!
//! let mut dec = Cea608Decoder::new();
//! dec.decode(0x14, 0x25); // RU2 — switch to roll-up
//! if let Some(text) = dec.decode(b'H', b'i') {
//!     assert_eq!(text, "Hi");
//! }
//!
//! // Or pull fully styled output:
//! for region in dec.styled_regions() {
//!     for row in &region.rows {
//!         for span in &row.spans {
//!             let _ = (&span.text, span.fg, span.italic);
//!         }
//!     }
//! }
//! ```
//!
//! # Extracting then decoding
//!
//! [`extract_captions`] (H.264) and [`extract_captions_hevc`] (H.265) turn a SEI
//! NAL unit into [`CaptionData`], which carries CEA-608 pairs and DTVCC pairs.
//! Feed those to the matching decoder:
//!
//! ```
//! use insubs::{extract_captions, Cea608Decoder, Cea708Decoder};
//!
//! # fn run(nal: &[u8]) {
//! if let Some(cd) = extract_captions(nal) {
//!     let mut dec608 = Cea608Decoder::new();
//!     for pair in &cd.cc608_pairs {
//!         let _ = dec608.decode(pair.data[0], pair.data[1]);
//!     }
//!
//!     let mut dec708 = Cea708Decoder::new();
//!     for pair in &cd.dtvcc {
//!         let _ = dec708.add_pair(*pair);
//!     }
//! }
//! # }
//! ```
//!
//! Switching to H.265/HEVC means swapping [`extract_captions`] for
//! [`extract_captions_hevc`]; the rest of the pipeline is identical.
//!
//! If you have a whole Annex B bitstream rather than individual NAL units,
//! [`nal_units`] splits it for you (with SIMD-accelerated start-code scanning),
//! yielding NALs ready for the extractors.
//!
//! # Decoding teletext subtitles
//!
//! The [`teletext`] module decodes World System Teletext (ETSI EN 300 706) pages
//! and the teletext subtitles carried in DVB transport streams (EN 300 472).
//! Feed [`teletext::TeletextDecoder`] either raw teletext packets or DVB PES
//! payloads; it returns completed [`teletext::TeletextPage`]s, which render to
//! the same [`CaptionRegion`] tree:
//!
//! ```
//! use insubs::teletext::{TeletextDecoder, PageNumber};
//!
//! let mut dec = TeletextDecoder::for_pages([PageNumber::from_number(888).unwrap()]);
//! # fn run(dec: &mut TeletextDecoder, pes: &[u8]) {
//! for page in dec.decode_pes(pes, 0) {
//!     for region in page.styled_regions() {
//!         let _ = region; // styled rows/spans, identical to the CEA path
//!     }
//! }
//! # }
//! ```
//!
//! # Transport
//!
//! [`CaptionFrame::serialize`] encodes a frame to a compact, versioned byte
//! buffer and [`CaptionFrame::deserialize`] reads it back. See the
//! [`codec`] module for the exact wire format.
//!
//! # Crate features
//!
//! - `serde` — derive `serde::Serialize` / `serde::Deserialize` for all public
//!   data types. Off by default.
//! - `tracing` — metadata-only spans around extraction, decoding, and the
//!   binary codec. Off by default.
//!
//! Diagnostics use [`log`]; applications configure their own logger.

#![forbid(unsafe_code)]

mod annexb;
mod caption;
mod cea608;
mod cea708;
pub mod codec;
mod color;
mod extract;
mod style;
pub mod teletext;

pub use annexb::{NalUnits, nal_units};
pub use caption::{CaptionFrame, CaptionRegion, CaptionRow, CaptionSpan, SpanList};
pub use cea608::Cea608Decoder;
pub use cea708::{
    Cea708Decoder, Cea708Service, ServiceBlock, dtvcc_packet_size, parse_dtvcc_packet,
};
pub use codec::CodecError;
pub use color::Color;
pub use extract::{
    CaptionData, CcPair, DtvccPair, H264_NAL_TYPE_SEI, HEVC_NAL_TYPE_SEI_PREFIX,
    HEVC_NAL_TYPE_SEI_SUFFIX, extract_captions, extract_captions_hevc, extract_cea608,
    is_h264_sei, is_hevc_sei,
};
pub use style::{
    AnchorId, BorderType, DisplayEffect, EdgeType, FontTag, Justification, Opacity,
    PenOffset, PenSize, PrintDirection, ScrollDirection,
};

pub use smallvec::{SmallVec, smallvec};
