//! World System Teletext (ETSI EN 300 706 / ITU-R BT.653 System B) decoding.
//!
//! This module turns a teletext bitstream — as carried in a DVB transport stream
//! per ETSI EN 300 472 / EN 301 775, or as raw teletext packets — into the same
//! structured [`CaptionRegion`] tree the CEA-608/708
//! decoders emit, so teletext subtitles flow through the same rendering and
//! [codec](crate::CaptionFrame::serialize) paths.
//!
//! # Layers
//!
//! | Layer | What it does | Entry points |
//! |-------|--------------|--------------|
//! | **Transport** | Split a DVB PES payload into teletext packets | [`TeletextDecoder::decode_pes`], [`parse_teletext_descriptor`] |
//! | **Decode** | Run the page-assembly and presentation engine | [`TeletextDecoder::decode_packet`], [`TeletextPage`] |
//!
//! # Decoding subtitles from a DVB stream
//!
//! ```
//! use insubs::teletext::{TeletextDecoder, parse_teletext_descriptor};
//!
//! # fn run(descriptor_body: &[u8], pes_payloads: &[(&[u8], i64)]) {
//! // Discover the subtitle pages announced in the PMT teletext_descriptor.
//! let entries = parse_teletext_descriptor(descriptor_body);
//! let mut dec = TeletextDecoder::from_descriptor(&entries);
//!
//! for (payload, pts) in pes_payloads {
//!     for page in dec.decode_pes(payload, *pts) {
//!         // An empty page is a "clear the screen" signal.
//!         for region in page.styled_regions() {
//!             let _ = region;
//!         }
//!     }
//! }
//! # }
//! ```
//!
//! # Coverage
//!
//! A complete Level 1.5 World System Teletext presentation engine: page
//! assembly across serial and parallel magazines; the full set of Level-1
//! spacing attributes (alpha/mosaic colours, flash, conceal, box, double height,
//! contiguous/separated and held mosaics, background control); the G0 primary
//! set with every Latin national option sub-set, the G1 block-mosaic set, and
//! the G2 supplementary set with diacritic composition; national-option
//! selection from the page header and from packets 28/29; and local enhancement
//! (packet 26) character placement. Level 2.5+ features (CLUT redefinition,
//! DRCS, side panels, enhancement objects sourced from separate pages) are out
//! of scope.

mod charset;
mod decoder;
mod dvb;
mod hamming;
mod packet;
mod page;

pub use charset::NationalCharset;
pub use dvb::{TeletextDescriptorEntry, TeletextType, parse_teletext_descriptor};
pub use page::{PageFlags, TeletextPage};

use crate::caption::CaptionRegion;

/// Number of displayable rows in a teletext page: the header (row 0) plus body
/// rows 1–24.
pub(crate) const ROWS: usize = 25;
/// Number of character columns in a teletext row.
pub(crate) const COLUMNS: usize = 40;

/// A teletext page address: a magazine (1–8) and a page number within it.
///
/// Page numbers are conventionally written as a three-digit value `MPP` where
/// `M` is the magazine and `PP` is a two-digit *hexadecimal* page — so the
/// classic UK subtitle page 888 is magazine 8, page `0x88`. [`from_number`] and
/// [`number`] convert to and from that convention.
///
/// ```
/// use insubs::teletext::PageNumber;
///
/// let p = PageNumber::from_number(888).unwrap();
/// assert_eq!(p.magazine, 8);
/// assert_eq!(p.page, 0x88);
/// assert_eq!(p.number(), 888);
/// ```
///
/// [`from_number`]: PageNumber::from_number
/// [`number`]: PageNumber::number
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PageNumber {
    /// Magazine number, 1–8.
    pub magazine: u8,
    /// Page number within the magazine, `0x00`–`0xFF`.
    pub page: u8,
}

impl PageNumber {
    /// Creates a page address from a magazine (1–8; 0 is treated as 8, the
    /// on-wire convention) and a raw page byte.
    #[must_use]
    pub const fn new(magazine: u8, page: u8) -> Self {
        let magazine = if magazine == 0 { 8 } else { magazine };
        PageNumber { magazine, page }
    }

    /// Parses a human page number such as `888` or `100` into its magazine and
    /// page byte, where the last two digits are read as hexadecimal nibbles
    /// (so `888` → magazine 8, page `0x88`).
    ///
    /// Returns [`None`] outside the range 100–8FF (i.e. magazine 1–8 with page
    /// digits 0–9).
    #[must_use]
    pub const fn from_number(n: u16) -> Option<Self> {
        let magazine = (n / 100) as u8;
        if magazine == 0 || magazine > 8 {
            return None;
        }
        let tens = ((n / 10) % 10) as u8;
        let units = (n % 10) as u8;
        Some(PageNumber {
            magazine,
            page: (tens << 4) | units,
        })
    }

    /// Returns the conventional decimal page number (e.g. magazine 8, page `0x88`
    /// → `888`).
    ///
    /// This is the exact inverse of [`from_number`](Self::from_number) for every
    /// directly-keyable page — those whose page byte is valid BCD (both nibbles
    /// `0x0`–`0x9`), i.e. the whole 100–8FF range `from_number` accepts. Pages
    /// containing hexadecimal digits `0xA`–`0xF` (data and carousel pages that
    /// have no three-digit decimal form) do not round-trip: each hex nibble is
    /// rendered as its decimal value, so the result is informational only.
    #[must_use]
    pub const fn number(self) -> u16 {
        (self.magazine as u16) * 100
            + ((self.page >> 4) as u16) * 10
            + (self.page & 0x0F) as u16
    }

    /// A compact key uniquely identifying this page (`magazine << 8 | page`).
    #[must_use]
    pub(crate) const fn key(self) -> u16 {
        ((self.magazine as u16) << 8) | self.page as u16
    }
}

/// A decoder for World System Teletext.
///
/// Feed it teletext packets with [`decode_packet`](Self::decode_packet), or a
/// DVB PES payload with [`decode_pes`](Self::decode_pes); both return any pages
/// that completed as a result. By default every page is decoded; restrict it to
/// specific pages with [`for_pages`](Self::for_pages) or to the subtitle pages
/// of a DVB service with [`from_descriptor`](Self::from_descriptor).
#[derive(Debug, Clone)]
pub struct TeletextDecoder {
    inner: decoder::Decoder,
}

impl Default for TeletextDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl TeletextDecoder {
    /// Creates a decoder that assembles every page it sees.
    #[must_use]
    pub fn new() -> Self {
        TeletextDecoder {
            inner: decoder::Decoder::new(decoder::PageFilter::All),
        }
    }

    /// Creates a decoder that only emits the given pages. An empty list decodes
    /// every page (like [`new`](Self::new)).
    #[must_use]
    pub fn for_pages<I: IntoIterator<Item = PageNumber>>(pages: I) -> Self {
        let pages: Vec<PageNumber> = pages.into_iter().collect();
        let filter = if pages.is_empty() {
            decoder::PageFilter::All
        } else {
            decoder::PageFilter::Pages(pages)
        };
        TeletextDecoder {
            inner: decoder::Decoder::new(filter),
        }
    }

    /// Creates a decoder targeting the subtitle pages declared by a DVB
    /// `teletext_descriptor`, each with the national character set implied by
    /// its language code.
    ///
    /// Only [`Subtitle`](TeletextType::Subtitle) and
    /// [`HearingImpairedSubtitle`](TeletextType::HearingImpairedSubtitle)
    /// entries are tracked. Falls back to decoding all pages when none are
    /// present.
    #[must_use]
    pub fn from_descriptor(entries: &[TeletextDescriptorEntry]) -> Self {
        decoder::Decoder::from_descriptor(entries).into()
    }

    /// Feeds one logical teletext packet: the 42 bytes of a packet (two
    /// magazine/row address bytes followed by 40 data bytes) in normal bit
    /// order. Returns any pages completed by this packet.
    ///
    /// Use this when packets arrive already de-framed (e.g. from a non-DVB
    /// source). Shorter slices are accepted and zero-padded; longer slices are
    /// truncated.
    pub fn decode_packet(&mut self, packet: &[u8]) -> Vec<TeletextPage> {
        let pts = self.inner.last_pts();
        self.inner.decode_packet(packet, pts)
    }

    /// Feeds a DVB teletext PES packet payload (the bytes after the PES header,
    /// beginning with the `data_identifier`), tagging completed pages with
    /// `pts`. Returns any pages completed by this payload.
    ///
    /// Each returned [`TeletextPage`] is a subtitle cue; a page with no rows is
    /// an explicit signal to clear the display.
    pub fn decode_pes(&mut self, payload: &[u8], pts: i64) -> Vec<TeletextPage> {
        self.inner.decode_pes(payload, pts)
    }

    /// Flushes any page currently being assembled, returning it if non-empty.
    ///
    /// Call this at end-of-stream to emit a final in-progress page that no
    /// subsequent header will close.
    pub fn flush(&mut self) -> Option<TeletextPage> {
        self.inner.flush()
    }
}

impl From<decoder::Decoder> for TeletextDecoder {
    fn from(inner: decoder::Decoder) -> Self {
        TeletextDecoder { inner }
    }
}

/// Convenience: decode a page directly to caption regions.
impl TeletextPage {
    /// Builds the styled [`CaptionRegion`]s for this page, one region holding
    /// every non-empty display row. Returns an empty vector for a cleared or
    /// blank page.
    ///
    /// Named to match the CEA-608/708 decoders' `styled_regions`, so all three
    /// caption sources expose the same operation.
    #[must_use]
    pub fn styled_regions(&self) -> Vec<CaptionRegion> {
        page::render_regions(self)
    }
}
