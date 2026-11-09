//! The page-assembly state machine: routing packets to per-magazine page
//! buffers, resolving the character set, and emitting completed pages.

use super::charset::{NationalCharset, resolve_charset};
use super::dvb::{self, TeletextDescriptorEntry};
use super::hamming::{decode_hamming_8_4, decode_hamming_24_18, strip_parity};
use super::packet::Address;
use super::page::{PageFlags, TeletextPage, Triplet, parse_header};
use super::{COLUMNS, PageNumber, ROWS};

// Teletext packet (row) numbers with a special function on the caption path
// (EN 300 706 §9.1). Row 0 is the page header; rows 1..=LAST_DISPLAY_ROW carry
// caption text. Rows 25 (extra display), 27 (linking) and 30–31 (IDL) are not on
// the caption path and are ignored.
const HEADER_ROW: u8 = 0;
const LAST_DISPLAY_ROW: u8 = 24;
const PACKET_X26: u8 = 26; // local enhancement (character placement)
const PACKET_X28: u8 = 28; // page-level default G0/G2 charset
const PACKET_X29: u8 = 29; // magazine-level default G0/G2 charset

/// An X/26 enhancement packet holds, after a one-byte designation code, 13
/// Hamming-24/18 triplets of 3 bytes each (1 + 13×3 = 40 display bytes).
const TRIPLETS_PER_PACKET: usize = 13;
const TRIPLET_BYTES: usize = 3;

/// Which pages a decoder emits.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub(crate) enum PageFilter {
    /// Every page.
    All,
    /// Only these specific pages.
    Pages(Vec<PageNumber>),
}

impl PageFilter {
    fn matches(&self, page: PageNumber) -> bool {
        match self {
            PageFilter::All => true,
            PageFilter::Pages(ps) => ps.contains(&page),
        }
    }
}

/// Per-magazine assembly state.
#[derive(Debug, Clone, Default)]
struct Magazine {
    /// The wanted page currently being received on this magazine, if any.
    building: Option<TeletextPage>,
    /// Raw row codes of the last page emitted on this magazine, for de-duping
    /// identical re-transmissions. Only body rows (1..) are compared — row 0 (the
    /// header) carries a live clock that would otherwise defeat the de-dup.
    last_emitted: Option<Box<[[u8; COLUMNS]; ROWS]>>,
    /// Default G0/G2 charset designation for this magazine (from X/29/0).
    default_g0: u8,
}

/// The teletext page-assembly decoder backing
/// [`TeletextDecoder`](super::TeletextDecoder).
#[derive(Debug, Clone)]
pub(crate) struct Decoder {
    filter: PageFilter,
    /// Per-page charset hint from a DVB descriptor language (page key → charset).
    page_charset: Vec<(u16, NationalCharset)>,
    magazines: [Magazine; 8],
    last_pts: i64,
}

impl Decoder {
    pub(crate) fn new(filter: PageFilter) -> Self {
        Decoder {
            filter,
            page_charset: Vec::new(),
            magazines: core::array::from_fn(|_| Magazine::default()),
            last_pts: 0,
        }
    }

    /// Builds a decoder for the subtitle pages of a DVB `teletext_descriptor`,
    /// each seeded with the national charset implied by its language.
    pub(crate) fn from_descriptor(entries: &[TeletextDescriptorEntry]) -> Self {
        let mut pages = Vec::new();
        let mut page_charset = Vec::new();
        for e in entries {
            if e.teletext_type.is_subtitle() {
                pages.push(e.page);
                let cs = NationalCharset::from_language(&e.language)
                    .unwrap_or(NationalCharset::English);
                page_charset.push((e.page.key(), cs));
            }
        }
        if pages.is_empty() {
            return Decoder::new(PageFilter::All);
        }
        Decoder {
            filter: PageFilter::Pages(pages),
            page_charset,
            magazines: core::array::from_fn(|_| Magazine::default()),
            last_pts: 0,
        }
    }

    pub(crate) fn last_pts(&self) -> i64 {
        self.last_pts
    }

    /// Feeds a DVB teletext PES payload, returning completed pages.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "teletext_decode_pes", level = "trace", skip_all, fields(bytes = payload.len(), pts = pts))
    )]
    pub(crate) fn decode_pes(&mut self, payload: &[u8], pts: i64) -> Vec<TeletextPage> {
        self.last_pts = pts;
        let mut out = Vec::new();
        // The iterator borrows `payload`, not `self`, so packets can be processed
        // as they are demuxed without collecting them first.
        for packet in dvb::packets(payload) {
            self.process_packet(&packet.bytes, pts, &mut out);
        }
        out
    }

    /// Feeds one logical 42-byte packet.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "teletext_decode_packet", level = "trace", skip_all, fields(bytes = packet.len(), pts = pts))
    )]
    pub(crate) fn decode_packet(&mut self, packet: &[u8], pts: i64) -> Vec<TeletextPage> {
        self.last_pts = pts;
        let mut buf = [0u8; 42];
        let n = packet.len().min(42);
        buf[..n].copy_from_slice(&packet[..n]);
        let mut out = Vec::new();
        self.process_packet(&buf, pts, &mut out);
        out
    }

    /// Emits any wanted page still being assembled (end of stream).
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "teletext_flush", level = "trace", skip_all)
    )]
    pub(crate) fn flush(&mut self) -> Option<TeletextPage> {
        for mag in &mut self.magazines {
            if let Some(page) = mag.building.take()
                && !page.is_empty()
            {
                return Some(page);
            }
        }
        None
    }

    fn process_packet(
        &mut self,
        packet: &[u8; 42],
        pts: i64,
        out: &mut Vec<TeletextPage>,
    ) {
        let Some(addr) = Address::decode(packet[0], packet[1]) else {
            log::trace!("discarding teletext packet with an uncorrectable address");
            return;
        };
        let mag_idx = (addr.magazine - 1) as usize;
        let data = &packet[2..42]; // 40 display bytes

        match addr.row {
            HEADER_ROW => self.handle_header(mag_idx, addr.magazine, data, pts, out),
            1..=LAST_DISPLAY_ROW => {
                self.handle_display_row(mag_idx, addr.row as usize, data)
            }
            PACKET_X26 => self.handle_x26(mag_idx, data),
            PACKET_X28 => self.handle_x28(mag_idx, data),
            PACKET_X29 => self.handle_x29(mag_idx, data),
            // 25 (extra display), 27 (linking) and 30–31 (IDL) are not part of
            // the caption path; ignore them safely.
            _ => {}
        }
    }

    fn handle_header(
        &mut self,
        mag_idx: usize,
        magazine: u8,
        data: &[u8],
        pts: i64,
        out: &mut Vec<TeletextPage>,
    ) {
        // The two page-address nibbles must Hamming-decode cleanly: an
        // uncorrectable error here would misroute the page to a wrong address
        // (mirroring `Address::decode`, which rejects a corrupt magazine/row).
        // The remaining six control nibbles are decoded tolerantly — a corrupt
        // control bit degrades presentation but cannot misroute the page.
        let (Some(units), Some(tens)) =
            (decode_hamming_8_4(data[0]), decode_hamming_8_4(data[1]))
        else {
            log::trace!(
                "discarding teletext header with an uncorrectable page address: magazine={magazine}"
            );
            return;
        };
        let mut n = [0u8; 8];
        n[0] = units;
        n[1] = tens;
        for (i, slot) in n.iter_mut().enumerate().take(8).skip(2) {
            *slot = decode_hamming_8_4(data[i]).unwrap_or(0);
        }
        let header = parse_header(n);
        let page_byte = (tens << 4) | units;
        let page = PageNumber::new(magazine, page_byte);

        // A new header completes the page being assembled on this magazine — and,
        // in serial transmission, any page still open on another magazine (only
        // one page is open at a time across all magazines). This runs even for a
        // 0xFF filler header, so a just-completed page is emitted promptly rather
        // than left to be deferred (or corrupted by intervening rows).
        self.emit_building(mag_idx, out);
        self.close_foreign_serial(mag_idx, page, out);

        // Page 0xFF is the time-filling "no page" header: it closes the prior
        // page (above) but starts no new one.
        if page_byte == 0xFF {
            return;
        }

        let wanted = self.filter.matches(page);
        if !wanted {
            return;
        }

        // An erase flag clears the display before the new page is shown.
        if header.flags.erase {
            self.emit_clear(mag_idx, page, header.flags, pts, out);
        }

        // Begin assembling the new page.
        let charset = self.resolve_page_charset(mag_idx, page, header.national);
        let mut build = TeletextPage::blank(page, header.flags, charset, pts);
        // Retain the header's national-option bits so a later X/28/0 region change
        // can be recombined with them.
        build.national = header.national;
        // Keep the header row's display content too (not rendered as a caption).
        build.received[0] = true;
        copy_row(&mut build, 0, data);
        self.magazines[mag_idx].building = Some(build);
    }

    /// In serial transmission only one page is open across all magazines, so a
    /// header on this magazine also closes a serial page still being assembled on
    /// a *different* magazine (EN 300 706 §9.3.1, control bit C11). Pages flagged
    /// parallel are left to be closed by their own magazine's next header.
    fn close_foreign_serial(
        &mut self,
        mag_idx: usize,
        page: PageNumber,
        out: &mut Vec<TeletextPage>,
    ) {
        for other in 0..self.magazines.len() {
            if other == mag_idx {
                continue;
            }
            let close = self.magazines[other]
                .building
                .as_ref()
                .is_some_and(|b| b.flags.magazine_serial && b.page != page);
            if close {
                self.emit_building(other, out);
            }
        }
    }

    fn handle_display_row(&mut self, mag_idx: usize, row: usize, data: &[u8]) {
        if let Some(build) = self.magazines[mag_idx].building.as_mut() {
            build.received[row] = true;
            copy_row(build, row, data);
        }
    }

    /// X/26: local enhancement triplets (EN 300 706 §12.3). Decodes the
    /// designation code and 13 Hamming-24/18 triplets, storing them on the
    /// building page in transmission order for the presentation engine to apply.
    fn handle_x26(&mut self, mag_idx: usize, data: &[u8]) {
        let Some(designation) = decode_hamming_8_4(data[0]) else {
            return;
        };
        let Some(build) = self.magazines[mag_idx].building.as_mut() else {
            return;
        };
        for i in 0..TRIPLETS_PER_PACKET {
            let base = 1 + i * TRIPLET_BYTES; // skip the designation byte
            if let Some(payload) =
                decode_hamming_24_18(data[base], data[base + 1], data[base + 2])
            {
                let key = (designation as u16) * TRIPLETS_PER_PACKET as u16 + i as u16;
                build
                    .enhancements
                    .push((key, Triplet::from_payload(payload)));
            }
        }
    }

    /// X/28/0: a page-level default G0/G2 charset designation (EN 300 706 §9.4.2).
    fn handle_x28(&mut self, mag_idx: usize, data: &[u8]) {
        let Some(default_g0) = parse_default_g0(data) else {
            return;
        };
        if let Some(build) = self.magazines[mag_idx].building.as_mut() {
            // The region comes from X/28; the national variant stays the page
            // header's C12–C14 (EN 300 706 §9.4.2), exactly as the X/29 path does.
            build.charset = resolve_charset(default_g0, build.national);
        }
    }

    /// X/29/0: a magazine-level default G0/G2 charset designation, applied to
    /// subsequent pages on this magazine.
    fn handle_x29(&mut self, mag_idx: usize, data: &[u8]) {
        if let Some(default_g0) = parse_default_g0(data) {
            self.magazines[mag_idx].default_g0 = default_g0;
        }
    }

    /// Resolves the charset for a page: a DVB descriptor language hint wins (real
    /// streams often leave the header national bits at 0); otherwise the
    /// magazine default region combined with the header national bits.
    fn resolve_page_charset(
        &self,
        mag_idx: usize,
        page: PageNumber,
        national: u8,
    ) -> NationalCharset {
        if let Some((_, cs)) = self.page_charset.iter().find(|(k, _)| *k == page.key()) {
            return *cs;
        }
        resolve_charset(self.magazines[mag_idx].default_g0, national)
    }

    /// Emits the page currently being built on a magazine, de-duping identical
    /// consecutive re-transmissions.
    fn emit_building(&mut self, mag_idx: usize, out: &mut Vec<TeletextPage>) {
        let Some(page) = self.magazines[mag_idx].building.take() else {
            return;
        };
        if page.is_empty() {
            return;
        }
        let mag = &mut self.magazines[mag_idx];
        // Compare only the body rows (1..): the header row carries a per-second
        // clock that changes on every re-transmission of the same caption.
        if mag
            .last_emitted
            .as_deref()
            .is_some_and(|prev| prev[1..] == page.rows[1..])
        {
            return; // identical caption to the last emit; suppress the duplicate cue
        }
        mag.last_emitted = Some(page.rows.clone());
        out.push(page);
    }

    /// Emits an explicit clear-screen page (no rows), de-duped against the last
    /// emit so repeated erases don't spam clears.
    fn emit_clear(
        &mut self,
        mag_idx: usize,
        page: PageNumber,
        flags: PageFlags,
        pts: i64,
        out: &mut Vec<TeletextPage>,
    ) {
        let mag = &mut self.magazines[mag_idx];
        let blank = Box::new([[0u8; COLUMNS]; ROWS]);
        // A clear duplicates the previous emit only if that too had empty body
        // rows; compare 1.. so a stale header clock never matters.
        if mag
            .last_emitted
            .as_deref()
            .is_some_and(|prev| prev[1..] == blank[1..])
        {
            return;
        }
        mag.last_emitted = Some(blank);
        out.push(TeletextPage::blank(
            page,
            flags,
            NationalCharset::English,
            pts,
        ));
    }
}

/// Parses the default G0/G2 charset designation shared by X/28/0 and X/29/0
/// (EN 300 706 §9.4.2). Only Format 1 (designation code 0) carries it: the
/// designation byte must Hamming-decode to 0, and the 7-bit set is carried in
/// triplet 1. Returns [`None`] for any other format or an uncorrectable triplet.
fn parse_default_g0(data: &[u8]) -> Option<u8> {
    if decode_hamming_8_4(data[0]) != Some(0) {
        return None;
    }
    let t1 = decode_hamming_24_18(data[1], data[2], data[3])?;
    Some(((t1 >> 7) & 0x7F) as u8)
}

/// Copies a packet's 40 display bytes into a page row, stripping parity.
fn copy_row(page: &mut TeletextPage, row: usize, data: &[u8]) {
    for (i, &b) in data.iter().enumerate().take(COLUMNS) {
        page.rows[row][i] = strip_parity(b);
    }
}
