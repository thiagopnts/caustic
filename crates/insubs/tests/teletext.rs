//! End-to-end teletext decoding tests.
//!
//! These build complete teletext packets — page headers and display rows, with
//! Hamming 8/4 addresses/control and odd-parity text — and drive them through
//! [`TeletextDecoder`], checking assembled page text, styling, national
//! character sets, the erase-page signal, and the DVB PES transport path.

use insubs::teletext::{
    NationalCharset, PageNumber, TeletextDecoder, TeletextType, parse_teletext_descriptor,
};

const HAMMING_ENCODE: [u8; 16] = [
    0x15, 0x02, 0x49, 0x5E, 0x64, 0x73, 0x38, 0x2F, 0xD0, 0xC7, 0x8C, 0x9B, 0xA1, 0xB6,
    0xFD, 0xEA,
];

/// Hamming 8/4-encodes a nibble.
fn ham(n: u8) -> u8 {
    HAMMING_ENCODE[(n & 0x0F) as usize]
}

/// Adds odd parity in bit 7 of a 7-bit code.
fn parity(b: u8) -> u8 {
    let b = b & 0x7F;
    if b.count_ones().is_multiple_of(2) {
        b | 0x80
    } else {
        b
    }
}

/// Builds the two-byte logical address for a magazine/row.
fn address(p: &mut [u8; 42], magazine: u8, row: u8) {
    let mag = if magazine == 8 { 0 } else { magazine };
    p[0] = ham((mag & 0x07) | ((row & 0x01) << 3));
    p[1] = ham((row >> 1) & 0x0F);
}

/// A page-header logical packet for `(magazine, page)`, with optional control
/// nibble overrides given as `(data_index, nibble)` pairs.
fn header(magazine: u8, page: u8, control: &[(usize, u8)]) -> [u8; 42] {
    let mut p = [0u8; 42];
    address(&mut p, magazine, 0);
    p[2] = ham(page & 0x0F); // page units
    p[3] = ham((page >> 4) & 0x0F); // page tens
    for byte in p.iter_mut().take(10).skip(4) {
        *byte = ham(0); // S1..C14 control bytes = 0
    }
    for (idx, nib) in control {
        p[2 + idx] = ham(*nib);
    }
    for byte in p.iter_mut().skip(10) {
        *byte = parity(b' ');
    }
    p
}

/// A display-row logical packet carrying `text` (codes < 0x20 are passed through
/// as spacing attributes; the rest are G0 text).
fn display_row(magazine: u8, row: u8, text: &[u8]) -> [u8; 42] {
    let mut p = [0u8; 42];
    address(&mut p, magazine, row);
    for i in 0..40 {
        let c = text.get(i).copied().unwrap_or(b' ');
        p[2 + i] = parity(c);
    }
    p
}

/// National-option control nibble (data index 7) for a national value 0–7,
/// ordered C12 (MSB) … C14 (LSB).
fn national_nibble(value: u8) -> (usize, u8) {
    let nib =
        (((value >> 2) & 1) * 0x02) | (((value >> 1) & 1) * 0x04) | ((value & 1) * 0x08);
    (7, nib)
}

/// The 1-based transmission positions of the 18 data bits in a Hamming 24/18
/// triplet (EN 300 706 §8.3), in payload order (D1 first).
const DATA_POSITIONS_24_18: [u32; 18] = [
    3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23,
];

/// Hamming 24/18-encodes an 18-bit payload into three logical bytes, using the
/// EN 300 706 leading-`1` parity convention — the on-wire inverse of the
/// decoder under test, so it reproduces real teletext codewords.
fn ham24(payload: u32) -> [u8; 3] {
    let mut word = 0u32;
    for (i, &pos) in DATA_POSITIONS_24_18.iter().enumerate() {
        word |= ((payload >> i) & 1) << (pos - 1);
    }
    for k in 0..5u32 {
        let ppos = 1u32 << k; // check bits at positions 1,2,4,8,16
        let mut parity = 1u32;
        for pos in 1u32..=23 {
            if pos != ppos && (pos >> k) & 1 == 1 {
                parity ^= (word >> (pos - 1)) & 1;
            }
        }
        word |= parity << (ppos - 1);
    }
    let overall = (word.count_ones() & 1) ^ 1; // position 24, leading 1 included
    word |= overall << 23;
    [word as u8, (word >> 8) as u8, (word >> 16) as u8]
}

/// Packs an X/26 enhancement triplet's fields into its 18-bit payload
/// (6-bit address, 5-bit mode, 7-bit data).
fn triplet(address: u8, mode: u8, data: u8) -> u32 {
    (address as u32 & 0x3F) | ((mode as u32 & 0x1F) << 6) | ((data as u32 & 0x7F) << 11)
}

/// Builds an enhancement packet (row 26/28/29): a Hamming-8/4 designation code
/// followed by up to 13 Hamming-24/18 triplets. Unused triplet slots stay zero
/// and Hamming-decode as uncorrectable, so the decoder skips them.
fn enhancement_packet(
    magazine: u8,
    row: u8,
    designation: u8,
    triplets: &[u32],
) -> [u8; 42] {
    let mut p = [0u8; 42];
    address(&mut p, magazine, row);
    p[2] = ham(designation);
    for (i, &t) in triplets.iter().enumerate().take(13) {
        let enc = ham24(t);
        p[3 + i * 3..6 + i * 3].copy_from_slice(&enc);
    }
    p
}

fn page_text(dec: &mut TeletextDecoder, packets: &[[u8; 42]]) -> Vec<String> {
    let mut out = Vec::new();
    for p in packets {
        for page in dec.decode_packet(p) {
            out.push(page.text());
        }
    }
    out
}

#[test]
fn assembles_page_from_rows() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, b"Hello World"),
        display_row(1, 22, b"Second Line"),
        header(1, 0x88, &[]), // next header flushes the page
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts.len(), 1);
    assert_eq!(texts[0], "Hello World\nSecond Line");
}

#[test]
fn ignores_non_target_pages() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let packets = [
        header(1, 0x99, &[]),
        display_row(1, 21, b"Should not appear"),
        header(1, 0x88, &[]),
        header(1, 0x88, &[]),
    ];
    // The only target page is empty, so nothing is emitted.
    assert!(page_text(&mut dec, &packets).is_empty());
}

#[test]
fn preserves_row_numbers() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 20, b"Bottom text"),
        display_row(1, 22, b"Lower still"),
        header(1, 0x88, &[]),
    ];
    let mut pages = Vec::new();
    for p in &packets {
        pages.extend(dec.decode_packet(p));
    }
    let regions = pages[0].styled_regions();
    assert_eq!(regions[0].rows[0].row, 20);
    assert_eq!(regions[0].rows[1].row, 22);
}

#[test]
fn colour_attribute_yields_styled_span() {
    use insubs::Color;
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let mut row = vec![0x03]; // yellow alpha colour
    row.extend_from_slice(b"Hello");
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, &row),
        header(1, 0x88, &[]),
    ];
    let mut pages = Vec::new();
    for p in &packets {
        pages.extend(dec.decode_packet(p));
    }
    let regions = pages[0].styled_regions();
    let span = regions[0].rows[0]
        .spans
        .iter()
        .find(|s| s.text.contains("Hello"))
        .expect("Hello span");
    assert_eq!(span.fg, Color::YELLOW);
}

#[test]
fn national_charset_from_header_bits() {
    // National value 1 over the default region selects German; G0 0x5B → 'Ä'.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let packets = [
        header(1, 0x88, &[national_nibble(1)]),
        display_row(1, 21, &[0x5B]),
        header(1, 0x88, &[national_nibble(1)]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts[0], "Ä");
}

#[test]
fn national_charset_from_descriptor_language() {
    // "deu" descriptor seeds the German charset even with default header bits.
    let body = [b'd', b'e', b'u', (0x02 << 3) | 0x01, 0x88]; // subtitle, mag1, page88
    let entries = parse_teletext_descriptor(&body);
    let mut dec = TeletextDecoder::from_descriptor(&entries);
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, &[0x7E]), // German 0x7E → 'ß'
        header(1, 0x88, &[]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts[0], "ß");
}

#[test]
fn erase_flag_emits_clear() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    // First a page with content, then an erase header (C4 = data index 3, 0x08).
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, b"Some subtitle"),
        header(1, 0x88, &[(3, 0x08)]), // erase: flush content, then clear
    ];
    let mut pages = Vec::new();
    for p in &packets {
        pages.extend(dec.decode_packet(p));
    }
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].text(), "Some subtitle");
    assert!(pages[1].is_empty()); // the clear signal
}

#[test]
fn routes_multiple_pages_on_distinct_magazines() {
    let body = [
        b'e',
        b'n',
        b'g',
        (0x02 << 3) | 0x01,
        0x88, // eng subtitle 1/88
        b'd',
        b'e',
        b'u',
        (0x02 << 3) | 0x02,
        0x50, // deu subtitle 2/50
    ];
    let entries = parse_teletext_descriptor(&body);
    let mut dec = TeletextDecoder::from_descriptor(&entries);

    let mut pages = Vec::new();
    for p in &[
        header(1, 0x88, &[]),
        display_row(1, 21, b"Hello"),
        header(2, 0x50, &[]),
        display_row(2, 21, b"Hallo"),
        header(1, 0x88, &[]), // flush page 1/88
        header(2, 0x50, &[]), // flush page 2/50
    ] {
        pages.extend(dec.decode_packet(p));
    }
    assert_eq!(pages.len(), 2);
    assert_eq!(pages[0].page, PageNumber::new(1, 0x88));
    assert_eq!(pages[0].text(), "Hello");
    assert_eq!(pages[1].page, PageNumber::new(2, 0x50));
    assert_eq!(pages[1].text(), "Hallo");
}

#[test]
fn deduplicates_identical_retransmissions() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let mut pages = Vec::new();
    for p in &[
        header(1, 0x88, &[]),
        display_row(1, 21, b"Same"),
        header(1, 0x88, &[]), // emits "Same"
        display_row(1, 21, b"Same"),
        header(1, 0x88, &[]), // identical → suppressed
        display_row(1, 21, b"Different"),
        header(1, 0x88, &[]), // emits "Different"
    ] {
        pages.extend(dec.decode_packet(p));
    }
    let texts: Vec<_> = pages.iter().map(|p| p.text()).collect();
    assert_eq!(texts, vec!["Same".to_string(), "Different".to_string()]);
}

#[test]
fn flush_emits_pending_page() {
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    for p in &[header(1, 0x88, &[]), display_row(1, 21, b"Final")] {
        assert!(dec.decode_packet(p).is_empty());
    }
    let page = dec.flush().expect("pending page");
    assert_eq!(page.text(), "Final");
}

#[test]
fn decodes_via_dvb_pes_transport() {
    // Wrap logical packets into an on-wire DVB teletext PES payload.
    fn wire_unit(logical: &[u8; 42]) -> Vec<u8> {
        let mut unit = vec![0x03, 0x2C]; // data_unit_id (subtitle), length 44
        unit.push(0x00); // field/line offset
        unit.push(0xE4); // framing code, stored directly (not bit-reversed)
        unit.extend(logical.iter().map(|b| b.reverse_bits()));
        unit
    }
    fn pes(units: &[[u8; 42]]) -> Vec<u8> {
        let mut p = vec![0x10]; // data_identifier
        for u in units {
            p.extend(wire_unit(u));
        }
        p
    }

    let mut dec = TeletextDecoder::for_pages([PageNumber::new(8, 0x88)]);
    let p1 = pes(&[
        header(8, 0x88, &[]),
        display_row(8, 20, b"Subtitle via DVB"),
    ]);
    let p2 = pes(&[header(8, 0x88, &[])]);

    assert!(dec.decode_pes(&p1, 1000).is_empty());
    let pages = dec.decode_pes(&p2, 2000);
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].text(), "Subtitle via DVB");
    assert_eq!(pages[0].pts, 1000); // tagged with the PES it completed in
}

#[test]
fn descriptor_types_classified() {
    let body = [
        b'e',
        b'n',
        b'g',
        (0x02 << 3) | 0x01,
        0x88,
        b'f',
        b'r',
        b'a',
        (0x05 << 3) | 0x02,
        0x50,
        b'g',
        b'e',
        b'r',
        (0x01 << 3) | 0x03,
        0x10,
    ];
    let entries = parse_teletext_descriptor(&body);
    assert_eq!(entries[0].teletext_type, TeletextType::Subtitle);
    assert_eq!(
        entries[1].teletext_type,
        TeletextType::HearingImpairedSubtitle
    );
    assert_eq!(entries[2].teletext_type, TeletextType::Initial);
    assert!(entries[0].teletext_type.is_subtitle());
    assert!(!entries[2].teletext_type.is_subtitle());
}

#[test]
fn charset_language_helpers() {
    assert_eq!(
        NationalCharset::from_language(b"fra"),
        Some(NationalCharset::French)
    );
    assert_eq!(
        NationalCharset::from_language(b"pol"),
        Some(NationalCharset::Polish)
    );
    assert_eq!(NationalCharset::from_language(b"zzz"), None);
}

#[test]
fn x26_places_diacritic_character() {
    // A packet X/26 (EN 300 706 §12.3) overlays an accented letter onto a row:
    // set the active position to row 21, then place "acute + e" (é) at column 3,
    // turning the plain base text "cafe" into "café".
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let x26 = enhancement_packet(
        1,
        26,
        0,
        &[
            triplet(61, 0x04, 0), // row-address 61 → row 21 (set active position)
            triplet(3, 0x12, b'e'), // column 3, mode 0x12 → accent 2 (acute) over 'e'
        ],
    );
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, b"cafe"),
        x26,
        header(1, 0x88, &[]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts, vec!["café".to_string()]);
}

#[test]
fn x28_region_change_keeps_header_national() {
    // The page header selects national option 6 of the default region
    // (Czech/Slovak). An X/28/0 packet then redesignates the G0 region to 0x10;
    // the header's national option must be recombined with the new region,
    // yielding Turkish (EN 300 706 §9.4.2) — not the new region's default.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let x28 = enhancement_packet(1, 28, 0, &[0x10u32 << 7]); // default G0 designation 0x10
    let mut pages = Vec::new();
    for p in &[
        header(1, 0x88, &[national_nibble(6)]),
        display_row(1, 21, b"x"),
        x28,
        header(1, 0x88, &[national_nibble(6)]),
    ] {
        pages.extend(dec.decode_packet(p));
    }
    assert_eq!(pages.len(), 1);
    assert_eq!(pages[0].charset, NationalCharset::Turkish);
}

#[test]
fn corrupt_page_address_header_is_not_misrouted() {
    // Filtering for page 1/0x08: a header that truly addresses 1/0x88 but carries
    // an uncorrectable Hamming error in its page-tens nibble must be discarded,
    // not silently mis-decoded (tens → 0) into the wanted page 1/0x08.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x08)]);
    let mut bad = header(1, 0x88, &[]);
    bad[3] = 0x01; // page-tens nibble: a Hamming 8/4 byte that decodes to None
    let packets = [
        bad,
        display_row(1, 21, b"Misrouted"),
        header(1, 0x88, &[]),
        header(1, 0x88, &[]),
    ];
    assert!(page_text(&mut dec, &packets).is_empty());
}

#[test]
fn page_number_decimal_round_trip() {
    // The decimal page number round-trips for every keyable (BCD) page…
    for n in [100u16, 199, 234, 700, 888, 899] {
        assert_eq!(PageNumber::from_number(n).unwrap().number(), n);
    }
    // …but a page byte with hex digits A–F has no keyable decimal form, so
    // `number()` is informational only and need not round-trip.
    let hex_page = PageNumber::new(1, 0xAA);
    assert_ne!(PageNumber::from_number(hex_page.number()), Some(hex_page));
}

#[test]
fn serial_transmission_closes_page_across_magazines() {
    // In serial mode (C11 set) a header on any magazine closes the page open on
    // another magazine: the magazine-2 header below completes page 1/0x88, and
    // the final magazine-1 header completes page 2/0x50.
    let mut dec =
        TeletextDecoder::for_pages([PageNumber::new(1, 0x88), PageNumber::new(2, 0x50)]);
    let serial = (7usize, 0x01u8); // C11 magazine-serial flag in control nibble 7
    let mut pages = Vec::new();
    for p in &[
        header(1, 0x88, &[serial]),
        display_row(1, 21, b"Serial A"),
        header(2, 0x50, &[serial]), // closes page 1/0x88 across magazines
        display_row(2, 21, b"Serial B"),
        header(1, 0x88, &[serial]), // closes page 2/0x50 across magazines
    ] {
        pages.extend(dec.decode_packet(p));
    }
    let texts: Vec<_> = pages.iter().map(|p| p.text()).collect();
    assert_eq!(texts, vec!["Serial A".to_string(), "Serial B".to_string()]);
}

#[test]
fn filler_header_flushes_pending_page() {
    // A 0xFF time-filler header must emit the just-completed page immediately,
    // rather than deferring it to the next real header.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let mut pages = Vec::new();
    for p in &[
        header(1, 0x88, &[]),
        display_row(1, 21, b"Cue"),
        header(1, 0xFF, &[]), // filler: flushes "Cue", builds no new page
    ] {
        pages.extend(dec.decode_packet(p));
    }
    let texts: Vec<_> = pages.iter().map(|p| p.text()).collect();
    assert_eq!(texts, vec!["Cue".to_string()]);
}

#[test]
fn x26_non_positioning_row_triplet_does_not_move_active_row() {
    // A row-address triplet with a non-positioning mode (0x00 full-screen colour)
    // must NOT set the active row, so a following placement does not land on the
    // row that triplet's address encodes. Here 'Z' would corrupt row 21 if the
    // active row moved; instead it lands on the (non-rendered) header row.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let x26 = enhancement_packet(
        1,
        26,
        0,
        &[
            triplet(61, 0x00, 0),   // row-21 address but non-positioning mode
            triplet(3, 0x09, b'Z'), // place 'Z' at column 3 of the active row
        ],
    );
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, b"abcd"),
        x26,
        header(1, 0x88, &[]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts, vec!["abcd".to_string()]);
}

#[test]
fn x26_mode_07_non_sentinel_does_not_reposition() {
    // X/26 mode 0x07 ("address display row 0") repositions only at address 0x3F.
    // A 0x07 triplet at address 61 must NOT move the active row, so the following
    // placement does not corrupt caption row 21.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let x26 = enhancement_packet(
        1,
        26,
        0,
        &[
            triplet(61, 0x07, 0),   // address 61 (≠ 0x3F): no reposition
            triplet(3, 0x09, b'Z'), // place 'Z' at column 3 of the active row
        ],
    );
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 21, b"keepme"),
        x26,
        header(1, 0x88, &[]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts, vec!["keepme".to_string()]);
}

#[test]
fn x26_mode_07_sentinel_targets_header_row() {
    // Mode 0x07 at address 0x3F targets the non-rendered header row 0, not the
    // address-derived row 23, so the following placement is invisible.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let x26 = enhancement_packet(
        1,
        26,
        0,
        &[
            triplet(0x3F, 0x07, 0), // address 0x3F → active row 0 (header)
            triplet(3, 0x09, b'Z'),
        ],
    );
    let packets = [
        header(1, 0x88, &[]),
        display_row(1, 23, b"row23"),
        x26,
        header(1, 0x88, &[]),
    ];
    let texts = page_text(&mut dec, &packets);
    assert_eq!(texts, vec!["row23".to_string()]);
}

#[test]
fn deduplicates_despite_changing_header_clock() {
    // The header row carries a live clock; two retransmissions of the same
    // caption that differ only in row 0 must still de-dup to a single cue.
    let mut dec = TeletextDecoder::for_pages([PageNumber::new(1, 0x88)]);
    let clock = |hhmmss: &[u8]| {
        let mut h = header(1, 0x88, &[]);
        // Overwrite the header display text (row 0, cols 32+) with a ticking
        // clock that differs between transmissions.
        for (i, &c) in hhmmss.iter().enumerate() {
            h[2 + 32 + i] = parity(c);
        }
        h
    };
    let mut pages = Vec::new();
    for p in &[
        clock(b"12:00:01"),
        display_row(1, 21, b"Same caption"),
        clock(b"12:00:02"), // emits "Same caption"; clock ticked
        display_row(1, 21, b"Same caption"),
        clock(b"12:00:03"), // identical body → suppressed despite the new clock
    ] {
        pages.extend(dec.decode_packet(p));
    }
    let texts: Vec<_> = pages.iter().map(|p| p.text()).collect();
    assert_eq!(texts, vec!["Same caption".to_string()]);
}
