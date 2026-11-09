//! Teletext character sets (ETSI EN 300 706 §15): the G0 Latin primary set with
//! its national option sub-sets, the G1 block-mosaic set, and the G2
//! supplementary set with diacritic composition.
//!
//! A handful of national-option cells use the letter-faithful glyph rather
//! than the spec-bitmap glyph for more legible subtitles; these are flagged inline.

/// A Latin G0 national option sub-set, selecting how the 13 variable G0 code
/// positions are rendered (EN 300 706 §15.2, Table 36).
///
/// The set in force is normally chosen from the page header's national-option
/// bits (and packets 28/29) by the decoder, but it can be overridden — e.g. from
/// a DVB descriptor's language with [`from_language`](Self::from_language).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
#[non_exhaustive]
pub enum NationalCharset {
    /// Plain ASCII at the variable positions (no national sub-set).
    Default = 0,
    /// Czech / Slovak.
    CzechSlovak = 1,
    /// English.
    English = 2,
    /// Estonian.
    Estonian = 3,
    /// French.
    French = 4,
    /// German.
    German = 5,
    /// Italian.
    Italian = 6,
    /// Lettish / Lithuanian.
    LettishLithuanian = 7,
    /// Polish.
    Polish = 8,
    /// Spanish / Portuguese.
    SpanishPortuguese = 9,
    /// Romanian.
    Romanian = 10,
    /// Serbian / Croatian / Slovenian.
    SerbianCroatianSlovenian = 11,
    /// Swedish / Finnish / Hungarian.
    SwedishFinnishHungarian = 12,
    /// Turkish.
    Turkish = 13,
}

impl NationalCharset {
    /// Maps a sub-set index (0–13) to the matching charset, saturating unknown
    /// values to [`English`](Self::English). Inverse of [`index`](Self::index),
    /// in `#[repr(u8)]` discriminant order.
    #[must_use]
    pub(crate) fn from_index(idx: usize) -> Self {
        const ALL: [NationalCharset; 14] = {
            use NationalCharset::*;
            [
                Default,
                CzechSlovak,
                English,
                Estonian,
                French,
                German,
                Italian,
                LettishLithuanian,
                Polish,
                SpanishPortuguese,
                Romanian,
                SerbianCroatianSlovenian,
                SwedishFinnishHungarian,
                Turkish,
            ]
        };
        ALL.get(idx).copied().unwrap_or(NationalCharset::English)
    }

    /// The index of this charset into the national-option sub-set table.
    #[must_use]
    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// Best-effort mapping from an ISO 639-2 language code to a national charset,
    /// for streams where the page-header bits are unreliable and a DVB
    /// `teletext_descriptor` language is available. Returns [`None`] for
    /// languages with no specific Latin sub-set (they should use the default).
    #[must_use]
    pub fn from_language(lang: &[u8; 3]) -> Option<Self> {
        let lower = [
            lang[0].to_ascii_lowercase(),
            lang[1].to_ascii_lowercase(),
            lang[2].to_ascii_lowercase(),
        ];
        Some(match &lower {
            b"eng" => NationalCharset::English,
            b"fra" | b"fre" => NationalCharset::French,
            b"deu" | b"ger" => NationalCharset::German,
            b"swe" | b"fin" | b"hun" => NationalCharset::SwedishFinnishHungarian,
            b"ita" => NationalCharset::Italian,
            b"spa" | b"por" => NationalCharset::SpanishPortuguese,
            b"ces" | b"cze" | b"slk" | b"slo" => NationalCharset::CzechSlovak,
            b"pol" => NationalCharset::Polish,
            b"ron" | b"rum" => NationalCharset::Romanian,
            b"tur" => NationalCharset::Turkish,
            b"hrv" | b"srp" | b"slv" | b"hbs" | b"scr" | b"scc" => {
                NationalCharset::SerbianCroatianSlovenian
            }
            b"est" => NationalCharset::Estonian,
            b"lav" | b"lit" => NationalCharset::LettishLithuanian,
            _ => return None,
        })
    }

    /// Resolves the full G0 code table (codes 0x20–0x7F) for this charset.
    #[must_use]
    pub(crate) fn g0_table(self) -> [char; 96] {
        let mut table = G0_LATIN_BASE;
        let subset = &NATIONAL_OPTION_SUBSETS[self.index()];
        for (pos, &ch) in NATIONAL_OPTION_POSITIONS.iter().zip(subset.iter()) {
            table[(pos - 0x20) as usize] = ch;
        }
        table
    }
}

/// The 13 G0 code positions overridden by every national option sub-set
/// (EN 300 706 Table 36), in canonical order.
const NATIONAL_OPTION_POSITIONS: [u8; 13] = [
    0x23, 0x24, 0x40, 0x5B, 0x5C, 0x5D, 0x5E, 0x5F, 0x60, 0x7B, 0x7C, 0x7D, 0x7E,
];

/// The G0 Latin primary set for codes 0x20–0x7F with the 13 national-option
/// positions left at their plain-ASCII values; a national sub-set overlays
/// those. Position 0x7F is the teletext block character `■`, the only fixed
/// position that differs from ASCII.
#[rustfmt::skip]
const G0_LATIN_BASE: [char; 96] = [
    ' ', '!', '"', '#', '$', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/',
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?',
    '@', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O',
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '[', '\\', ']', '^', '_',
    '`', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o',
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '{', '|', '}', '~', '\u{25A0}',
];

/// EN 300 706 §15.2 Table 36 — Latin national option sub-sets. Each row holds the
/// Unicode replacements for [`NATIONAL_OPTION_POSITIONS`], in that order,
/// indexed by [`NationalCharset`].
#[rustfmt::skip]
const NATIONAL_OPTION_SUBSETS: [[char; 13]; 14] = [
    // 0 Default — the primary G0 set: 0x24 → ¤ and 0x7C → ¦; other positions use ASCII.
    ['#', '¤', '@', '[', '\\', ']', '^', '_', '`', '{', '¦', '}', '~'],
    // 1 Czech / Slovak
    ['#', 'ů', 'č', 'ť', 'ž', 'ý', 'í', 'ř', 'é', 'á', 'ě', 'ú', 'š'],
    // 2 English
    ['£', '$', '@', '←', '½', '→', '↑', '#', '\u{2014}', '¼', '\u{2016}', '¾', '÷'],
    // 3 Estonian
    ['#', 'õ', 'Š', 'Ä', 'Ö', 'Ž', 'Ü', 'Õ', 'š', 'ä', 'ö', 'ž', 'ü'],
    // 4 French
    ['é', 'ï', 'à', 'ë', 'ê', 'ù', 'î', '#', 'è', 'â', 'ô', 'û', 'ç'],
    // 5 German
    ['#', '$', '§', 'Ä', 'Ö', 'Ü', '^', '_', '°', 'ä', 'ö', 'ü', 'ß'],
    // 6 Italian
    ['£', '$', 'é', '°', 'ç', '→', '↑', '#', 'ù', 'à', 'ò', 'è', 'ì'],
    // 7 Lettish / Lithuanian (0x5C: ę U+0119, the letter, rather than spec-bitmap ȩ)
    ['#', '$', 'Š', 'ė', 'ę', 'Ž', 'č', 'ū', 'š', 'ą', 'ų', 'ž', 'į'],
    // 8 Polish (0x5B: Ż U+017B, the letter, rather than the spec-bitmap Ƶ)
    ['#', 'ń', 'ą', 'Ż', 'Ś', 'Ł', 'ć', 'ó', 'ę', 'ż', 'ś', 'ł', 'ź'],
    // 9 Spanish / Portuguese
    ['ç', '$', '¡', 'á', 'é', 'í', 'ó', 'ú', '¿', 'ü', 'ñ', 'è', 'à'],
    // 10 Romanian (0x5D/0x5E/0x7D: Ă/Î/ă, the letters, rather than spec-bitmap Ǎ/Í/ǎ)
    ['#', '¤', 'Ţ', 'Â', 'Ş', 'Ă', 'Î', 'ı', 'ţ', 'â', 'ş', 'ă', 'î'],
    // 11 Serbian / Croatian / Slovenian
    ['#', 'Ë', 'Č', 'Ć', 'Ž', 'Đ', 'Š', 'ë', 'č', 'ć', 'ž', 'đ', 'š'],
    // 12 Swedish / Finnish / Hungarian
    ['#', '¤', 'É', 'Ä', 'Ö', 'Å', 'Ü', '_', 'é', 'ä', 'ö', 'å', 'ü'],
    // 13 Turkish (0x23: ₺ U+20BA Turkish lira)
    ['\u{20BA}', 'ğ', 'İ', 'Ş', 'Ö', 'Ç', 'Ü', 'Ğ', 'ı', 'ş', 'ö', 'ç', 'ü'],
];

/// EN 300 706 Tables 32/33 designation: validity and Latin sub-set index per
/// 7-bit "Default G0 and G2 Character Set Designation" code.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
enum Designation {
    /// No valid descriptor at this code.
    Invalid,
    /// Latin G0 with the given national-option sub-set index.
    Latin(u8),
    /// A valid non-Latin G0 set (Cyrillic / Greek / Arabic / Hebrew); the Latin
    /// national-option sub-set does not apply.
    NonLatin,
}

#[rustfmt::skip]
const FONT_DESCRIPTORS: [Designation; 88] = {
    use Designation::{Invalid, Latin, NonLatin};
    [
        // 0x00 Western and Central Europe
        Latin(2), Latin(5), Latin(12), Latin(6), Latin(4), Latin(9), Latin(1), Latin(0),
        // 0x08 Eastern Europe
        Latin(8), Latin(5), Latin(12), Latin(6), Latin(4), Latin(0), Latin(1), Latin(0),
        // 0x10 Western Europe and Turkey
        Latin(2), Latin(5), Latin(12), Latin(6), Latin(4), Latin(9), Latin(13), Latin(0),
        // 0x18 Central and Southeast Europe
        Latin(0), Latin(0), Latin(0), Latin(0), Latin(0), Latin(11), Latin(0), Latin(10),
        // 0x20 Cyrillic and Latin
        NonLatin, Latin(5), Latin(3), Latin(7), NonLatin, NonLatin, Latin(1), Invalid,
        // 0x28
        Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid,
        // 0x30
        Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Latin(13), NonLatin,
        // 0x38
        Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid,
        // 0x40 Arabic and Latin
        Latin(2), Invalid, Invalid, Invalid, Latin(4), Invalid, Invalid, NonLatin,
        // 0x48
        Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid, Invalid,
        // 0x50
        Invalid, Invalid, Invalid, Invalid, Invalid, NonLatin, Invalid, NonLatin,
    ]
};

/// Resolves the active Latin G0 national sub-set, per EN 300 706 Tables 32/33.
///
/// * `default_g0_set` — the 7-bit "Default G0 and G2 Character Set Designation"
///   (from packets 28/29, or the implicit page default; region 0x00 = Western
///   Europe).
/// * `national_option` — the 3-bit national-option selector, ordered C12 (MSB)
///   … C14 (LSB) to match [`FONT_DESCRIPTORS`].
///
/// Falls back to [`English`](NationalCharset::English) when the designation does
/// not resolve to a valid Latin descriptor.
pub(crate) fn resolve_charset(
    default_g0_set: u8,
    national_option: u8,
) -> NationalCharset {
    let base = (default_g0_set & 0x7F) as usize;
    let mut idx = NationalCharset::English.index();

    if let Some(Designation::Latin(s)) = FONT_DESCRIPTORS.get(base).copied() {
        idx = s as usize;
    }
    // Override the low 3 bits of the designation with the national-option subset.
    let combined = (base & !0x07) + (national_option & 0x07) as usize;
    if let Some(Designation::Latin(s)) = FONT_DESCRIPTORS.get(combined).copied() {
        idx = s as usize;
    }
    NationalCharset::from_index(idx)
}

// ---------------------------------------------------------------------------
// Level-1 spacing attributes (EN 300 706 §12.2, Table 26).
// ---------------------------------------------------------------------------

/// Mask retaining the seven payload bits of a display code, discarding the
/// odd-parity bit in bit 7 (EN 300 706 §8.1). Page rows are stored already
/// parity-stripped, so applying this is defensive — it keeps a stray high bit
/// from ever reaching the spacing-attribute / glyph tables.
pub(crate) const PARITY_MASK: u8 = 0x7F;

/// When a spacing attribute takes effect relative to its own character cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum Timing {
    /// Effect applies from this character position onward (this cell included).
    SetAt,
    /// Effect applies from the *next* character position onward (this cell still
    /// shows the previous attributes / a held mosaic).
    SetAfter,
}

/// The decoded meaning of a Level-1 spacing attribute (control code 0x00–0x1F).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub(crate) enum SpacingAttr {
    /// Alpha colour: set foreground to `(code & 7)`, select the G0 set, cancel
    /// conceal, leave mosaics mode.
    AlphaColour(u8),
    /// Flash: following characters alternate foreground/background.
    Flash,
    /// Steady: cancel flash.
    Steady,
    /// End Box.
    EndBox,
    /// Start Box.
    StartBox,
    /// Normal Size: cancel double height/width/size.
    NormalSize,
    /// Double Height.
    DoubleHeight,
    /// Double Width.
    DoubleWidth,
    /// Double Size (both).
    DoubleSize,
    /// Mosaic colour: set foreground to `(code & 7)`, select the G1 set, cancel
    /// conceal, enter mosaics mode.
    MosaicColour(u8),
    /// Conceal: display following characters as spaces until revealed.
    Conceal,
    /// Contiguous mosaic graphics.
    ContiguousMosaics,
    /// Separated mosaic graphics.
    SeparatedMosaics,
    /// ESC / switch between the two G0 sets.
    Esc,
    /// Black background.
    BlackBackground,
    /// New background: background becomes the current foreground colour.
    NewBackground,
    /// Hold mosaics.
    HoldMosaics,
    /// Release mosaics.
    ReleaseMosaics,
}

/// Decodes a Level-1 spacing attribute control code (0x00–0x1F) into its meaning
/// and Set-At/Set-After timing (EN 300 706 §12.2, Table 26). Returns [`None`] for
/// displayable codes (≥ 0x20).
pub(crate) const fn decode_spacing_attr(code: u8) -> Option<(SpacingAttr, Timing)> {
    use SpacingAttr::*;
    use Timing::*;
    let r = match code {
        0x00..=0x07 => (AlphaColour(code & 7), SetAfter),
        0x08 => (Flash, SetAfter),
        0x09 => (Steady, SetAt),
        0x0A => (EndBox, SetAfter),
        0x0B => (StartBox, SetAfter),
        0x0C => (NormalSize, SetAt),
        0x0D => (DoubleHeight, SetAfter),
        0x0E => (DoubleWidth, SetAfter),
        0x0F => (DoubleSize, SetAfter),
        0x10..=0x17 => (MosaicColour(code & 7), SetAfter),
        0x18 => (Conceal, SetAt),
        0x19 => (ContiguousMosaics, SetAt),
        0x1A => (SeparatedMosaics, SetAt),
        0x1B => (Esc, SetAfter),
        0x1C => (BlackBackground, SetAt),
        0x1D => (NewBackground, SetAt),
        0x1E => (HoldMosaics, SetAt),
        0x1F => (ReleaseMosaics, SetAfter),
        _ => return None,
    };
    Some(r)
}

// ---------------------------------------------------------------------------
// G1 block mosaics (EN 300 706 §15.7.1) → Unicode sextants (U+1FB00..).
// ---------------------------------------------------------------------------

/// Returns the Unicode glyph for a G1 block-mosaic code (0x20–0x3F or 0x60–0x7F).
///
/// The six lit cells of the 2×3 block form a sextant pattern
/// `pattern = (code & 0x1F) | ((code & 0x40) >> 1)` (bit *n−1* = cell *n*,
/// numbered left-to-right, top-to-bottom), mapped to the Unicode "Symbols for
/// Legacy Computing" sextants, with the four block-unified patterns (empty, left
/// half, right half, full) using their canonical block characters.
///
/// Unicode has no precomposed separated sextants, so the separated-mosaic
/// attribute reuses the contiguous glyph and is not a parameter here.
pub(crate) fn mosaic_char(code: u8) -> char {
    let pattern = (code & 0x1F) | ((code & 0x40) >> 1);
    match pattern {
        0 => ' ',
        21 => '\u{258C}', // left half block (cells 1,3,5)
        42 => '\u{2590}', // right half block (cells 2,4,6)
        63 => '\u{2588}', // full block
        _ => {
            // U+1FB00 = pattern 1; patterns 0/21/42 are skipped (block-unified).
            let skipped = 1 + (pattern > 21) as u32 + (pattern > 42) as u32;
            char::from_u32(0x1FB00 + pattern as u32 - skipped).unwrap_or('\u{FFFD}')
        }
    }
}

// ---------------------------------------------------------------------------
// G2 Latin supplementary set (EN 300 706 §15.6.2) + diacritic composition.
// ---------------------------------------------------------------------------

/// The G2 Latin supplementary set for codes 0x20–0x7F (index 0 = code 0x20).
/// Codes 0x40–0x4F are non-spacing diacritics; the standalone glyphs stored here
/// are used only when such a code stands alone — [`g2_combine`] handles the
/// usual "diacritic + following letter" case.
#[rustfmt::skip]
const G2_LATIN: [char; 96] = [
    // 0x20..=0x2F — 0x20 is the G2 "required" (non-breaking) space, distinct from
    // the G0 space at 0x40 below.
    '\u{00A0}', '\u{00A1}', '\u{00A2}', '\u{00A3}', '\u{0024}', '\u{00A5}', '\u{0023}', '\u{00A7}',
    '\u{00A4}', '\u{2018}', '\u{201C}', '\u{00AB}', '\u{2190}', '\u{2191}', '\u{2192}', '\u{2193}',
    // 0x30..=0x3F
    '\u{00B0}', '\u{00B1}', '\u{00B2}', '\u{00B3}', '\u{00D7}', '\u{00B5}', '\u{00B6}', '\u{00B7}',
    '\u{00F7}', '\u{2019}', '\u{201D}', '\u{00BB}', '\u{00BC}', '\u{00BD}', '\u{00BE}', '\u{00BF}',
    // 0x40..=0x4F — non-spacing diacritical marks (standalone glyphs); 0x40 is the
    // "no diacritic" position and renders as a plain space.
    '\u{0020}', '\u{02CB}', '\u{02CA}', '\u{02C6}', '\u{02DC}', '\u{02C9}', '\u{02D8}', '\u{02D9}',
    '\u{00A8}', '\u{002E}', '\u{02DA}', '\u{02CF}', '\u{02CD}', '\u{02DD}', '\u{02DB}', '\u{02C7}',
    // 0x50..=0x5F
    '\u{2014}', '\u{00B9}', '\u{00AE}', '\u{00A9}', '\u{2122}', '\u{266A}', '\u{20A0}', '\u{2030}',
    '\u{0251}', '\u{0020}', '\u{0020}', '\u{0020}', '\u{215B}', '\u{215C}', '\u{215D}', '\u{215E}',
    // 0x60..=0x6F
    '\u{2126}', '\u{00C6}', '\u{00D0}', '\u{00AA}', '\u{0126}', '\u{0020}', '\u{0132}', '\u{013F}',
    '\u{0141}', '\u{00D8}', '\u{0152}', '\u{00BA}', '\u{00DE}', '\u{0166}', '\u{014A}', '\u{0149}',
    // 0x70..=0x7F
    '\u{0138}', '\u{00E6}', '\u{0111}', '\u{00F0}', '\u{0127}', '\u{0131}', '\u{0133}', '\u{0140}',
    '\u{0142}', '\u{00F8}', '\u{0153}', '\u{00DF}', '\u{00FE}', '\u{0167}', '\u{014B}', '\u{25A0}',
];

/// The standalone glyph for a G2 supplementary code (0x20–0x7F).
pub(crate) fn g2_char(code: u8) -> char {
    if (0x20..=0x7F).contains(&code) {
        G2_LATIN[(code - 0x20) as usize]
    } else {
        ' '
    }
}

/// G2 precomposition table. Each non-zero entry encodes a
/// `(diacritic, base)` pair as `((accent - 0x40) << 12) | base`; entry *i* maps
/// to precomposed character `U+00C0 + i`.
#[rustfmt::skip]
const G2_COMPOSED: [u16; 192] = [
    0x1041, 0x2041, 0x3041, 0x4041, 0x8041, 0xA041, 0x0000, 0xB043, 0x1045, 0x2045, 0x3045, 0x8045, 0x1049, 0x2049, 0x3049, 0x8049,
    0x0000, 0x404E, 0x104F, 0x204F, 0x304F, 0x404F, 0x804F, 0x0000, 0x0000, 0x1055, 0x2055, 0x3055, 0x8055, 0x2059, 0x0000, 0x0000,
    0x1061, 0x2061, 0x3061, 0x4061, 0x8061, 0xA061, 0x0000, 0xB063, 0x1065, 0x2065, 0x3065, 0x8065, 0x1069, 0x2069, 0x3069, 0x8069,
    0x0000, 0x406E, 0x106F, 0x206F, 0x306F, 0x406F, 0x806F, 0x0000, 0x0000, 0x1075, 0x2075, 0x3075, 0x8075, 0x2079, 0x0000, 0x8079,
    0x5041, 0x5061, 0x6041, 0x6061, 0xE041, 0xE061, 0x2043, 0x2063, 0x3043, 0x3063, 0x7043, 0x7063, 0xF043, 0xF063, 0xF044, 0xF064,
    0x0000, 0x0000, 0x5045, 0x5065, 0x6045, 0x6065, 0x7045, 0x7065, 0xE045, 0xE065, 0xF045, 0xF065, 0x3047, 0x3067, 0x6047, 0x6067,
    0x7047, 0x7067, 0xB047, 0xB067, 0x3048, 0x3068, 0x0000, 0x0000, 0x4049, 0x4069, 0x5049, 0x5069, 0x6049, 0x6069, 0xE049, 0xE069,
    0x7049, 0x0000, 0x0000, 0x0000, 0x304A, 0x306A, 0xB04B, 0xB06B, 0x0000, 0x204C, 0x206C, 0xB04C, 0xB06C, 0xF04C, 0xF06C, 0x0000,
    0x0000, 0x0000, 0x0000, 0x204E, 0x206E, 0xB04E, 0xB06E, 0xF04E, 0xF06E, 0x0000, 0x0000, 0x0000, 0x504F, 0x506F, 0x604F, 0x606F,
    0xD04F, 0xD06F, 0x0000, 0x0000, 0x2052, 0x2072, 0xB052, 0xB072, 0xF052, 0xF072, 0x2053, 0x2073, 0x3053, 0x3073, 0xB053, 0xB073,
    0xF053, 0xF073, 0xB054, 0xB074, 0xF054, 0xF074, 0x0000, 0x0000, 0x4055, 0x4075, 0x5055, 0x5075, 0x6055, 0x6075, 0xA055, 0xA075,
    0xD055, 0xD075, 0xE055, 0xE075, 0x3057, 0x3077, 0x3059, 0x3079, 0x8059, 0x205A, 0x207A, 0x705A, 0x707A, 0xF05A, 0xF07A, 0x0000,
];

/// Combines a G2 non-spacing diacritic (`accent_code` in 0x40–0x4F) with the
/// following base character, returning the precomposed Unicode character if one
/// exists.
///
/// `0x40` is the no-diacritic position and returns `base` unchanged; otherwise
/// returns [`None`] when no precomposed form exists or the inputs are out of
/// range.
pub(crate) fn g2_combine(accent_code: u8, base: char) -> Option<char> {
    if !(0x40..=0x4F).contains(&accent_code) {
        return None;
    }
    if accent_code == 0x40 {
        return Some(base);
    }
    let base_code = base as u32;
    if base_code > 0x7F {
        return None;
    }
    let key = (((accent_code - 0x40) as u16) << 12) | base_code as u16;
    G2_COMPOSED
        .iter()
        .position(|&e| e == key)
        .and_then(|i| char::from_u32(0x00C0 + i as u32))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn g0_english_matches_known_positions() {
        let t = NationalCharset::English.g0_table();
        assert_eq!(t[(0x23 - 0x20) as usize], '£');
        assert_eq!(t[(0x40 - 0x20) as usize], '@');
        assert_eq!(t[(0x41 - 0x20) as usize], 'A');
        assert_eq!(t[(0x7F - 0x20) as usize], '■');
    }

    #[test]
    fn g0_national_overrides() {
        assert_eq!(
            NationalCharset::German.g0_table()[(0x5B - 0x20) as usize],
            'Ä'
        );
        assert_eq!(
            NationalCharset::German.g0_table()[(0x7E - 0x20) as usize],
            'ß'
        );
        assert_eq!(
            NationalCharset::French.g0_table()[(0x7E - 0x20) as usize],
            'ç'
        );
        assert_eq!(
            NationalCharset::SpanishPortuguese.g0_table()[(0x7C - 0x20) as usize],
            'ñ'
        );
        assert_eq!(
            NationalCharset::Polish.g0_table()[(0x5B - 0x20) as usize],
            'Ż'
        );
        assert_eq!(
            NationalCharset::Romanian.g0_table()[(0x5D - 0x20) as usize],
            'Ă'
        );
    }

    #[test]
    fn charset_selection_tables_32_33() {
        // National-option bits ordered C12(MSB)..C14(LSB) over region 0x00.
        assert_eq!(resolve_charset(0x00, 0), NationalCharset::English);
        assert_eq!(resolve_charset(0x00, 1), NationalCharset::German);
        assert_eq!(
            resolve_charset(0x00, 2),
            NationalCharset::SwedishFinnishHungarian
        );
        assert_eq!(resolve_charset(0x00, 4), NationalCharset::French);
        assert_eq!(resolve_charset(0x00, 6), NationalCharset::CzechSlovak);
        // Region 0x10 selects Turkish for national bits 6.
        assert_eq!(resolve_charset(0x10, 6), NationalCharset::Turkish);
    }

    #[test]
    fn language_mapping() {
        assert_eq!(
            NationalCharset::from_language(b"deu"),
            Some(NationalCharset::German)
        );
        assert_eq!(
            NationalCharset::from_language(b"FRA"),
            Some(NationalCharset::French)
        );
        assert_eq!(NationalCharset::from_language(b"xyz"), None);
    }

    #[test]
    fn mosaics_anchors() {
        assert_eq!(mosaic_char(0x20), ' ');
        assert_eq!(mosaic_char(0x21), '\u{1FB00}');
        assert_eq!(mosaic_char(0x7F), '\u{2588}');
        assert_eq!(mosaic_char(0x35), '\u{258C}');
        assert_eq!(mosaic_char(0x6A), '\u{2590}');
    }

    #[test]
    fn g2_composition() {
        assert_eq!(g2_combine(0x42, 'e'), Some('é')); // acute + e
        assert_eq!(g2_combine(0x41, 'a'), Some('à')); // grave + a
        assert_eq!(g2_combine(0x48, 'u'), Some('ü')); // diaeresis + u
        assert_eq!(g2_combine(0x4F, 'c'), Some('č')); // caron + c
        assert_eq!(g2_combine(0x40, 'x'), Some('x')); // no diacritic
        assert_eq!(g2_combine(0x42, 'q'), None); // no precomposed form
        assert_eq!(g2_char(0x20), '\u{00A0}'); // G2 required (non-breaking) space
        assert_eq!(g2_char(0x40), ' '); // U+0020 — standalone "no diacritic"
    }
}
