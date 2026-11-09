//! The teletext page model and the Level-1 presentation engine.
//!
//! A [`TeletextPage`] holds the raw display codes of a received page plus the
//! resolved character set and header control flags. Rendering — turning those
//! codes into styled [`CaptionRegion`]s — runs the EN 300 706 §12 Level-1
//! presentation process: each row is scanned left to right while a small state
//! machine tracks the active colours, alpha/mosaic mode, flash, conceal, box and
//! held-mosaic attributes, with the correct Set-At / Set-After timing.

use super::charset::{self, NationalCharset};
use super::{COLUMNS, ROWS};
use crate::Color;
use crate::caption::{CaptionRegion, CaptionRow, CaptionSpan, SpanList};

/// The eight teletext colours, indexed by a 3-bit colour code (EN 300 706
/// Table 30): black, red, green, yellow, blue, magenta, cyan, white.
const PALETTE: [Color; 8] = [
    Color::BLACK,
    Color::RED,
    Color::GREEN,
    Color::YELLOW,
    Color::BLUE,
    Color::MAGENTA,
    Color::CYAN,
    Color::WHITE,
];

/// One decoded packet X/26 local-enhancement triplet (EN 300 706 §12.3): an
/// 18-bit payload split into a 6-bit address, 5-bit mode and 7-bit data.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Triplet {
    pub(crate) address: u8,
    pub(crate) mode: u8,
    pub(crate) data: u8,
}

impl Triplet {
    /// Splits an 18-bit Hamming-24/18 payload into its fields.
    pub(crate) fn from_payload(t: u32) -> Self {
        Triplet {
            address: (t & 0x3F) as u8,
            mode: ((t >> 6) & 0x1F) as u8,
            data: ((t >> 11) & 0x7F) as u8,
        }
    }
}

/// The page-header control bits (EN 300 706 §9.3.1), describing how a page
/// should be presented.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PageFlags {
    /// C4 — erase the previously displayed page before showing this one.
    pub erase: bool,
    /// C5 — newsflash: present boxed over video.
    pub newsflash: bool,
    /// C6 — subtitle: present boxed over video as a subtitle.
    pub subtitle: bool,
    /// C7 — suppress the header row (row 0) from display.
    pub suppress_header: bool,
    /// C8 — update indicator: the page content changed since last transmission.
    pub update: bool,
    /// C9 — interrupted sequence: page is out of its normal numerical order.
    pub interrupted: bool,
    /// C10 — inhibit display.
    pub inhibit_display: bool,
    /// C11 — magazine serial (`true`) vs parallel (`false`) transmission.
    pub magazine_serial: bool,
}

impl PageFlags {
    /// Whether this page is a boxed caption (subtitle or newsflash).
    #[must_use]
    pub const fn is_caption(self) -> bool {
        self.subtitle || self.newsflash
    }
}

/// The decoded page-header control bits: presentation flags plus the national
/// option carried by row 0. The page-address digits are decoded separately by
/// the caller (they require strict error handling to avoid misrouting).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Header {
    pub(crate) flags: PageFlags,
    pub(crate) national: u8,
}

/// Parses the page-header control bits from the first eight Hamming-8/4-decoded
/// nibbles (0–15) of a row-0 packet's display data (EN 300 706 §9.3.1, Table 2).
///
/// The national-option bits are ordered C12 (MSB) … C14 (LSB) to match the
/// charset designation table.
pub(crate) fn parse_header(n: [u8; 8]) -> Header {
    // Within a Hamming nibble the spec's data bits 2/4/6/8 are weights
    // 0x01/0x02/0x04/0x08.
    let b9 = n[3];
    let b11 = n[5];
    let b12 = n[6];
    let b13 = n[7];

    let flags = PageFlags {
        erase: b9 & 0x08 != 0,            // C4
        newsflash: b11 & 0x04 != 0,       // C5
        subtitle: b11 & 0x08 != 0,        // C6
        suppress_header: b12 & 0x01 != 0, // C7
        update: b12 & 0x02 != 0,          // C8
        interrupted: b12 & 0x04 != 0,     // C9
        inhibit_display: b12 & 0x08 != 0, // C10
        magazine_serial: b13 & 0x01 != 0, // C11
    };

    // C12 (nibble bit 0x02) is the MSB, C14 (0x08) the LSB.
    let national = ((b13 & 0x02) << 1) | ((b13 & 0x04) >> 1) | ((b13 & 0x08) >> 3);

    Header { flags, national }
}

/// A fully received teletext page, ready to render.
///
/// Obtain one from [`TeletextDecoder::decode_pes`](super::TeletextDecoder::decode_pes)
/// or [`decode_packet`](super::TeletextDecoder::decode_packet). A page with no
/// received rows (see [`is_empty`](Self::is_empty)) is a signal to clear the
/// display — e.g. from an erase-page header.
#[derive(Debug, Clone)]
pub struct TeletextPage {
    /// The page's address.
    pub page: super::PageNumber,
    /// The header control flags.
    pub flags: PageFlags,
    /// The national character set in force for this page.
    pub charset: NationalCharset,
    /// Presentation timestamp carried by the PES this page completed in (0 when
    /// fed raw packets without timing).
    pub pts: i64,
    /// Raw display codes per row (0x00–0x7F, parity stripped); index 0 is the
    /// header row.
    pub(crate) rows: Box<[[u8; COLUMNS]; ROWS]>,
    /// Which rows were actually received.
    pub(crate) received: [bool; ROWS],
    /// The page header's C12–C14 national-option bits (ordered C12 MSB … C14 LSB),
    /// retained so a later X/28/0 region change can be recombined with the
    /// header's national variant (EN 300 706 §9.4.2).
    pub(crate) national: u8,
    /// Packet X/26 local-enhancement triplets, each tagged with its global order
    /// key (`designation * 13 + index`) so they process in transmission order.
    pub(crate) enhancements: Vec<(u16, Triplet)>,
}

impl TeletextPage {
    pub(crate) fn blank(
        page: super::PageNumber,
        flags: PageFlags,
        charset: NationalCharset,
        pts: i64,
    ) -> Self {
        TeletextPage {
            page,
            flags,
            charset,
            pts,
            rows: Box::new([[0u8; COLUMNS]; ROWS]),
            received: [false; ROWS],
            national: 0,
            enhancements: Vec::new(),
        }
    }

    /// Returns `true` if no display rows were received — a clear-screen signal.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        // Rows 1..24 carry caption content; row 0 is the header.
        self.received[1..].iter().all(|&r| !r)
    }

    /// Returns the page's text content, rows joined by newlines (header row
    /// excluded, trailing spaces trimmed, blank rows skipped).
    #[must_use]
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "teletext_text", level = "trace", skip_all, fields(magazine = self.page.magazine, page = self.page.page))
    )]
    pub fn text(&self) -> String {
        let mut out = String::new();
        self.for_visible_rows(|_row, cells| {
            let line = cells_to_line(cells);
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(trimmed);
            }
        });
        out
    }

    /// Whether any row turns on boxing (a Start Box attribute). Subtitle and
    /// newsflash pages restrict display to boxed regions only when boxing is
    /// actually used; otherwise the whole page is shown (lenient fallback for
    /// non-conformant streams).
    fn has_boxing(&self) -> bool {
        for row in 1..ROWS {
            if !self.received[row] {
                continue;
            }
            // A conformant boxed row carries a *doubled* Start Box; a lone one
            // does not switch the page into box-gated mode.
            let codes = &self.rows[row];
            for col in 0..COLUMNS - 1 {
                if is_start_box(codes[col]) && is_start_box(codes[col + 1]) {
                    return true;
                }
            }
        }
        false
    }

    /// Marks each row that is the lower half of a double-height or double-size
    /// row above it (EN 300 706 §12.2). The doubled characters occupy the row
    /// below, which therefore carries no independent caption text and is skipped
    /// when rendering.
    fn double_height_lower_rows(&self) -> [bool; ROWS] {
        let mut lower = [false; ROWS];
        // Double-height/size codes on rows 1..=22 consume the row below. Skip
        // that lower half so repeated codes cannot suppress further rows.
        let mut row = 1;
        while row <= 22 {
            let triggers = self.received[row]
                && self.rows[row]
                    .iter()
                    .take(COLUMNS)
                    .enumerate()
                    .any(|(col, &c)| consumes_lower_row(c, col));
            if triggers {
                lower[row + 1] = true;
                row += 2;
            } else {
                row += 1;
            }
        }
        lower
    }

    /// Runs the X/26 local-enhancement triplets into a sparse `(row, col) → char`
    /// override grid, or [`None`] when there are no enhancements.
    fn enhancement_grid(&self) -> Option<Box<[[Option<char>; COLUMNS]; ROWS]>> {
        if self.enhancements.is_empty() {
            return None;
        }
        let mut triplets: Vec<(u16, Triplet)> = self.enhancements.clone();
        triplets.sort_by_key(|(k, _)| *k);
        // X/26 placement uses the non-national ("NO_SUBSET") G0 set for diacritic
        // base letters and plain G0 placement.
        Some(place_local_enhancement(
            triplets.iter().map(|(_, t)| *t),
            &NationalCharset::Default.g0_table(),
        ))
    }

    /// Renders each visible body row — received, and not the suppressed lower
    /// half of a double-height row above it — and hands its cells to `f`. The
    /// page-wide setup (box gating, the X/26 override grid, the double-height
    /// suppression map, the G0 table) is computed once here so both `text` and
    /// [`render_regions`] share one definition of which rows show and how.
    fn for_visible_rows(&self, mut f: impl FnMut(usize, &[RenderCell; COLUMNS])) {
        let box_gated = self.flags.is_caption() && self.has_boxing();
        let grid = self.enhancement_grid();
        let lower = self.double_height_lower_rows();
        let g0 = self.charset.g0_table();
        for row in 1..ROWS {
            if !self.received[row] || lower[row] {
                continue;
            }
            let ov = grid.as_ref().map(|g| &g[row]);
            let cells = render_cells(self, &g0, row, box_gated, ov);
            f(row, &cells);
        }
    }
}

/// Whether a display code is a Start Box spacing attribute (EN 300 706 §12.2) —
/// the code that, when doubled, switches a subtitle page into box-gated mode.
/// Decoded through [`charset::decode_spacing_attr`] so the box code is named in
/// exactly one place rather than re-stated as a raw literal here.
fn is_start_box(code: u8) -> bool {
    matches!(
        charset::decode_spacing_attr(code & charset::PARITY_MASK),
        Some((charset::SpacingAttr::StartBox, _))
    )
}

/// Whether a display code in column `col` makes the row below it the suppressed
/// lower half of a double-height/size row (EN 300 706 §12.2). Double Height and
/// Double Size both consume the row below; Double *Width* stays on its own row
/// and does not. Double Size additionally needs a cell to its right, so it is
/// ignored in the last column. Decoded through
/// [`charset::decode_spacing_attr`] so the size codes stay named in one place.
fn consumes_lower_row(code: u8, col: usize) -> bool {
    match charset::decode_spacing_attr(code & charset::PARITY_MASK) {
        Some((charset::SpacingAttr::DoubleHeight, _)) => true,
        Some((charset::SpacingAttr::DoubleSize, _)) => col < COLUMNS - 1,
        _ => false,
    }
}

/// Applies the character-placement subset of EN 300 706 §12.3 X/26 local
/// enhancement: the active-position model with G2 characters (mode 0x0F),
/// diacritic composition (modes 0x10–0x1F) and plain G0 placement (mode 0x09).
/// Colours, sizes, mosaics, DRCS and object invocation are out of scope.
///
/// `g0` is the non-national G0 set, used for the diacritic base letters and
/// mode 0x09.
fn place_local_enhancement(
    triplets: impl Iterator<Item = Triplet>,
    g0: &[char; 96],
) -> Box<[[Option<char>; COLUMNS]; ROWS]> {
    let mut grid = Box::new([[None; COLUMNS]; ROWS]);
    let mut active_row: usize = 0;
    let g0_char = |data: u8| -> char {
        if (0x20..=0x7F).contains(&data) {
            g0[(data - 0x20) as usize]
        } else {
            ' '
        }
    };

    for t in triplets {
        if t.address >= 40 {
            // Row-address group: address 40 → row 24, 41–63 → rows 1–23.
            let row = match t.address - 40 {
                0 => 24,
                r => r as usize,
            };
            match t.mode {
                // Object definitions and the termination marker end local data.
                0x15..=0x17 | 0x1F => break,
                // 0x01 full-row colour and 0x04 set-active-position move the
                // active row to the addressed row.
                0x01 | 0x04 => active_row = row,
                // 0x07 "address display row 0" is valid only at address 0x3F and
                // then targets the (non-rendered) header row 0.
                0x07 if t.address == 0x3F => active_row = 0,
                // Other row modes (full-screen colour, PDC, object invocation)
                // leave the active row untouched.
                _ => {}
            }
            continue;
        }

        // Column-address group: the address is the active column.
        let col = t.address as usize;
        if active_row >= ROWS || col >= COLUMNS {
            continue;
        }
        let placed = match t.mode {
            // G0 character (no diacritic), national set.
            0x09 if t.data >= 0x20 => Some(g0_char(t.data)),
            // G2 supplementary character.
            0x0F if t.data >= 0x20 => Some(charset::g2_char(t.data)),
            // Characters including diacritical marks: accent = mode − 0x10.
            0x10..=0x1F if t.data >= 0x20 => {
                let accent = t.mode - 0x10;
                if accent == 0 {
                    // No diacritic; data 0x2A is the special-case '@'.
                    Some(if t.data == 0x2A { '@' } else { g0_char(t.data) })
                } else {
                    charset::g2_combine(0x40 + accent, g0_char(t.data))
                }
            }
            _ => None,
        };
        if let Some(ch) = placed {
            grid[active_row][col] = Some(ch);
        }
    }
    grid
}

/// One rendered character cell.
#[derive(Clone, Copy)]
struct RenderCell {
    ch: char,
    fg: Color,
    bg: Color,
    flash: bool,
    /// Whether this cell lies inside a box (always `true` when not box-gating).
    shown: bool,
}

/// Per-row presentation state, reset at the start of every row.
struct RowState {
    fg: u8,
    bg: u8,
    mosaic: bool,
    flash: bool,
    conceal: bool,
    hold: bool,
    held: char,
    box_on: bool,
}

impl RowState {
    fn new() -> Self {
        RowState {
            fg: 7, // white
            bg: 0, // black
            mosaic: false,
            flash: false,
            conceal: false,
            hold: false,
            held: ' ',
            box_on: false,
        }
    }
}

/// Renders one row's 40 codes into cells, applying the Level-1 attribute state
/// machine. `box_gated` restricts visible cells to boxed regions; `overrides`
/// carries any X/26-placed characters for this row.
fn render_cells(
    page: &TeletextPage,
    g0: &[char; 96],
    row: usize,
    box_gated: bool,
    overrides: Option<&[Option<char>; COLUMNS]>,
) -> [RenderCell; COLUMNS] {
    let codes = &page.rows[row];
    let mut state = RowState::new();
    let default = RenderCell {
        ch: ' ',
        fg: Color::WHITE,
        bg: Color::BLACK,
        flash: false,
        shown: false,
    };
    let mut cells = [default; COLUMNS];

    for col in 0..COLUMNS {
        let code = codes[col] & 0x7F;
        if let Some((attr, timing)) = charset::decode_spacing_attr(code) {
            if timing == charset::Timing::SetAt {
                apply_attr(&mut state, attr);
            }
            // A spacing attribute shows the held mosaic (graphics + hold) or a
            // space, in the colours now in force.
            let ch = if state.mosaic && state.hold {
                state.held
            } else {
                ' '
            };
            cells[col] = RenderCell {
                ch,
                fg: PALETTE[state.fg as usize],
                bg: PALETTE[state.bg as usize],
                flash: state.flash,
                shown: !box_gated || state.box_on,
            };
            if timing == charset::Timing::SetAfter {
                // Start/End Box act only on double transmission (EN 300 706 §12.2
                // NOTE): require the next cell to repeat the same box code, so a
                // lone stray box code (e.g. from a bit error) can't open or close
                // the box. Other Set-After attributes apply unconditionally.
                let is_box = matches!(
                    attr,
                    charset::SpacingAttr::StartBox | charset::SpacingAttr::EndBox
                );
                let doubled = col + 1 < COLUMNS && (codes[col + 1] & 0x7F) == code;
                if !is_box || doubled {
                    apply_attr(&mut state, attr);
                }
            }
        } else {
            // A displayable character (0x20..=0x7F).
            let glyph = resolve_glyph(code, &state, g0);
            if state.mosaic && is_mosaic_graphic(code) {
                state.held = glyph;
            }
            cells[col] = RenderCell {
                ch: if state.conceal { ' ' } else { glyph },
                fg: PALETTE[state.fg as usize],
                bg: PALETTE[state.bg as usize],
                flash: state.flash,
                shown: !box_gated || state.box_on,
            };
        }

        // An X/26 local enhancement overlays a character at this position,
        // keeping the colours and box state already in force.
        if let Some(ch) = overrides.and_then(|o| o[col]) {
            cells[col].ch = ch;
            if cells[col].ch != ' ' && !box_gated {
                cells[col].shown = true;
            }
        }
    }
    cells
}

/// Applies a decoded spacing attribute to the row state.
fn apply_attr(s: &mut RowState, attr: charset::SpacingAttr) {
    use charset::SpacingAttr::*;
    match attr {
        AlphaColour(c) => {
            s.fg = c;
            if s.mosaic {
                s.held = ' ';
            }
            s.mosaic = false;
            s.conceal = false;
        }
        MosaicColour(c) => {
            s.fg = c;
            if !s.mosaic {
                s.held = ' ';
            }
            s.mosaic = true;
            s.conceal = false;
        }
        Flash => s.flash = true,
        Steady => s.flash = false,
        EndBox => s.box_on = false,
        StartBox => s.box_on = true,
        // Size attributes don't change the extracted text, and per EN 300 706
        // §12.2 a size change is *not* a held-mosaic reset trigger (only a row
        // start or an alpha/mosaic-table change is). The lower half of a
        // double-height/size row is suppressed at render time, not here.
        NormalSize | DoubleHeight | DoubleWidth | DoubleSize => {}
        Conceal => s.conceal = true,
        // Contiguous/separated only matters for separated sextant glyphs, which
        // Unicode can't precompose, so the distinction has no rendered effect.
        ContiguousMosaics | SeparatedMosaics => {}
        Esc => {} // second G0 set toggle: no effect with a single designated set
        BlackBackground => s.bg = 0,
        NewBackground => s.bg = s.fg,
        HoldMosaics => s.hold = true,
        ReleaseMosaics => s.hold = false,
    }
}

/// Resolves a displayable code (0x20..=0x7F) to a glyph in the current mode.
fn resolve_glyph(code: u8, s: &RowState, g0: &[char; 96]) -> char {
    if s.mosaic && is_mosaic_graphic(code) {
        charset::mosaic_char(code)
    } else {
        g0[(code - 0x20) as usize]
    }
}

/// Whether `code` is a block-mosaic graphic (vs a G0 alphanumeric) in graphics
/// mode: the 0x20–0x3F and 0x60–0x7F ranges, excluding the 0x40–0x5F letters.
fn is_mosaic_graphic(code: u8) -> bool {
    (0x20..=0x3F).contains(&code) || (0x60..=0x7F).contains(&code)
}

/// Folds a row's rendered cells to plain text (shown cells only, trailing space
/// kept; the caller trims).
fn cells_to_line(cells: &[RenderCell; COLUMNS]) -> String {
    let mut s = String::with_capacity(COLUMNS);
    for cell in cells {
        s.push(if cell.shown { cell.ch } else { ' ' });
    }
    s
}

/// Builds the styled caption regions for a page: one region holding every
/// non-empty body row, with trailing-blank spans trimmed.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "teletext_render_regions", level = "trace", skip_all, fields(magazine = page.page.magazine, page = page.page.page))
)]
pub(crate) fn render_regions(page: &TeletextPage) -> Vec<CaptionRegion> {
    if page.is_empty() {
        return Vec::new();
    }
    let mut rows = Vec::new();
    page.for_visible_rows(|row, cells| {
        if let Some(spans) = row_spans(cells) {
            rows.push(CaptionRow {
                row: row as u8,
                spans,
            });
        }
    });
    if rows.is_empty() {
        return Vec::new();
    }
    vec![CaptionRegion {
        rows,
        ..Default::default()
    }]
}

/// Groups a row's cells into style spans, dropping leading/trailing blank
/// (not-shown or whitespace) runs. Returns `None` for an all-blank row.
fn row_spans(cells: &[RenderCell; COLUMNS]) -> Option<SpanList> {
    // Find the last shown, non-space cell so we trim trailing blanks.
    let last = (0..COLUMNS)
        .rev()
        .find(|&c| cells[c].shown && cells[c].ch != ' ')?;
    let first = (0..=last)
        .find(|&c| cells[c].shown && cells[c].ch != ' ')
        .unwrap_or(0);

    let mut spans: SpanList = SpanList::new();
    let mut cur: Option<(Color, Color, bool, String)> = None;
    for cell in &cells[first..=last] {
        let ch = if cell.shown { cell.ch } else { ' ' };
        let key = (cell.fg, cell.bg, cell.flash);
        match &mut cur {
            Some((fg, bg, fl, text)) if (*fg, *bg, *fl) == key => text.push(ch),
            _ => {
                if let Some((fg, bg, fl, text)) = cur.take() {
                    spans.push(make_span(fg, bg, fl, text));
                }
                cur = Some((key.0, key.1, key.2, ch.to_string()));
            }
        }
    }
    if let Some((fg, bg, fl, text)) = cur {
        spans.push(make_span(fg, bg, fl, text));
    }
    if spans.is_empty() { None } else { Some(spans) }
}

fn make_span(fg: Color, bg: Color, flash: bool, text: String) -> CaptionSpan {
    CaptionSpan {
        text,
        fg,
        bg,
        flash,
        ..Default::default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::teletext::PageNumber;

    fn page_with_row(codes: &[u8], flags: PageFlags) -> TeletextPage {
        let mut p = TeletextPage::blank(
            PageNumber::new(1, 0x00),
            flags,
            NationalCharset::English,
            0,
        );
        p.received[20] = true;
        for (i, &c) in codes.iter().enumerate().take(COLUMNS) {
            p.rows[20][i] = c;
        }
        p
    }

    #[test]
    fn plain_text_row() {
        let p = page_with_row(b"Hello", PageFlags::default());
        assert_eq!(p.text(), "Hello");
        let regions = render_regions(&p);
        assert_eq!(regions[0].rows[0].row, 20);
        assert_eq!(regions[0].rows[0].spans[0].text, "Hello");
    }

    #[test]
    fn colour_attribute_splits_spans() {
        // 0x02 = green alpha (set-after), then "Hi".
        let mut codes = vec![0x02];
        codes.extend_from_slice(b"Hi");
        let p = page_with_row(&codes, PageFlags::default());
        let regions = render_regions(&p);
        let spans = &regions[0].rows[0].spans;
        // Leading space (the attribute cell) is trimmed; "Hi" is green.
        let hi = spans.iter().find(|s| s.text.contains("Hi")).unwrap();
        assert_eq!(hi.fg, Color::GREEN);
    }

    #[test]
    fn subtitle_box_gating() {
        // Outside-box "XX", doubled Start Box, "Hi", doubled End Box, "YY".
        // Only the boxed "Hi" is shown; text outside the box is gated out.
        let mut codes = vec![b'X', b'X', 0x0B, 0x0B];
        codes.extend_from_slice(b"Hi");
        codes.extend_from_slice(&[0x0A, 0x0A]);
        codes.extend_from_slice(b"YY");
        let flags = PageFlags {
            subtitle: true,
            ..Default::default()
        };
        let p = page_with_row(&codes, flags);
        assert_eq!(p.text(), "Hi");
    }

    #[test]
    fn single_box_code_falls_back_to_full_page() {
        // A lone (non-doubled) Start Box — e.g. from a bit error — must not gate
        // the subtitle to nothing: has_boxing() ignores it, so the whole row is
        // shown and the stray 0x0B renders as a blank cell.
        let mut codes = vec![b'H', b'i', 0x0B];
        codes.extend_from_slice(b"There");
        let flags = PageFlags {
            subtitle: true,
            ..Default::default()
        };
        let p = page_with_row(&codes, flags);
        assert_eq!(p.text(), "Hi There");
    }

    #[test]
    fn held_mosaic_survives_size_change() {
        // A held mosaic must survive a size attribute — including a genuine change
        // of size, not just reinforcement: per EN 300 706 §12.2 a size change is
        // not a held-mosaic reset trigger. 0x17 mosaic-white, 0x1E hold,
        // 0x7F mosaic block (held), 0x0D
        // double-height (size 0→1), 0x1D new-background cell still shows the block.
        let codes = [0x17, 0x1E, 0x7F, 0x0D, 0x1D];
        let p = page_with_row(&codes, PageFlags::default());
        let g0 = p.charset.g0_table();
        let cells = render_cells(&p, &g0, 20, false, None);
        assert_eq!(cells[4].ch, '\u{2588}');
    }

    #[test]
    fn double_height_attribute_occupies_space() {
        // Double height (0x0D, set-after) before text doesn't corrupt it.
        let mut codes = vec![0x0D];
        codes.extend_from_slice(b"Big");
        let p = page_with_row(&codes, PageFlags::default());
        assert_eq!(p.text().trim(), "Big");
    }

    #[test]
    fn double_height_suppresses_lower_row() {
        // A Double Height attribute consumes the row below as the lower half of
        // its characters; that row must not be emitted as independent text.
        let mut p = TeletextPage::blank(
            PageNumber::new(1, 0x00),
            PageFlags::default(),
            NationalCharset::English,
            0,
        );
        p.received[20] = true;
        for (i, &c) in b"\x0DBig line".iter().enumerate() {
            p.rows[20][i] = c; // 0x0D double-height, then text
        }
        p.received[21] = true;
        for (i, &c) in b"lower half".iter().enumerate() {
            p.rows[21][i] = c;
        }
        // Row 21 is the lower half of double-height row 20 → suppressed.
        assert_eq!(p.text(), "Big line");
    }

    #[test]
    fn double_height_does_not_cascade() {
        // Two adjacent double-height rows: row 21 is the lower half of row 20 and
        // is consumed (not re-scanned), so its own 0x0D must not also suppress
        // row 22.
        let mut p = TeletextPage::blank(
            PageNumber::new(1, 0x00),
            PageFlags::default(),
            NationalCharset::English,
            0,
        );
        for (r, text) in [
            (20usize, b"\x0DTop".as_slice()),
            (21, b"\x0Dmid"),
            (22, b"Normal"),
        ] {
            p.received[r] = true;
            for (i, &c) in text.iter().enumerate() {
                p.rows[r][i] = c;
            }
        }
        assert_eq!(p.text(), "Top\nNormal");
    }

    #[test]
    fn double_size_in_last_column_does_not_suppress() {
        // Double Size (0x0F) needs a cell to its right, so in the last column it
        // is ignored and does not consume the row below.
        let mut p = TeletextPage::blank(
            PageNumber::new(1, 0x00),
            PageFlags::default(),
            NationalCharset::English,
            0,
        );
        p.received[20] = true;
        p.rows[20][COLUMNS - 1] = 0x0F; // double-size in the last column only
        p.received[21] = true;
        for (i, &c) in b"Below".iter().enumerate() {
            p.rows[21][i] = c;
        }
        assert_eq!(p.text(), "Below");
    }

    #[test]
    fn empty_page_renders_nothing() {
        let p = TeletextPage::blank(
            PageNumber::new(1, 0x00),
            PageFlags::default(),
            NationalCharset::English,
            0,
        );
        assert!(p.is_empty());
        assert!(render_regions(&p).is_empty());
    }
}
