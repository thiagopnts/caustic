//! The [`Cea608Decoder`]: a CTA-608-E closed-caption state machine.

use crate::Color;
use crate::caption::{CaptionRegion, CaptionRow, CaptionSpan, SpanList};
use core::ops::RangeInclusive;

const COLS: usize = 32;
const ROWS: usize = 15;

/// CEA-608 control codes occupy the lead-byte band 0x10–0x1F (CTA-608-E §8); a
/// lead byte in this band makes the pair a control code rather than text.
const CONTROL_BAND: RangeInclusive<u8> = 0x10..=0x1F;
/// Printable G0 characters occupy the byte band 0x20–0x7F.
const PRINTABLE_BAND: RangeInclusive<u8> = 0x20..=0x7F;
/// The low 3 bits of a control lead byte select the command class (and, with it,
/// the channel and character set) — CTA-608-E §8.
const CMD_CLASS_MASK: u8 = 0x07;

/// The active pen style. Doubles as the per-cell style key when grouping spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Pen {
    fg: Color,
    bg: Color,
    underline: bool,
    italic: bool,
    flash: bool,
}

impl Default for Pen {
    fn default() -> Self {
        Pen {
            fg: Color::WHITE,
            bg: Color::BLACK,
            underline: false,
            italic: false,
            flash: false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Cell {
    ch: char,
    pen: Pen,
}

type Grid = [[Option<Cell>; COLS]; ROWS];

const EMPTY_GRID: Grid = [[None; COLS]; ROWS];

/// A CTA-608-E closed-caption decoder.
///
/// Feed it CEA-608 byte pairs (e.g. from [`extract_captions`](crate::extract_captions))
/// with [`decode`](Self::decode); it returns the current display text whenever
/// it changes. It implements pop-on, roll-up (2/3/4), and paint-on modes with
/// full character-set and styling support, and exposes the styled screen via
/// [`styled_regions`](Self::styled_regions).
///
/// ```
/// use insubs::Cea608Decoder;
///
/// let mut dec = Cea608Decoder::new();
/// assert_eq!(dec.decode(0x14, 0x25), None);                  // RU2: roll-up 2 rows
/// assert_eq!(dec.decode(b'H', b'i').as_deref(), Some("Hi")); // writes a row
/// ```
#[derive(Debug, Clone)]
pub struct Cea608Decoder {
    display: Grid,
    buffer: Grid,
    pen: Pen,
    row: i32,
    col: i32,
    rollup_rows: i32,
    pop_on: bool,
    paint_on: bool,
    last_control: [u8; 2],
    last_was_control: bool,
    last_text: String,
    /// Reusable buffer for building the screen text in `display_text`, kept
    /// across calls so the per-pair refresh doesn't reallocate.
    scratch: String,
}

impl Default for Cea608Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea608Decoder {
    /// Creates a decoder in its initial state (base row, default pen).
    #[must_use]
    pub fn new() -> Self {
        Cea608Decoder {
            display: EMPTY_GRID,
            buffer: EMPTY_GRID,
            pen: Pen::default(),
            row: 14,
            col: 0,
            rollup_rows: 0,
            pop_on: false,
            paint_on: false,
            last_control: [0, 0],
            last_was_control: false,
            last_text: String::new(),
            scratch: String::new(),
        }
    }

    /// Processes one CEA-608 byte pair.
    ///
    /// Returns `Some(text)` with the full current display text when it changed,
    /// or `None` when the pair produced no visible change (buffered pop-on
    /// writes, deduplicated control codes, etc.).
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "cea608_decode",
            level = "trace",
            skip_all,
            fields(row = self.row, column = self.col, rollup_rows = self.rollup_rows)
        )
    )]
    pub fn decode(&mut self, cc1: u8, cc2: u8) -> Option<String> {
        if CONTROL_BAND.contains(&cc1) {
            return self.handle_control(cc1, cc2);
        }

        if PRINTABLE_BAND.contains(&cc1) {
            self.last_was_control = false;
            self.put_char(cea608_char(cc1));
            if PRINTABLE_BAND.contains(&cc2) {
                self.put_char(cea608_char(cc2));
            }
            if self.is_live() {
                return self.display_text();
            }
        }

        None
    }

    /// Returns the current display as a single styled region, preserving
    /// per-character color, italic, underline, and flash. Returns an empty
    /// vector when nothing is on screen.
    #[must_use]
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "cea608_styled_regions", level = "trace", skip_all)
    )]
    pub fn styled_regions(&self) -> Vec<CaptionRegion> {
        let mut rows = Vec::new();
        for r in 0..ROWS {
            let spans = self.row_spans(r);
            if !spans.is_empty() {
                rows.push(CaptionRow {
                    row: r as u8,
                    spans,
                });
            }
        }
        if rows.is_empty() {
            return Vec::new();
        }
        vec![CaptionRegion {
            rows,
            ..Default::default()
        }]
    }

    /// True in modes that write straight to the visible screen (roll-up and
    /// paint-on), where each write re-emits the display immediately. Pop-on
    /// buffers off-screen and is excluded.
    fn is_live(&self) -> bool {
        self.rollup_rows > 0 || self.paint_on
    }

    /// Writes a character at the pen into the active grid and advances the column.
    fn put_char(&mut self, ch: char) {
        if self.row < 0
            || self.row >= ROWS as i32
            || self.col < 0
            || self.col >= COLS as i32
        {
            return;
        }
        let (r, c) = (self.row as usize, self.col as usize);
        let cell = Cell { ch, pen: self.pen };
        if self.pop_on {
            self.buffer[r][c] = Some(cell);
        } else {
            self.display[r][c] = Some(cell);
        }
        self.col += 1;
    }

    fn handle_control(&mut self, cc1: u8, cc2: u8) -> Option<String> {
        let pair = [cc1, cc2];
        // Control codes are doubled in the stream; ignore the immediate repeat.
        if self.last_was_control && pair == self.last_control {
            self.last_was_control = false;
            return None;
        }
        self.last_control = pair;
        self.last_was_control = true;

        match decode_control(cc1, cc2) {
            Cc608Control::Misc(c) => return self.handle_misc_control(c),
            Cc608Control::Tab(offset) => {
                self.col += offset;
                if self.col >= COLS as i32 {
                    self.col = COLS as i32 - 1;
                }
            }
            Cc608Control::Special(c) => {
                // Written directly at the cursor: unlike the extended sets,
                // special characters are NOT preceded by a fall-back standard
                // character, so the column must not back up. Backing up here
                // would clobber the preceding glyph — e.g. the `c` in "você" when
                // `ê` arrives. Per CTA-608-E and ffmpeg.
                self.put_char(cea608_special_char(c));
                return self.live_text();
            }
            Cc608Control::Extended => {
                // The encoder transmits a standard fall-back character first (so
                // legacy decoders show something); back up one column to overwrite
                // it with the extended glyph.
                if self.col > 0 {
                    self.col -= 1;
                }
                self.put_char(cea608_extended_char(cc1, cc2));
                return self.live_text();
            }
            Cc608Control::MidRow(c) => {
                // Mid-row style change — the 0x11 codes, or the white-italic codes
                // (0x2E italic, 0x2F italic + underline) carried on command 0x17.
                // Both set the pen (apply_midrow_style derives the colour and
                // underline from the style bits) and occupy a space cell. Per ffmpeg.
                self.apply_midrow_style(c);
                self.put_char(' ');
                return self.live_text();
            }
            Cc608Control::BgAttr(c) => self.apply_background_attribute(c),
            Cc608Control::StdBgBlack => self.pen.bg = Color::BLACK,
            Cc608Control::Pac => return self.handle_pac(cc1, cc2),
            Cc608Control::None => {}
        }
        None
    }

    /// The refreshed display text in a live (roll-up / paint-on) mode, where each
    /// write is shown immediately, or `None` in pop-on (which buffers off-screen).
    /// Collapses the `if self.is_live() { self.display_text() }` that every
    /// write-and-show control would otherwise repeat.
    fn live_text(&mut self) -> Option<String> {
        if self.is_live() {
            self.display_text()
        } else {
            None
        }
    }

    fn handle_misc_control(&mut self, cc2: u8) -> Option<String> {
        match cc2 {
            0x20 => {
                // RCL — Resume Caption Loading (pop-on).
                self.pop_on = true;
                self.paint_on = false;
                self.rollup_rows = 0;
                None
            }
            0x21 => {
                // BS — Backspace.
                if self.col > 0 {
                    self.col -= 1;
                    self.clear_cell(self.row, self.col);
                }
                if self.is_live() {
                    return self.display_text();
                }
                None
            }
            0x22 | 0x23 => None, // AOF / AON (reserved, no-op)
            0x24 => {
                // DER — Delete to End of Row.
                let (row, start) = (self.row, self.col);
                for c in start..COLS as i32 {
                    self.clear_cell(row, c);
                }
                if self.is_live() {
                    return self.display_text();
                }
                None
            }
            0x25 => self.switch_to_rollup(2),
            0x26 => self.switch_to_rollup(3),
            0x27 => self.switch_to_rollup(4),
            0x28 => {
                // FON — Flash On.
                self.pen.flash = true;
                None
            }
            0x29 => {
                // RDC — Resume Direct Captioning (paint-on).
                self.pop_on = false;
                self.paint_on = true;
                self.rollup_rows = 0;
                None
            }
            0x2A => None, // TR — Text Restart
            0x2B => None, // RTD — Resume Text Display
            0x2C => {
                // EDM — Erase Displayed Memory.
                self.display = EMPTY_GRID;
                if self.paint_on {
                    self.row = 0;
                    self.col = 0;
                }
                self.display_text()
            }
            0x2D => {
                // CR — Carriage Return.
                if self.rollup_rows > 0 {
                    self.scroll_up();
                    self.col = 0;
                    return self.display_text();
                }
                if self.paint_on {
                    if self.row < 14 {
                        self.row += 1;
                    }
                    self.col = 0;
                    return self.display_text();
                }
                None
            }
            0x2E => {
                // ENM — Erase Non-displayed Memory.
                self.buffer = EMPTY_GRID;
                None
            }
            0x2F => {
                // EOC — End of Caption (flip buffer to display).
                core::mem::swap(&mut self.display, &mut self.buffer);
                self.pop_on = true;
                self.paint_on = false;
                self.col = 0;
                self.display_text()
            }
            _ => None,
        }
    }

    fn clear_cell(&mut self, row: i32, col: i32) {
        if row < 0 || row >= ROWS as i32 || col < 0 || col >= COLS as i32 {
            return;
        }
        if self.pop_on {
            self.buffer[row as usize][col as usize] = None;
        } else {
            self.display[row as usize][col as usize] = None;
        }
    }

    fn switch_to_rollup(&mut self, rows: i32) -> Option<String> {
        let was_rollup = self.rollup_rows > 0;
        let mut result = None;

        if !was_rollup {
            self.display = EMPTY_GRID;
            self.buffer = EMPTY_GRID;
            self.row = 14;
            self.col = 0;
            result = self.display_text();
        }

        self.rollup_rows = rows;
        self.pop_on = false;
        self.paint_on = false;
        result
    }

    fn handle_pac(&mut self, cc1: u8, cc2: u8) -> Option<String> {
        let row = decode_pac_row(cc1, cc2);
        if row < 0 || row >= ROWS as i32 {
            return None;
        }

        // In roll-up, a PAC to a new base row relocates the existing rows.
        if self.rollup_rows > 0 && row != self.row {
            let old_base = self.row;
            let old_top = (old_base - self.rollup_rows + 1).max(0);
            let new_top = (row - self.rollup_rows + 1).max(0);

            let mut new_display = EMPTY_GRID;
            for i in 0..self.rollup_rows {
                let src = old_top + i;
                let dst = new_top + i;
                if (0..ROWS as i32).contains(&src) && (0..ROWS as i32).contains(&dst) {
                    new_display[dst as usize] = self.display[src as usize];
                }
            }
            self.display = new_display;
        }

        self.row = row;
        self.pen.underline = cc2 & 0x01 != 0;

        if cc2 & 0x10 != 0 {
            // Indent: 0, 4, 8, … columns; forces white, non-italic.
            let indent = ((cc2 >> 1) & 0x07) as i32 * 4;
            self.col = indent;
            self.pen.fg = Color::WHITE;
            self.pen.italic = false;
        } else {
            self.col = 0;
            (self.pen.fg, self.pen.italic) = pac_color(cc2);
        }

        self.pen.bg = Color::BLACK;
        self.pen.flash = false;
        None
    }

    fn apply_background_attribute(&mut self, cc2: u8) {
        let idx = ((cc2 >> 1) & 0x07) as usize;
        self.pen.bg = CEA608_BG_COLORS[idx];
    }

    fn apply_midrow_style(&mut self, cc2: u8) {
        self.pen.underline = cc2 & 0x01 != 0;
        (self.pen.fg, self.pen.italic) = pac_color(cc2);
        self.pen.flash = false;
    }

    fn scroll_up(&mut self) {
        let base = self.row;
        let top = (base - self.rollup_rows + 1).max(0);
        let mut i = top;
        while i < base {
            self.display[i as usize] = self.display[(i + 1) as usize];
            i += 1;
        }
        if (0..ROWS as i32).contains(&base) {
            self.display[base as usize] = [None; COLS];
        }
    }

    fn display_text(&mut self) -> Option<String> {
        // Build the current screen into the reusable scratch buffer (taken out so
        // the borrow checker lets us read `self.display` while writing it).
        let mut scratch = core::mem::take(&mut self.scratch);
        scratch.clear();
        for r in 0..ROWS {
            let Some(last) = (0..COLS).rev().find(|&c| self.display[r][c].is_some())
            else {
                continue; // empty row, skipped
            };
            if !scratch.is_empty() {
                scratch.push('\n');
            }
            for c in 0..=last {
                scratch.push(self.display[r][c].map_or(' ', |cell| cell.ch));
            }
        }
        if scratch == self.last_text {
            self.scratch = scratch; // unchanged; keep the buffer's capacity
            return None;
        }
        // Move the new text into `last_text` and recycle the old one as scratch.
        core::mem::swap(&mut self.last_text, &mut scratch);
        self.scratch = scratch;
        if self.last_text.is_empty() {
            None
        } else {
            Some(self.last_text.clone())
        }
    }

    fn row_spans(&self, row: usize) -> SpanList {
        let last = match (0..COLS).rev().find(|&c| self.display[row][c].is_some()) {
            Some(c) => c,
            None => return SpanList::new(),
        };

        let mut spans = SpanList::new();
        let mut current: Option<(Pen, String)> = None;

        for c in 0..=last {
            let (ch, pen) = match self.display[row][c] {
                Some(cell) => (cell.ch, cell.pen),
                None => (' ', Pen::default()),
            };

            match &mut current {
                Some((style, text)) if *style == pen => text.push(ch),
                _ => {
                    if let Some((style, text)) = current.take() {
                        spans.push(span_from(style, text));
                    }
                    current = Some((pen, ch.to_string()));
                }
            }
        }
        if let Some((style, text)) = current {
            spans.push(span_from(style, text));
        }
        spans
    }
}

/// `cc2 - TAB_BASE` is the 1–3 column offset carried by a Tab Offset control
/// (TO1/TO2/TO3, cc2 0x21..=0x23).
const TAB_BASE: u8 = 0x20;

/// A decoded CEA-608 control command (CTA-608-E §8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
enum Cc608Control {
    /// Miscellaneous control (RCL/EOC/EDM/roll-up/…): class 4/5, cc2 < 0x40.
    Misc(u8),
    /// Tab offset of 1–3 columns (TO1/TO2/TO3): class 7, cc2 0x21..=0x23.
    Tab(i32),
    /// Special character: class 1, cc2 0x30..=0x3F.
    Special(u8),
    /// Extended character — Spanish/French set 2 or Portuguese/German set 3,
    /// chosen by the command class: class 2/3, cc2 0x20..=0x3F.
    Extended,
    /// Mid-row style change: class 1 cc2 0x20..=0x2F, or the white-italic codes
    /// 0x2E/0x2F carried on class 7.
    MidRow(u8),
    /// Background colour attribute: class 0, cc2 0x20..=0x2F.
    BgAttr(u8),
    /// Standard (black) background: class 7, cc2 0x2D.
    StdBgBlack,
    /// Preamble Address Code (row + base style): cc2 0x40..=0x7F.
    Pac,
    /// Not a recognised control command.
    None,
}

/// Classifies a control byte pair into its [`Cc608Control`] command.
///
/// Miscellaneous control codes take precedence over overlapping low-byte
/// ranges; PAC codes cover the high band (cc2 0x40..=0x7F).
const fn decode_control(cc1: u8, cc2: u8) -> Cc608Control {
    use Cc608Control::*;
    match (cc1 & CMD_CLASS_MASK, cc2) {
        (4 | 5, 0x00..=0x3F) => Misc(cc2),
        (7, 0x21..=0x23) => Tab((cc2 - TAB_BASE) as i32),
        (1, 0x30..=0x3F) => Special(cc2),
        (2 | 3, 0x20..=0x3F) => Extended,
        (1, 0x20..=0x2F) | (7, 0x2E | 0x2F) => MidRow(cc2),
        (0, 0x20..=0x2F) => BgAttr(cc2),
        (7, 0x2D) => StdBgBlack,
        (_, 0x40..=0x7F) => Pac,
        _ => None,
    }
}

fn span_from(pen: Pen, text: String) -> CaptionSpan {
    CaptionSpan {
        text,
        fg: pen.fg,
        bg: pen.bg,
        italic: pen.italic,
        underline: pen.underline,
        flash: pen.flash,
        edge_color: Color::BLACK,
        ..Default::default()
    }
}

/// Decodes the foreground colour and italic flag from a PAC / mid-row style
/// byte's 3 style bits (`(cc2 >> 1) & 7`). Index 7 is white-italic; the rest use
/// the palette and are non-italic. Shared by the PAC and mid-row handlers.
fn pac_color(cc2: u8) -> (Color, bool) {
    let style_idx = ((cc2 >> 1) & 0x07) as usize;
    if style_idx == 7 {
        (Color::WHITE, true)
    } else {
        (CEA608_PAC_COLORS[style_idx], false)
    }
}

/// PAC and mid-row foreground palette, indexed by style bits.
const CEA608_PAC_COLORS: [Color; 8] = [
    Color::WHITE,
    Color::GREEN,
    Color::BLUE,
    Color::CYAN,
    Color::RED,
    Color::YELLOW,
    Color::MAGENTA,
    Color::WHITE,
];

/// Background colour palette: the PAC palette with slot 0 forced to black (a PAC
/// foreground of white maps to a black background).
const CEA608_BG_COLORS: [Color; 8] = {
    let mut c = CEA608_PAC_COLORS;
    c[0] = Color::BLACK;
    c
};

/// Maps a basic G0 byte to its character, applying CTA-608 spec overrides.
fn cea608_char(b: u8) -> char {
    match b {
        0x27 => '\u{2019}', // ’
        0x2A => '\u{00e1}', // á
        0x5C => '\u{00e9}', // é
        0x5E => '\u{00ed}', // í
        0x5F => '\u{00f3}', // ó
        0x60 => '\u{00fa}', // ú
        0x7B => '\u{00e7}', // ç
        0x7C => '\u{00f7}', // ÷
        0x7D => '\u{00d1}', // Ñ
        0x7E => '\u{00f1}', // ñ
        0x7F => '\u{2588}', // █
        _ => b as char,
    }
}

/// Maps a special-character code (`0x30..=0x3F`) to its glyph.
fn cea608_special_char(b: u8) -> char {
    const CHARS: [char; 16] = [
        '\u{00ae}', '\u{00b0}', '\u{00bd}', '\u{00bf}', '\u{2122}', '\u{00a2}',
        '\u{00a3}', '\u{266a}', '\u{00e0}', ' ', '\u{00e8}', '\u{00e2}', '\u{00ea}',
        '\u{00ee}', '\u{00f4}', '\u{00fb}',
    ];
    if (0x30..=0x3F).contains(&b) {
        CHARS[(b - 0x30) as usize]
    } else {
        ' '
    }
}

/// Maps an extended-character pair (Spanish/French set 2, Portuguese/German set
/// 3) to its glyph, or a space when undefined.
fn cea608_extended_char(cc1: u8, cc2: u8) -> char {
    match cc1 & CMD_CLASS_MASK {
        2 => match cc2 {
            0x20 => 'Á',
            0x21 => 'É',
            0x22 => 'Ó',
            0x23 => 'Ú',
            0x24 => 'Ü',
            0x25 => 'ü',
            0x26 => '\u{2018}',
            0x27 => '¡',
            0x28 => '*',
            0x29 => '\u{2019}',
            0x2A => '\u{2014}',
            0x2B => '©',
            0x2C => '\u{2120}',
            0x2D => '\u{2022}',
            0x2E => '\u{201c}',
            0x2F => '\u{201d}',
            0x30 => 'À',
            0x31 => 'Â',
            0x32 => 'Ç',
            0x33 => 'È',
            0x34 => 'Ê',
            0x35 => 'Ë',
            0x36 => 'ë',
            0x37 => 'Î',
            0x38 => 'Ï',
            0x39 => 'ï',
            0x3A => 'Ô',
            0x3B => 'Ù',
            0x3C => 'ù',
            0x3D => 'Û',
            0x3E => '«',
            0x3F => '»',
            _ => ' ',
        },
        3 => match cc2 {
            0x20 => 'Ã',
            0x21 => 'ã',
            0x22 => 'Í',
            0x23 => 'Ì',
            0x24 => 'ì',
            0x25 => 'Ò',
            0x26 => 'ò',
            0x27 => 'Õ',
            0x28 => 'õ',
            0x29 => '{',
            0x2A => '}',
            0x2B => '\\',
            0x2C => '^',
            0x2D => '_',
            0x2E => '|',
            0x2F => '~',
            0x30 => 'Ä',
            0x31 => 'ä',
            0x32 => 'Ö',
            0x33 => 'ö',
            0x34 => 'ß',
            0x35 => '¥',
            0x36 => '¤',
            0x37 => '\u{2502}',
            0x38 => 'Å',
            0x39 => 'å',
            0x3A => 'Ø',
            0x3B => 'ø',
            0x3C => '\u{250c}',
            0x3D => '\u{2510}',
            0x3E => '\u{2514}',
            0x3F => '\u{2518}',
            _ => ' ',
        },
        _ => ' ',
    }
}

/// Decodes the 0-indexed row (0–14) from a Preamble Address Code, per
/// CTA-608-E Table 2. Returns -1 for an invalid code.
fn decode_pac_row(cc1: u8, cc2: u8) -> i32 {
    let row_code = ((cc1 & CMD_CLASS_MASK) << 1) | ((cc2 >> 5) & 0x01);
    const TABLE: [i32; 16] = [10, 10, 0, 1, 2, 3, 11, 12, 13, 14, 4, 5, 6, 7, 8, 9];
    TABLE[row_code as usize]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_control_classifies_representative_codes() {
        use Cc608Control as C;
        assert_eq!(decode_control(0x14, 0x20), C::Misc(0x20)); // RCL
        assert_eq!(decode_control(0x17, 0x21), C::Tab(1)); // TO1
        assert_eq!(decode_control(0x11, 0x39), C::Special(0x39)); // à
        assert_eq!(decode_control(0x12, 0x30), C::Extended); // set 2
        assert_eq!(decode_control(0x11, 0x20), C::MidRow(0x20)); // mid-row
        assert_eq!(decode_control(0x17, 0x2E), C::MidRow(0x2E)); // white italic
        assert_eq!(decode_control(0x10, 0x20), C::BgAttr(0x20)); // background
        assert_eq!(decode_control(0x17, 0x2D), C::StdBgBlack); // standard bg
        assert_eq!(decode_control(0x14, 0x40), C::Pac); // PAC
        assert_eq!(decode_control(0x16, 0x10), C::None); // unrecognised
    }

    /// Verbatim copy of the pre-classifier `handle_control` dispatch, kept as an
    /// independent oracle for the exhaustive equivalence test below. Deliberately
    /// uses raw literals (not the named consts / `decode_control`) so it shares no
    /// code with the implementation it checks.
    fn legacy_handle_control(d: &mut Cea608Decoder, cc1: u8, cc2: u8) -> Option<String> {
        let pair = [cc1, cc2];
        if d.last_was_control && pair == d.last_control {
            d.last_was_control = false;
            return None;
        }
        d.last_control = pair;
        d.last_was_control = true;

        let cmd_class = cc1 & 0x07;

        if (cmd_class == 4 || cmd_class == 5) && cc2 < 0x40 {
            return d.handle_misc_control(cc2);
        }
        if cmd_class == 7 && (0x21..=0x23).contains(&cc2) {
            let offset = (cc2 - 0x20) as i32;
            d.col += offset;
            if d.col >= COLS as i32 {
                d.col = COLS as i32 - 1;
            }
            return None;
        }
        if cmd_class == 1 && (0x30..=0x3F).contains(&cc2) {
            d.put_char(cea608_special_char(cc2));
            if d.is_live() {
                return d.display_text();
            }
            return None;
        }
        if (cmd_class == 2 || cmd_class == 3) && (0x20..=0x3F).contains(&cc2) {
            if d.col > 0 {
                d.col -= 1;
            }
            d.put_char(cea608_extended_char(cc1, cc2));
            if d.is_live() {
                return d.display_text();
            }
            return None;
        }
        if cmd_class == 1 && (0x20..=0x2F).contains(&cc2) {
            d.apply_midrow_style(cc2);
            d.put_char(' ');
            if d.is_live() {
                return d.display_text();
            }
            return None;
        }
        if cmd_class == 7 && (cc2 == 0x2E || cc2 == 0x2F) {
            d.apply_midrow_style(cc2);
            d.put_char(' ');
            if d.is_live() {
                return d.display_text();
            }
            return None;
        }
        if cmd_class == 0 && (0x20..=0x2F).contains(&cc2) {
            d.apply_background_attribute(cc2);
            return None;
        }
        if cmd_class == 7 && cc2 == 0x2D {
            d.pen.bg = Color::BLACK;
            return None;
        }
        if (0x40..=0x7F).contains(&cc2) {
            return d.handle_pac(cc1, cc2);
        }
        None
    }

    #[derive(Clone, Copy, Debug)]
    #[non_exhaustive]
    enum SetupMode {
        RollUp,
        PopOn,
        PaintOn,
    }

    /// A decoder seeded into a mode with a few characters written, so the cursor
    /// is non-zero and both grids hold content — making column back-up, glyph
    /// clobbering and the live-vs-buffered distinction observable in the state.
    fn seeded(mode: SetupMode) -> Cea608Decoder {
        let mut d = Cea608Decoder::new();
        d.row = 14;
        match mode {
            SetupMode::RollUp => d.rollup_rows = 2,
            SetupMode::PopOn => d.pop_on = true,
            SetupMode::PaintOn => d.paint_on = true,
        }
        for ch in ['H', 'e', 'l', 'l', 'o'] {
            d.put_char(ch);
        }
        // Start both copies with a cleared dedup latch so the first control pair
        // isn't swallowed as a repeat.
        d.last_was_control = false;
        d.last_control = [0, 0];
        d
    }

    fn assert_state_eq(a: &Cea608Decoder, b: &Cea608Decoder, ctx: &str) {
        assert_eq!(a.display, b.display, "display {ctx}");
        assert_eq!(a.buffer, b.buffer, "buffer {ctx}");
        assert_eq!(a.pen, b.pen, "pen {ctx}");
        assert_eq!(a.row, b.row, "row {ctx}");
        assert_eq!(a.col, b.col, "col {ctx}");
        assert_eq!(a.rollup_rows, b.rollup_rows, "rollup_rows {ctx}");
        assert_eq!(a.pop_on, b.pop_on, "pop_on {ctx}");
        assert_eq!(a.paint_on, b.paint_on, "paint_on {ctx}");
        assert_eq!(a.last_control, b.last_control, "last_control {ctx}");
        assert_eq!(
            a.last_was_control, b.last_was_control,
            "last_was_control {ctx}"
        );
        assert_eq!(a.last_text, b.last_text, "last_text {ctx}");
    }

    /// The classifier-based `handle_control` must be byte-for-byte equivalent to
    /// the old if-ladder for EVERY control pair (cc1 in the control band, every
    /// cc2) in every mode — same returned text and same resulting decoder state.
    /// This pins the precedence the classifier must preserve and the mid-row
    /// arm merge.
    #[test]
    fn classifier_matches_legacy_dispatch_exhaustively() {
        for mode in [SetupMode::RollUp, SetupMode::PopOn, SetupMode::PaintOn] {
            for cc1 in CONTROL_BAND {
                for cc2 in 0x00u8..=0xFF {
                    let mut old = seeded(mode);
                    let mut new = seeded(mode);
                    let ro = legacy_handle_control(&mut old, cc1, cc2);
                    let rn = new.handle_control(cc1, cc2);
                    let ctx = format!("mode={mode:?} cc1={cc1:#04x} cc2={cc2:#04x}");
                    assert_eq!(ro, rn, "return {ctx}");
                    assert_state_eq(&old, &new, &ctx);
                }
            }
        }
    }

    #[test]
    fn printable_chars_in_rollup() {
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25); // RU2
        dec.decode(0x14, 0x25); // duplicate, deduped
        assert_eq!(dec.decode(b'H', b'e').as_deref(), Some("He"));
        assert_eq!(dec.decode(b'l', b'l').as_deref(), Some("Hell"));
        assert_eq!(dec.decode(b'o', 0).as_deref(), Some("Hello"));
    }

    #[test]
    fn special_chars() {
        let cases = [
            (0x27u8, '\u{2019}'),
            (0x2A, 'á'),
            (0x5C, 'é'),
            (0x7D, 'Ñ'),
            (0x7E, 'ñ'),
        ];
        for (input, want) in cases {
            let mut dec = Cea608Decoder::new();
            dec.decode(0x14, 0x25); // RU2
            assert_eq!(
                dec.decode(input, 0).as_deref(),
                Some(want.to_string().as_str())
            );
        }
    }

    #[test]
    fn control_code_dedup() {
        let mut dec = Cea608Decoder::new();
        assert_eq!(dec.decode(0x14, 0x25), None);
        assert_eq!(dec.decode(0x14, 0x25), None);
    }

    #[test]
    fn pop_on_buffers_until_eoc() {
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x20); // RCL
        assert_eq!(dec.decode(b'T', b'e'), None); // buffered, not shown
        dec.decode(b's', b't');
        assert_eq!(dec.decode(0x14, 0x2F).as_deref(), Some("Test")); // EOC
    }

    #[test]
    fn pac_row_table_matches_spec() {
        // 0x14,0x40 selects the base row (row 14, 0-indexed) per Table 2.
        assert_eq!(decode_pac_row(0x14, 0x40), 13);
        assert_eq!(decode_pac_row(0x10, 0x40), 10);
    }

    /// A special character (0x11, 0x30–0x3F) is written at the cursor without
    /// backing up, so it never clobbers the preceding glyph. Regression test
    /// for Portuguese captions where `à`/`ê`/`â`/… ate the prior letter.
    #[test]
    fn special_char_does_not_consume_preceding() {
        // "você": the `ê` is special char 0x3C. It must land after the `c`,
        // not overwrite it.
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25); // RU2
        dec.decode(b'v', b'o');
        dec.decode(b'c', 0);
        assert_eq!(dec.decode(0x11, 0x3C).as_deref(), Some("você"));

        // "três": special `ê`, then a trailing `s`.
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25);
        dec.decode(b't', b'r');
        dec.decode(0x11, 0x3C); // ê
        assert_eq!(dec.decode(b's', 0).as_deref(), Some("três"));
    }

    /// Bare, doubled special characters (as a real broadcast transmits them,
    /// with no fall-back filler) render side by side.
    #[test]
    fn consecutive_special_chars_render_side_by_side() {
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25); // RU2
        assert_eq!(dec.decode(0x11, 0x38).as_deref(), Some("à")); // à
        assert_eq!(dec.decode(0x11, 0x38), None); // doubled, deduped
        assert_eq!(dec.decode(0x11, 0x3C).as_deref(), Some("àê")); // ê
        assert_eq!(dec.decode(0x11, 0x3C), None); // doubled, deduped
    }

    /// An extended-set character (0x12/0x13, 0x20–0x3F) *does* back up: the
    /// encoder sends a fall-back standard character first, which the extended
    /// glyph replaces. Guards against the special-char fix over-reaching.
    #[test]
    fn extended_char_replaces_fallback() {
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25); // RU2
        dec.decode(b'A', 0); // fall-back standard char
        // 0x12,0x30 → À (extended Spanish/French set 2): overwrites the `A`.
        assert_eq!(dec.decode(0x12, 0x30).as_deref(), Some("À"));

        // Portuguese set 3: fall-back `a`, then ã (0x13,0x21) replaces it.
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25);
        dec.decode(b'a', 0);
        assert_eq!(dec.decode(0x13, 0x21).as_deref(), Some("ã"));
    }

    /// The white-italic mid-row codes carried on command 0x17 (0x2E italic,
    /// 0x2F italic+underline) set the pen and occupy a space cell, just like
    /// the 0x11 mid-row codes. Previously they fell through and were dropped.
    #[test]
    fn italic_midrow_on_0x17_carrier() {
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25); // RU2
        dec.decode(b'A', b'B');
        // 0x17,0x2E: white-italic mid-row — writes a space and flips italic on.
        assert_eq!(dec.decode(0x17, 0x2E).as_deref(), Some("AB ")); // space cell
        dec.decode(b'C', 0);
        let region = &dec.styled_regions()[0];
        let spans = &region.rows[0].spans;
        // The `C` after the mid-row code is white italic, not underlined.
        let last = spans.last().unwrap();
        assert!(last.text.ends_with('C'));
        assert!(last.italic);
        assert!(!last.underline);

        // 0x17,0x2F additionally turns on underline.
        let mut dec = Cea608Decoder::new();
        dec.decode(0x14, 0x25);
        dec.decode(b'X', 0);
        dec.decode(0x17, 0x2F);
        dec.decode(b'Y', 0);
        let region = &dec.styled_regions()[0];
        let last = region.rows[0].spans.last().unwrap();
        assert!(last.text.ends_with('Y'));
        assert!(last.italic);
        assert!(last.underline);
    }
}
