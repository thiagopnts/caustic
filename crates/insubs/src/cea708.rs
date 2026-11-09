//! The CEA-708 model: [`Cea708Service`] (the windowed state machine),
//! [`Cea708Decoder`] (DTVCC packet assembly + decode), and the DTVCC packet
//! helpers.

use crate::Color;
use crate::caption::{CaptionRegion, CaptionRow, CaptionSpan, SpanList};
use crate::extract::DtvccPair;
use crate::style::{
    AnchorId, BorderType, DisplayEffect, EdgeType, FontTag, Justification, Opacity,
    PenOffset, PenSize, PrintDirection, ScrollDirection,
};
use core::ops::RangeInclusive;

const MAX_ROWS: usize = 16;
const MAX_COLS: usize = 42;

/// A CEA-708 window row index/count occupies the low 4 bits of its byte (0–15);
/// a column index/count occupies the low 6 bits (0–63). Shared by the pen-location
/// (SPL) and define-window (DFx) parsers.
const ROW_FIELD_MASK: u8 = 0x0F;
const COL_FIELD_MASK: u8 = 0x3F;

// The four CEA-708 code spaces a service block dispatches into (CEA-708 §7.1):
// C0 control (0x00–0x1F), G0 text (0x20–0x7F), C1 commands (0x80–0x9F) and
// G1 text (0xA0–0xFF, the implicit remainder).
const C0_LAST: u8 = 0x1F;
const G0_BAND: RangeInclusive<u8> = 0x20..=0x7F;
const C1_BAND: RangeInclusive<u8> = 0x80..=0x9F;

// C0 control codes (CEA-708 §7.1.4). Codes are 1 byte (0x00–0x0F), 2 bytes
// (0x10–0x17, where 0x10 = EXT1) or 3 bytes (0x18–0x1F, where 0x18 = P16).
const C0_ETX: u8 = 0x03; // end of text
const C0_BS: u8 = 0x08; // backspace
const C0_FF: u8 = 0x0C; // form feed — clear the window
const C0_CR: u8 = 0x0D; // carriage return
const C0_HCR: u8 = 0x0E; // horizontal carriage return
const C0_SINGLE_HI: u8 = 0x0F; // top of the single-byte C0 range
const EXT1: u8 = 0x10; // escape into the G2/G3 extended sets
const C0_TWO_BYTE_LO: u8 = 0x11; // 2-byte C0 codes (past EXT1)
const C0_TWO_BYTE_HI: u8 = 0x17;
const P16: u8 = 0x18; // a 16-bit character follows
const C0_THREE_BYTE_LO: u8 = 0x19; // 3-byte C0 codes (past P16)
const C0_THREE_BYTE_HI: u8 = 0x1F;

// C1 commands (CEA-708 §8.10): window control plus pen/attribute setting.
const CW0: u8 = 0x80; // set current window 0..=7
const CW7: u8 = 0x87;
const CLW: u8 = 0x88; // clear windows
const DSW: u8 = 0x89; // display windows
const HDW: u8 = 0x8A; // hide windows
const TGW: u8 = 0x8B; // toggle windows
const DLW: u8 = 0x8C; // delete windows
const DLY: u8 = 0x8D; // delay
const DLC: u8 = 0x8E; // delay cancel
const RST: u8 = 0x8F; // reset
const SPA: u8 = 0x90; // set pen attributes
const SPC: u8 = 0x91; // set pen color
const SPL: u8 = 0x92; // set pen location
const C1_RESERVED_LO: u8 = 0x93;
const C1_RESERVED_HI: u8 = 0x96;
const SWA: u8 = 0x97; // set window attributes
const DF0: u8 = 0x98; // define window 0..=7
const DF7: u8 = 0x9F;

// Single-bit attribute flags within the SPA / SWA / DFx parameter bytes. The
// multi-bit fields beside them are decoded by the style.rs `From<u8>` enums, so
// only these standalone flag positions need naming.
const SPA_UNDERLINE: u8 = 0x40; // SPA byte 2, bit 6
const SPA_ITALIC: u8 = 0x80; // SPA byte 2, bit 7
const SWA_WORD_WRAP: u8 = 0x40; // SWA byte 3, bit 6
const DF_VISIBLE: u8 = 0x20; // DFx byte 0, bit 5
const DF_REL_TOGGLE: u8 = 0x80; // DFx byte 1, bit 7 — anchor coords are relative

/// Per-character style. Doubles as the grouping key when building spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PenStyle {
    italic: bool,
    underline: bool,
    fg: Color,
    bg: Color,
    fg_opacity: Opacity,
    bg_opacity: Opacity,
    edge_color: Color,
    edge_type: EdgeType,
    pen_size: PenSize,
    font: FontTag,
    offset: PenOffset,
}

impl Default for PenStyle {
    fn default() -> Self {
        PenStyle {
            italic: false,
            underline: false,
            fg: Color::WHITE,
            bg: Color::BLACK,
            fg_opacity: Opacity::Solid,
            bg_opacity: Opacity::Solid,
            edge_color: Color::BLACK,
            edge_type: EdgeType::None,
            pen_size: PenSize::Standard,
            font: FontTag::Default,
            offset: PenOffset::Normal,
        }
    }
}

/// Never-written cells use small, subscript text when forming gap spans,
/// unlike a freshly reset pen.
const GAP_STYLE: PenStyle = PenStyle {
    italic: false,
    underline: false,
    fg: Color::WHITE,
    bg: Color::BLACK,
    fg_opacity: Opacity::Solid,
    bg_opacity: Opacity::Solid,
    edge_color: Color::BLACK,
    edge_type: EdgeType::None,
    pen_size: PenSize::Small,
    font: FontTag::Default,
    offset: PenOffset::Subscript,
};

#[derive(Debug, Clone, Copy, Default)]
struct Pen {
    row: i32,
    col: i32,
    style: PenStyle,
}

#[derive(Debug, Clone, Copy)]
struct Cell {
    ch: char,
    style: PenStyle,
}

type Memory = [[Option<Cell>; MAX_COLS]; MAX_ROWS];
const EMPTY_MEMORY: Memory = [[None; MAX_COLS]; MAX_ROWS];

/// One of the eight CEA-708 caption windows.
#[derive(Debug, Clone)]
struct Window {
    memory: Box<Memory>,
    pen: Pen,
    visible: bool,
    defined: bool,
    row_count: i32,
    col_count: i32,
    anchor_v: i32,
    anchor_h: i32,
    anchor_id: AnchorId,
    relative_toggle: bool,
    justify: Justification,
    priority: i32,
    fill_color: Color,
    fill_opacity: Opacity,
    border_color: Color,
    border_type: BorderType,
    word_wrap: bool,
    print_direction: PrintDirection,
    scroll_direction: ScrollDirection,
    display_effect: DisplayEffect,
    content_id: u64,
    was_hidden: bool,
}

impl Window {
    fn new() -> Self {
        Window {
            memory: Box::new(EMPTY_MEMORY),
            pen: Pen::default(),
            visible: false,
            defined: false,
            row_count: 0,
            col_count: 0,
            anchor_v: 0,
            anchor_h: 0,
            anchor_id: AnchorId::UpperLeft,
            relative_toggle: false,
            justify: Justification::Left,
            priority: 0,
            fill_color: Color::BLACK,
            fill_opacity: Opacity::Solid,
            border_color: Color::BLACK,
            border_type: BorderType::None,
            word_wrap: false,
            print_direction: PrintDirection::LeftToRight,
            scroll_direction: ScrollDirection::LeftToRight,
            display_effect: DisplayEffect::Snap,
            content_id: 0,
            was_hidden: false,
        }
    }

    fn reset_memory(&mut self) {
        *self.memory = EMPTY_MEMORY;
        self.pen.row = 0;
        self.pen.col = 0;
    }

    fn reset_pen(&mut self) {
        self.pen = Pen::default();
    }

    fn set_character(&mut self, ch: char) {
        if self.was_hidden {
            self.reset_memory();
            self.was_hidden = false;
        }
        if self.pen.row < 0
            || self.pen.row >= self.row_count
            || self.pen.col < 0
            || self.pen.col >= self.col_count
        {
            return;
        }
        let (r, c) = (self.pen.row as usize, self.pen.col as usize);
        self.memory[r][c] = Some(Cell {
            ch,
            style: self.pen.style,
        });
        self.pen.col += 1;
        self.content_id += 1;
    }

    fn backspace(&mut self) {
        if self.pen.col <= 0 && self.pen.row <= 0 {
            return;
        }
        if self.pen.col <= 0 {
            self.pen.col = self.col_count - 1;
            self.pen.row -= 1;
        } else {
            self.pen.col -= 1;
        }
        if self.pen.row >= 0
            && self.pen.row < MAX_ROWS as i32
            && self.pen.col >= 0
            && self.pen.col < MAX_COLS as i32
        {
            self.memory[self.pen.row as usize][self.pen.col as usize] = None;
        }
    }

    fn carriage_return(&mut self) {
        if self.pen.row + 1 >= self.row_count {
            for r in 1..self.row_count {
                let tmp = self.memory[r as usize];
                self.memory[(r - 1) as usize] = tmp;
            }
            if self.row_count >= 1 {
                self.memory[(self.row_count - 1) as usize] = [None; MAX_COLS];
            }
            self.pen.col = 0;
            return;
        }
        self.pen.row += 1;
        self.pen.col = 0;
    }

    fn horizontal_carriage_return(&mut self) {
        if self.pen.row >= 0 && self.pen.row < MAX_ROWS as i32 {
            self.memory[self.pen.row as usize] = [None; MAX_COLS];
        }
        self.pen.col = 0;
    }

    fn text(&self) -> String {
        let mut first_row = -1i32;
        let mut last_row = -1i32;
        for r in 0..self.row_count {
            for c in 0..self.col_count {
                if self.memory[r as usize][c as usize].is_some() {
                    if first_row < 0 {
                        first_row = r;
                    }
                    last_row = r;
                    break;
                }
            }
        }
        if first_row < 0 {
            return String::new();
        }

        let mut result = String::new();
        for r in first_row..=last_row {
            if r > first_row {
                result.push('\n');
            }
            let row = r as usize;
            let last = match (0..self.col_count as usize)
                .rev()
                .find(|&c| self.memory[row][c].is_some())
            {
                Some(c) => c,
                None => continue,
            };
            for c in 0..=last {
                match self.memory[row][c] {
                    Some(cell) => result.push(cell.ch),
                    None => result.push(' '),
                }
            }
        }
        result
    }

    fn styled_rows(&self) -> Vec<CaptionRow> {
        let mut rows = Vec::new();
        for r in 0..self.row_count as usize {
            let spans = self.row_spans(r);
            if !spans.is_empty() {
                rows.push(CaptionRow {
                    row: r as u8,
                    spans,
                });
            }
        }
        rows
    }

    fn row_spans(&self, row: usize) -> SpanList {
        let last = match (0..self.col_count as usize)
            .rev()
            .find(|&c| self.memory[row][c].is_some())
        {
            Some(c) => c,
            None => return SpanList::new(),
        };

        let mut spans = SpanList::new();
        let mut current: Option<(PenStyle, String)> = None;

        for c in 0..=last {
            let (ch, style) = match self.memory[row][c] {
                Some(cell) => (cell.ch, cell.style),
                None => (' ', GAP_STYLE),
            };
            match &mut current {
                Some((s, text)) if *s == style => text.push(ch),
                _ => {
                    if let Some((s, text)) = current.take() {
                        spans.push(span_from(s, text));
                    }
                    current = Some((style, ch.to_string()));
                }
            }
        }
        if let Some((s, text)) = current {
            spans.push(span_from(s, text));
        }
        spans
    }
}

fn span_from(style: PenStyle, text: String) -> CaptionSpan {
    CaptionSpan {
        text,
        fg: style.fg,
        bg: style.bg,
        fg_opacity: style.fg_opacity,
        bg_opacity: style.bg_opacity,
        italic: style.italic,
        underline: style.underline,
        flash: false,
        pen_size: style.pen_size,
        font: style.font,
        offset: style.offset,
        edge_type: style.edge_type,
        edge_color: style.edge_color,
    }
}

/// A CTA-708-E caption service state machine.
///
/// It manages up to eight independent caption windows with full attribute
/// support. Feed it DTVCC service blocks with [`process_block`](Self::process_block);
/// read the combined visible text with [`display_text`](Self::display_text) or
/// the full styled output with [`styled_regions`](Self::styled_regions). Most
/// callers will use the higher-level [`Cea708Decoder`], which handles packet
/// assembly and routing to service 1.
#[derive(Debug, Clone)]
pub struct Cea708Service {
    windows: [Window; 8],
    current_win: usize,
    last_text: String,
    last_content_id: [u64; 8],
}

impl Default for Cea708Service {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708Service {
    /// Creates a service with no windows defined.
    #[must_use]
    pub fn new() -> Self {
        Cea708Service {
            windows: core::array::from_fn(|_| Window::new()),
            current_win: 0,
            last_text: String::new(),
            last_content_id: [0; 8],
        }
    }

    /// Processes one DTVCC service block, returning `true` if the visible
    /// content may have changed.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "cea708_process_block",
            level = "trace",
            skip_all,
            fields(bytes = data.len(), window = self.current_win)
        )
    )]
    pub fn process_block(&mut self, data: &[u8]) -> bool {
        let mut changed = false;
        let mut i = 0;
        while i < data.len() {
            let b = data[i];
            if G0_BAND.contains(&b) {
                self.handle_g0(b);
                changed = true;
                i += 1;
            } else if b <= C0_LAST {
                let (n, ch) = self.handle_c0(&data[i..]);
                changed |= ch;
                i += n;
            } else if C1_BAND.contains(&b) {
                let (n, ch) = self.handle_c1(&data[i..]);
                changed |= ch;
                i += n;
            } else {
                self.handle_g1(b); // G1 text (0xA0..=0xFF)
                changed = true;
                i += 1;
            }
        }
        changed
    }

    /// Returns the combined visible text from all windows if it changed since
    /// the last call, otherwise `None`.
    pub fn display_text(&mut self) -> Option<String> {
        let mut text = String::new();
        for i in 0..8 {
            let w = &self.windows[i];
            if !w.visible || !w.defined {
                continue;
            }
            if w.content_id == self.last_content_id[i] {
                continue;
            }
            let wt = w.text();
            if !wt.is_empty() {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&wt);
            }
        }

        if !text.is_empty() && text != self.last_text {
            self.last_text = text.clone();
            for i in 0..8 {
                self.last_content_id[i] = self.windows[i].content_id;
            }
            return Some(text);
        }

        if text.is_empty() && !self.last_text.is_empty() {
            let any_changed = (0..8).any(|i| {
                let w = &self.windows[i];
                w.visible && w.defined && w.content_id != self.last_content_id[i]
            });
            if any_changed {
                self.last_text.clear();
                for i in 0..8 {
                    self.last_content_id[i] = self.windows[i].content_id;
                }
            }
        }

        None
    }

    /// Returns one [`CaptionRegion`] per visible window, with full styling and
    /// window attributes preserved.
    #[must_use]
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "cea708_styled_regions", level = "trace", skip_all)
    )]
    pub fn styled_regions(&self) -> Vec<CaptionRegion> {
        let mut regions = Vec::new();
        for i in 0..8 {
            let w = &self.windows[i];
            if !w.visible || !w.defined {
                continue;
            }
            let rows = w.styled_rows();
            if rows.is_empty() {
                continue;
            }
            regions.push(CaptionRegion {
                id: i as u8,
                justify: w.justify,
                scroll_direction: w.scroll_direction,
                print_direction: w.print_direction,
                word_wrap: w.word_wrap,
                fill_color: w.fill_color,
                fill_opacity: w.fill_opacity,
                border_color: w.border_color,
                border_type: w.border_type,
                anchor_v: w.anchor_v as u8,
                anchor_h: w.anchor_h as u8,
                anchor_id: w.anchor_id,
                relative_toggle: w.relative_toggle,
                priority: w.priority as u8,
                rows,
            });
        }
        regions
    }

    fn handle_g0(&mut self, b: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        if b == 0x7F {
            w.set_character('\u{266a}'); // ♪
        } else {
            w.set_character(b as char);
        }
    }

    fn handle_g1(&mut self, b: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        w.set_character(b as char); // Latin-1: byte value is the code point
    }

    fn handle_c0(&mut self, data: &[u8]) -> (usize, bool) {
        let b = data[0];
        match b {
            0x00 => (1, false), // NUL
            C0_ETX => (1, true),
            C0_BS => {
                let w = &mut self.windows[self.current_win];
                if w.defined {
                    w.backspace();
                }
                (1, true)
            }
            C0_FF => {
                let w = &mut self.windows[self.current_win];
                if w.defined {
                    w.reset_memory();
                }
                (1, true)
            }
            C0_CR => {
                let w = &mut self.windows[self.current_win];
                if w.defined {
                    w.carriage_return();
                }
                (1, true)
            }
            C0_HCR => {
                let w = &mut self.windows[self.current_win];
                if w.defined {
                    w.horizontal_carriage_return();
                }
                (1, true)
            }
            0x01..=C0_SINGLE_HI => (1, false), // other single-byte C0 codes
            EXT1 => self.handle_ext1(data),
            C0_TWO_BYTE_LO..=C0_TWO_BYTE_HI => {
                if data.len() < 2 {
                    (data.len(), false)
                } else {
                    (2, false)
                }
            }
            P16 => {
                // A 16-bit code point follows.
                if data.len() < 3 {
                    return (data.len(), false);
                }
                let code_point = ((data[1] as u32) << 8) | data[2] as u32;
                let w = &mut self.windows[self.current_win];
                if code_point >= 0x20
                    && w.defined
                    && let Some(ch) = char::from_u32(code_point)
                {
                    w.set_character(ch);
                    return (3, true);
                }
                (3, false)
            }
            C0_THREE_BYTE_LO..=C0_THREE_BYTE_HI => {
                if data.len() < 3 {
                    (data.len(), false)
                } else {
                    (3, false)
                }
            }
            _ => (1, false),
        }
    }

    fn handle_ext1(&mut self, data: &[u8]) -> (usize, bool) {
        if data.len() < 2 {
            return (data.len(), false);
        }
        let ext = data[1];
        match ext {
            0x00..=0x1F => {
                let extra = match ext {
                    0x00..=0x07 => 0,
                    0x08..=0x0F => 1,
                    0x10..=0x17 => 2,
                    _ => 3,
                };
                let total = 2 + extra;
                if data.len() < total {
                    (data.len(), false)
                } else {
                    (total, false)
                }
            }
            0x20..=0x7F => {
                let w = &mut self.windows[self.current_win];
                if !w.defined {
                    return (2, false);
                }
                match g2_char(ext) {
                    Some(ch) => w.set_character(ch),
                    None => w.set_character('_'),
                }
                (2, true)
            }
            0x80..=0x9F => {
                let extra = if ext <= 0x87 { 4 } else { 5 };
                let total = 2 + extra;
                if data.len() < total {
                    (data.len(), false)
                } else {
                    (total, false)
                }
            }
            _ => {
                // G3 set.
                let w = &mut self.windows[self.current_win];
                if w.defined {
                    if ext == 0xA0 {
                        w.set_character('\u{1F4AC}'); // 💬 the standard CC icon
                    } else {
                        w.set_character('_');
                    }
                    (2, true)
                } else {
                    (2, false)
                }
            }
        }
    }

    /// Applies `f` to each defined window selected by the bitmap in `data[1]`,
    /// consuming 2 bytes. `base` seeds the change flag (`true` for commands that
    /// always report a change); each window's own result is OR-ed onto it. Shared
    /// by the CLW/DSW/HDW/TGW window-set commands.
    fn for_each_window_in(
        &mut self,
        data: &[u8],
        base: bool,
        mut f: impl FnMut(&mut Window) -> bool,
    ) -> (usize, bool) {
        if data.len() < 2 {
            return (data.len(), false);
        }
        let bm = data[1];
        let mut changed = base;
        for i in 0..8 {
            if bm & (1u8 << i) != 0 && self.windows[i].defined {
                changed |= f(&mut self.windows[i]);
            }
        }
        (2, changed)
    }

    fn handle_c1(&mut self, data: &[u8]) -> (usize, bool) {
        let b = data[0];
        match b {
            CW0..=CW7 => {
                // Set the current window.
                let win = (b - CW0) as usize;
                if self.windows[win].defined {
                    self.current_win = win;
                }
                (1, false)
            }
            CLW => self.for_each_window_in(data, true, |w| {
                w.reset_memory();
                false
            }),
            DSW => self.for_each_window_in(data, false, |w| {
                let became_visible = !w.visible;
                w.visible = true;
                became_visible
            }),
            HDW => self.for_each_window_in(data, false, |w| {
                w.was_hidden = true;
                let was_visible = w.visible;
                w.visible = false;
                was_visible
            }),
            TGW => self.for_each_window_in(data, true, |w| {
                if w.visible {
                    w.was_hidden = true;
                }
                w.visible = !w.visible;
                false
            }),
            DLW => {
                // Delete windows.
                if data.len() < 2 {
                    return (data.len(), false);
                }
                let bm = data[1];
                for i in 0..8 {
                    if bm & (1u8 << i) != 0 {
                        self.windows[i] = Window::new();
                    }
                }
                (2, true)
            }
            DLY => {
                if data.len() < 2 {
                    (data.len(), false)
                } else {
                    (2, false)
                }
            }
            DLC => (1, false),
            RST => {
                // Reset everything.
                for i in 0..8 {
                    self.windows[i] = Window::new();
                }
                self.current_win = 0;
                (1, true)
            }
            SPA => {
                if data.len() < 3 {
                    return (data.len(), false);
                }
                self.handle_spa(data[1], data[2]);
                (3, false)
            }
            SPC => {
                if data.len() < 4 {
                    return (data.len(), false);
                }
                self.handle_spc(data[1], data[2], data[3]);
                (4, false)
            }
            SPL => {
                if data.len() < 3 {
                    return (data.len(), false);
                }
                self.handle_spl(data[1], data[2]);
                (3, false)
            }
            C1_RESERVED_LO..=C1_RESERVED_HI => (1, false),
            SWA => {
                if data.len() < 5 {
                    return (data.len(), false);
                }
                self.handle_swa(data[1], data[2], data[3], data[4]);
                (5, false)
            }
            DF0..=DF7 => {
                // Define a window.
                if data.len() < 7 {
                    return (data.len(), false);
                }
                let win = (b - DF0) as usize;
                self.handle_define_window(win, &data[1..7]);
                (7, true)
            }
            _ => (1, false),
        }
    }

    fn handle_spa(&mut self, b1: u8, b2: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        w.pen.style.pen_size = PenSize::from(b1 & 0x03);
        w.pen.style.offset = PenOffset::from((b1 >> 2) & 0x03);
        w.pen.style.font = FontTag::from(b2 & 0x07);
        w.pen.style.edge_type = EdgeType::from((b2 >> 3) & 0x07);
        w.pen.style.underline = b2 & SPA_UNDERLINE != 0;
        w.pen.style.italic = b2 & SPA_ITALIC != 0;
    }

    fn handle_spc(&mut self, b1: u8, b2: u8, b3: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        w.pen.style.fg_opacity = color_opacity(b1);
        w.pen.style.fg = cea708_color(b1);
        w.pen.style.bg_opacity = color_opacity(b2);
        w.pen.style.bg = cea708_color(b2);
        w.pen.style.edge_color = cea708_color(b3);
    }

    fn handle_spl(&mut self, b1: u8, b2: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        let mut row = (b1 & ROW_FIELD_MASK) as i32;
        let mut col = (b2 & COL_FIELD_MASK) as i32;
        if row >= w.row_count {
            row = w.row_count - 1;
        }
        if col >= w.col_count {
            col = w.col_count - 1;
        }
        w.pen.row = row;
        w.pen.col = col;
    }

    fn handle_swa(&mut self, b1: u8, b2: u8, b3: u8, b4: u8) {
        let w = &mut self.windows[self.current_win];
        if !w.defined {
            return;
        }
        w.fill_opacity = color_opacity(b1);
        w.fill_color = cea708_color(b1);
        let bt0 = (b2 >> 6) & 0x03;
        w.border_color = cea708_color(b2);
        w.justify = Justification::from(b3 & 0x03);
        w.scroll_direction = ScrollDirection::from((b3 >> 2) & 0x03);
        w.print_direction = PrintDirection::from((b3 >> 4) & 0x03);
        w.word_wrap = b3 & SWA_WORD_WRAP != 0;
        let bt1 = b4 & 0x01;
        w.display_effect = DisplayEffect::from((b4 >> 6) & 0x03);
        w.border_type = BorderType::from((bt1 << 2) | bt0);
    }

    fn handle_define_window(&mut self, win: usize, b: &[u8]) {
        let already_defined = self.windows[win].defined;

        let priority = (b[0] & 0x07) as i32;
        let visible = b[0] & DF_VISIBLE != 0;
        let rel_toggle = b[1] & DF_REL_TOGGLE != 0;
        let vert_anchor = (b[1] & 0x7F) as i32;
        let hor_anchor = b[2] as i32;
        let anchor_id = AnchorId::from((b[3] >> 4) & 0x0F);
        let mut row_count = (b[3] & ROW_FIELD_MASK) as i32 + 1;
        let mut col_count = (b[4] & COL_FIELD_MASK) as i32 + 1;
        let pen_style = b[5] & 0x07;
        let win_style = (b[5] >> 3) & 0x07;

        if row_count > MAX_ROWS as i32 {
            row_count = MAX_ROWS as i32;
        }
        if col_count > MAX_COLS as i32 {
            col_count = MAX_COLS as i32;
        }

        let w = &mut self.windows[win];

        if !already_defined {
            w.reset_memory();
        }
        if !already_defined || pen_style != 0 {
            w.reset_pen();
            apply_predefined_pen_style(w, pen_style);
        }

        w.visible = visible;
        w.defined = true;
        w.row_count = row_count;
        w.col_count = col_count;
        w.anchor_v = vert_anchor;
        w.anchor_h = hor_anchor;
        w.anchor_id = anchor_id;
        w.relative_toggle = rel_toggle;
        w.priority = priority;

        if !already_defined || win_style != 0 {
            apply_predefined_window_style(w, win_style);
        }

        self.current_win = win;
    }
}

fn apply_predefined_pen_style(w: &mut Window, style: u8) {
    w.pen.style.fg = Color::WHITE;
    w.pen.style.bg = Color::BLACK;
    w.pen.style.italic = false;
    w.pen.style.underline = false;
    w.pen.style.fg_opacity = Opacity::Solid;
    w.pen.style.edge_type = EdgeType::None;
    w.pen.style.edge_color = Color::BLACK;
    w.pen.style.pen_size = PenSize::Standard;
    w.pen.style.offset = PenOffset::Normal;

    match style {
        1 => {
            w.pen.style.font = FontTag::Default;
            w.pen.style.bg_opacity = Opacity::Solid;
        }
        2 => {
            w.pen.style.font = FontTag::MonoSerif;
            w.pen.style.bg_opacity = Opacity::Solid;
        }
        3 => {
            w.pen.style.font = FontTag::PropSerif;
            w.pen.style.bg_opacity = Opacity::Solid;
        }
        4 => {
            w.pen.style.font = FontTag::MonoSans;
            w.pen.style.bg_opacity = Opacity::Transparent;
        }
        5 => {
            w.pen.style.font = FontTag::PropSans;
            w.pen.style.bg_opacity = Opacity::Transparent;
        }
        6 => {
            w.pen.style.font = FontTag::MonoSans;
            w.pen.style.bg_opacity = Opacity::Transparent;
            w.pen.style.edge_type = EdgeType::Uniform;
        }
        7 => {
            w.pen.style.font = FontTag::PropSans;
            w.pen.style.bg_opacity = Opacity::Transparent;
            w.pen.style.edge_type = EdgeType::Uniform;
        }
        _ => {}
    }
}

fn apply_predefined_window_style(w: &mut Window, style: u8) {
    w.fill_opacity = Opacity::Solid;
    w.fill_color = Color::BLACK;
    w.border_type = BorderType::None;
    w.border_color = Color::BLACK;
    w.word_wrap = false;
    w.print_direction = PrintDirection::LeftToRight;
    w.scroll_direction = ScrollDirection::BottomToTop;
    w.display_effect = DisplayEffect::Snap;

    match style {
        1 => {
            w.justify = Justification::Left;
            w.fill_opacity = Opacity::Solid;
            w.print_direction = PrintDirection::LeftToRight;
            w.scroll_direction = ScrollDirection::BottomToTop;
        }
        2 => {
            w.justify = Justification::Center;
            w.fill_opacity = Opacity::Solid;
            w.print_direction = PrintDirection::LeftToRight;
            w.scroll_direction = ScrollDirection::BottomToTop;
        }
        3 => {
            w.justify = Justification::Left;
            w.fill_opacity = Opacity::Solid;
            w.print_direction = PrintDirection::LeftToRight;
            w.scroll_direction = ScrollDirection::BottomToTop;
            w.word_wrap = true;
        }
        4 => {
            w.justify = Justification::Center;
            w.fill_opacity = Opacity::Solid;
            w.print_direction = PrintDirection::LeftToRight;
            w.scroll_direction = ScrollDirection::BottomToTop;
            w.word_wrap = true;
        }
        5 => {
            w.justify = Justification::Left;
            w.fill_opacity = Opacity::Transparent;
            w.print_direction = PrintDirection::BottomToTop;
            w.scroll_direction = ScrollDirection::RightToLeft;
        }
        6 => {
            w.justify = Justification::Center;
            w.fill_opacity = Opacity::Transparent;
            w.print_direction = PrintDirection::BottomToTop;
            w.scroll_direction = ScrollDirection::RightToLeft;
        }
        7 => {
            w.justify = Justification::Left;
            w.fill_opacity = Opacity::Solid;
            w.print_direction = PrintDirection::LeftToRight;
            w.scroll_direction = ScrollDirection::BottomToTop;
        }
        _ => {}
    }
}

const CEA708_COLOR_LEVELS: [u8; 4] = [0x00, 0x55, 0xAA, 0xFF];

/// Expands a CEA-708 packed color byte (two bits per channel) to full RGB.
fn cea708_color(b: u8) -> Color {
    Color::rgb(
        CEA708_COLOR_LEVELS[((b >> 4) & 0x03) as usize],
        CEA708_COLOR_LEVELS[((b >> 2) & 0x03) as usize],
        CEA708_COLOR_LEVELS[(b & 0x03) as usize],
    )
}

/// The opacity carried in the top two bits of a packed CEA-708 color byte — read
/// the same way for the SPC pen colors and the SWA window fill color.
fn color_opacity(b: u8) -> Opacity {
    Opacity::from((b >> 6) & 0x03)
}

/// Maps a G2 character code to its glyph, or `None` if undefined.
fn g2_char(code: u8) -> Option<char> {
    let ch = match code {
        0x20 => ' ',
        0x21 => '\u{00a0}',
        0x25 => '\u{2026}',
        0x2a => '\u{0160}',
        0x2c => '\u{0152}',
        0x30 => '\u{2588}',
        0x31 => '\u{2018}',
        0x32 => '\u{2019}',
        0x33 => '\u{201c}',
        0x34 => '\u{201d}',
        0x35 => '\u{2022}',
        0x39 => '\u{2122}',
        0x3a => '\u{0161}',
        0x3c => '\u{0153}',
        0x3d => '\u{2120}',
        0x3f => '\u{0178}',
        0x40..=0x75 => {
            // Contiguous Latin block: maps directly to U+00C0..U+00F5.
            return char::from_u32(0x00c0 + (code - 0x40) as u32);
        }
        0x76 => '\u{215b}',
        0x77 => '\u{215c}',
        0x78 => '\u{215d}',
        0x79 => '\u{215e}',
        0x7a => '\u{2502}',
        0x7b => '\u{2510}',
        0x7c => '\u{2514}',
        0x7d => '\u{2500}',
        0x7e => '\u{2518}',
        0x7f => '\u{250c}',
        _ => return None,
    };
    Some(ch)
}

/// One service block parsed from a DTVCC packet.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ServiceBlock {
    /// Service number this block belongs to (1 is the primary caption service).
    pub service_num: u8,
    /// The block's payload bytes.
    pub data: Vec<u8>,
}

/// Parses a raw DTVCC packet into its service blocks.
///
/// The first byte is the packet header; subsequent bytes are service-block
/// headers and payloads. Parsing stops at a NUL service header or any
/// truncation.
#[must_use]
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = packet.len()))
)]
pub fn parse_dtvcc_packet(packet: &[u8]) -> Vec<ServiceBlock> {
    let mut blocks = Vec::new();
    for_each_service_block(packet, |service_num, data| {
        blocks.push(ServiceBlock {
            service_num,
            data: data.to_vec(),
        });
    });
    blocks
}

/// Walks the service blocks of a DTVCC packet, invoking `f` with each block's
/// service number and payload slice — the borrowing core of
/// [`parse_dtvcc_packet`], used directly where the owned `Vec` isn't needed.
fn for_each_service_block(packet: &[u8], mut f: impl FnMut(u8, &[u8])) {
    if packet.len() < 2 {
        return;
    }
    let mut i = 1;
    while i < packet.len() {
        if packet[i] == 0x00 {
            break;
        }
        let mut service_num = packet[i] >> 5;
        let block_size = (packet[i] & 0x1F) as usize;
        i += 1;

        // Extended service number escape.
        if service_num == 7 && i < packet.len() {
            service_num = packet[i] & 0x3F;
            i += 1;
        }

        if block_size == 0 || i + block_size > packet.len() {
            if block_size != 0 {
                log::debug!(
                    "truncated DTVCC service block: service={service_num} expected_bytes={block_size} remaining_bytes={}",
                    packet.len() - i
                );
            }
            break;
        }
        f(service_num, &packet[i..i + block_size]);
        i += block_size;
    }
}

/// Returns the total DTVCC packet size in bytes, given its header byte.
#[must_use]
pub fn dtvcc_packet_size(header: u8) -> usize {
    let size_code = (header & 0x3F) as usize;
    if size_code == 0 { 128 } else { size_code * 2 }
}

/// Reassembles DTVCC byte pairs into complete packets and decodes them through
/// a [`Cea708Service`].
///
/// This is the usual entry point for CEA-708: feed it the [`DtvccPair`]s from
/// [`extract_captions`](crate::extract_captions) and it handles packet
/// boundaries, sizing, and routing to service 1.
///
/// ```
/// use insubs::{Cea708Decoder, DtvccPair};
///
/// let mut dec = Cea708Decoder::new();
/// // (feed pairs extracted from a stream)
/// let _ = dec.add_pair(DtvccPair { data: [0xC1, 0x00], start: true });
/// let regions = dec.styled_regions();
/// # let _ = regions;
/// ```
#[derive(Debug, Clone)]
pub struct Cea708Decoder {
    buf: Vec<u8>,
    service: Cea708Service,
}

impl Default for Cea708Decoder {
    fn default() -> Self {
        Self::new()
    }
}

impl Cea708Decoder {
    /// Creates a new packet assembler and decoder.
    #[must_use]
    pub fn new() -> Self {
        Cea708Decoder {
            buf: Vec::new(),
            service: Cea708Service::new(),
        }
    }

    /// Processes one DTVCC byte pair, returning the current display text if it
    /// changed.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "cea708_add_pair",
            level = "trace",
            skip_all,
            fields(packet_start = pair.start, buffered_bytes = self.buf.len())
        )
    )]
    pub fn add_pair(&mut self, pair: DtvccPair) -> Option<String> {
        if pair.start {
            let result = self.drain_packet();
            self.buf.clear();
            self.buf.extend_from_slice(&pair.data);
            result
        } else {
            self.buf.extend_from_slice(&pair.data);
            self.drain_packet()
        }
    }

    /// Returns the structured caption regions from the underlying service.
    #[must_use]
    pub fn styled_regions(&self) -> Vec<CaptionRegion> {
        self.service.styled_regions()
    }

    /// Borrows the underlying [`Cea708Service`].
    #[must_use]
    pub fn service(&self) -> &Cea708Service {
        &self.service
    }

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(buffered_bytes = self.buf.len()))
    )]
    fn drain_packet(&mut self) -> Option<String> {
        if self.buf.is_empty() {
            return None;
        }
        let packet_size = dtvcc_packet_size(self.buf[0]);
        if self.buf.len() < packet_size {
            return None;
        }
        // Process each service block straight from the buffer — no owned Vec per
        // block. `service` and `buf` are disjoint fields, so the walker can read
        // `buf` while the closure drives `service`.
        let mut changed = false;
        let service = &mut self.service;
        for_each_service_block(&self.buf[..packet_size], |service_num, data| {
            if service_num == 1 && service.process_block(data) {
                changed = true;
            }
        });
        self.buf.drain(..packet_size);

        if changed {
            self.service.display_text()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds the 6 define-window bytes for a small, visible window.
    fn define_window_bytes(visible: bool, rows: u8, cols: u8) -> [u8; 6] {
        let b0 = if visible { 0x20 } else { 0x00 };
        [
            b0,
            0x00,
            0x00,
            (rows - 1) & ROW_FIELD_MASK,
            (cols - 1) & COL_FIELD_MASK,
            0x00,
        ]
    }

    #[test]
    fn defines_window_and_writes_text() {
        let mut svc = Cea708Service::new();
        let mut block = vec![0x98]; // DF0
        block.extend_from_slice(&define_window_bytes(true, 2, 10));
        block.extend_from_slice(b"Hi");
        assert!(svc.process_block(&block));
        let regions = svc.styled_regions();
        assert_eq!(regions.len(), 1);
        assert_eq!(regions[0].rows[0].spans[0].text, "Hi");
    }

    #[test]
    fn g0_music_note() {
        let mut svc = Cea708Service::new();
        let mut block = vec![0x98];
        block.extend_from_slice(&define_window_bytes(true, 1, 4));
        block.push(0x7F); // music note
        svc.process_block(&block);
        assert_eq!(svc.styled_regions()[0].rows[0].spans[0].text, "\u{266a}");
    }

    #[test]
    fn packet_size_decoding() {
        assert_eq!(dtvcc_packet_size(0x00), 128);
        assert_eq!(dtvcc_packet_size(0x01), 2);
        assert_eq!(dtvcc_packet_size(0x03), 6);
    }

    #[test]
    fn cea708_color_levels() {
        assert_eq!(cea708_color(0b11_00_00), Color::rgb(0xFF, 0x00, 0x00));
        assert_eq!(cea708_color(0b00_11_00), Color::rgb(0x00, 0xFF, 0x00));
        assert_eq!(cea708_color(0b00_00_11), Color::rgb(0x00, 0x00, 0xFF));
    }
}
