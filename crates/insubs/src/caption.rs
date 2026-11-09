//! Structured, styled caption data: [`CaptionFrame`] and its nested regions,
//! rows, and spans.
//!
//! Both decoders produce these via their `styled_regions` methods, and the
//! binary [codec](crate::CaptionFrame::serialize) transports them. The shape is
//! a small tree:
//!
//! ```text
//! CaptionFrame
//! └── CaptionRegion      (one per CEA-608 screen, or per CEA-708 window)
//!     └── CaptionRow      (a single line)
//!         └── CaptionSpan (a run of text sharing one style)
//! ```

use crate::Color;
use crate::style::{
    AnchorId, BorderType, EdgeType, FontTag, Justification, Opacity, PenOffset, PenSize,
    PrintDirection, ScrollDirection,
};
use smallvec::SmallVec;

/// The list of [`CaptionSpan`]s in a [`CaptionRow`].
///
/// Backed by a [`SmallVec`] that holds up to two spans inline before spilling to
/// the heap, since most caption rows are one or two style runs — so building a
/// row's spans usually involves no allocation at all.
pub type SpanList = SmallVec<[CaptionSpan; 2]>;

/// A decoded caption for a single presentation time.
///
/// A frame carries either structured [`regions`](CaptionFrame::regions) (from
/// the decoders) or a plain [`text`](CaptionFrame::text) fallback, plus a
/// CEA-608 [`channel`](CaptionFrame::channel) and presentation timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptionFrame {
    /// Presentation timestamp, in whatever time base the caller is using.
    pub pts: i64,
    /// Plain-text fallback, used when [`regions`](Self::regions) is empty.
    pub text: String,
    /// CEA-608 channel (1–4), or 0 / service number for CEA-708.
    pub channel: u8,
    /// Structured, styled regions. Empty for the plain-text fallback.
    pub regions: Vec<CaptionRegion>,
}

impl CaptionFrame {
    /// Returns the plain text of this frame.
    ///
    /// When [`regions`](Self::regions) are present, rows are joined with `\n`
    /// (skipping empty rows); otherwise the legacy [`text`](Self::text) field is
    /// returned.
    ///
    /// ```
    /// # use insubs::{smallvec, CaptionFrame, CaptionRegion, CaptionRow, CaptionSpan};
    /// let frame = CaptionFrame {
    ///     regions: vec![CaptionRegion {
    ///         rows: vec![
    ///             CaptionRow { row: 0, spans: smallvec![
    ///                 CaptionSpan { text: "Hello ".into(), ..Default::default() },
    ///                 CaptionSpan { text: "World".into(), ..Default::default() },
    ///             ]},
    ///             CaptionRow { row: 1, spans: smallvec![
    ///                 CaptionSpan { text: "Line 2".into(), ..Default::default() },
    ///             ]},
    ///         ],
    ///         ..Default::default()
    ///     }],
    ///     ..Default::default()
    /// };
    /// assert_eq!(frame.plain_text(), "Hello World\nLine 2");
    /// ```
    #[must_use]
    pub fn plain_text(&self) -> String {
        if self.regions.is_empty() {
            return self.text.clone();
        }
        let mut result = String::new();
        for region in &self.regions {
            for row in &region.rows {
                let mut line = String::new();
                for span in &row.spans {
                    line.push_str(&span.text);
                }
                if !line.is_empty() {
                    if !result.is_empty() {
                        result.push('\n');
                    }
                    result.push_str(&line);
                }
            }
        }
        result
    }
}

/// A positioned, styled caption region.
///
/// CEA-608 produces a single region; CEA-708 produces up to one per visible
/// window. Positioning and window-level attributes (anchor, justification,
/// fill, border, …) live here; per-character styling lives on each
/// [`CaptionSpan`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptionRegion {
    /// Region identifier (the CEA-708 window id, 0–7; always 0 for CEA-608).
    pub id: u8,
    /// Text justification within the region.
    pub justify: Justification,
    /// Direction content scrolls.
    pub scroll_direction: ScrollDirection,
    /// Direction text flows.
    pub print_direction: PrintDirection,
    /// Whether word wrapping is enabled.
    pub word_wrap: bool,
    /// Background fill color.
    pub fill_color: Color,
    /// Background fill opacity.
    pub fill_opacity: Opacity,
    /// Border color.
    pub border_color: Color,
    /// Border style.
    pub border_type: BorderType,
    /// Vertical anchor coordinate (0–127).
    pub anchor_v: u8,
    /// Horizontal anchor coordinate (0–255).
    pub anchor_h: u8,
    /// Which corner/edge of the window the anchor refers to.
    pub anchor_id: AnchorId,
    /// Whether anchor coordinates are relative (percentages) rather than absolute.
    pub relative_toggle: bool,
    /// Window priority (0–7); lower is drawn on top.
    pub priority: u8,
    /// The rows of styled text in this region.
    pub rows: Vec<CaptionRow>,
}

/// A single row of styled text within a [`CaptionRegion`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptionRow {
    /// Zero-based row index within the region's grid.
    pub row: u8,
    /// Style runs making up the row, left to right.
    pub spans: SpanList,
}

/// A contiguous run of text sharing one set of style attributes.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptionSpan {
    /// The text of the span.
    pub text: String,
    /// Foreground (text) color.
    pub fg: Color,
    /// Background color.
    pub bg: Color,
    /// Foreground opacity.
    pub fg_opacity: Opacity,
    /// Background opacity.
    pub bg_opacity: Opacity,
    /// Italicized.
    pub italic: bool,
    /// Underlined.
    pub underline: bool,
    /// Flashing.
    pub flash: bool,
    /// Pen size.
    pub pen_size: PenSize,
    /// Font.
    pub font: FontTag,
    /// Vertical offset (sub/superscript).
    pub offset: PenOffset,
    /// Edge effect.
    pub edge_type: EdgeType,
    /// Edge color.
    pub edge_color: Color,
}
