//! Compact binary serialization for [`CaptionFrame`].
//!
//! [`CaptionFrame::serialize`] packs a whole frame — regions, rows, spans,
//! colors, opacity, font, edges, and positioning — into a small byte buffer
//! suitable for WebTransport, WebSocket, or any byte-oriented transport.
//! [`CaptionFrame::deserialize`] reads it back. The format is versioned
//! (currently v2).
//!
//! # Wire format (v2)
//!
//! ```text
//! [2] magic 0xCC02
//! [1] version (2)
//! [1] channel
//! [1] region count
//! per region:
//!   [1] id
//!   [1] justify | scrollDir<<2 | printDir<<4 | wordWrap<<6 | relativeToggle<<7
//!   [1] fillOpacity<<6 | borderType<<3 | priority
//!   [3] fillColor (RGB)
//!   [3] borderColor (RGB)
//!   [1] anchorV
//!   [1] anchorH
//!   [1] anchorID
//!   [2] row count (big-endian)
//!   per row:
//!     [1] row index
//!     [1] span count
//!     per span:
//!       [2] text length (big-endian)
//!       [n] text (UTF-8)
//!       [3] fgColor (RGB)
//!       [3] bgColor (RGB)
//!       [1] fgOpacity<<6 | bgOpacity<<4 | italic<<3 | underline<<2 | flash<<1 | penSize(bit1)
//!       [1] penSize(bit0)<<7 | fontTag<<4 | offset<<2 | edgeType(lo2)
//!       [1] edgeType(bit2)<<7
//!       [3] edgeColor (RGB)
//! ```
//!
//! When a frame has no regions it falls back to a legacy layout of `[1] channel`
//! followed by the UTF-8 text.

use crate::Color;
use crate::caption::{CaptionFrame, CaptionRegion, CaptionRow, CaptionSpan, SpanList};
use crate::style::{
    AnchorId, BorderType, EdgeType, FontTag, Justification, Opacity, PenOffset, PenSize,
    PrintDirection, ScrollDirection,
};

const MAGIC: u16 = 0xCC02;
const VERSION: u8 = 2;

/// An error returned by [`CaptionFrame::deserialize`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum CodecError {
    /// The input was too short to contain even a legacy frame.
    #[error("caption frame is too short")]
    Empty,
    /// The input ended in the middle of a structured frame.
    #[error("unexpected end of caption frame")]
    UnexpectedEof,
    /// Caption text was not valid UTF-8.
    #[error("caption text is not valid UTF-8: {0}")]
    InvalidUtf8(#[from] std::str::Utf8Error),
}

impl CaptionFrame {
    /// Serializes this frame into the compact binary [wire format](self).
    ///
    /// Frames with [`regions`](CaptionFrame::regions) use the full v2 layout;
    /// frames with only [`text`](CaptionFrame::text) use the legacy fallback.
    ///
    /// ```
    /// # use insubs::{smallvec, CaptionFrame, CaptionRegion, CaptionRow, CaptionSpan, Color};
    /// let frame = CaptionFrame {
    ///     channel: 1,
    ///     regions: vec![CaptionRegion {
    ///         rows: vec![CaptionRow { row: 0, spans: smallvec![
    ///             CaptionSpan { text: "Hi".into(), fg: Color::WHITE, ..Default::default() },
    ///         ]}],
    ///         ..Default::default()
    ///     }],
    ///     ..Default::default()
    /// };
    /// let bytes = frame.serialize();
    /// assert_eq!(CaptionFrame::deserialize(&bytes).unwrap(), frame);
    /// ```
    #[must_use]
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(channel = self.channel, regions = self.regions.len()))
    )]
    pub fn serialize(&self) -> Vec<u8> {
        if self.regions.is_empty() {
            let mut data = Vec::with_capacity(1 + self.text.len());
            data.push(self.channel);
            data.extend_from_slice(self.text.as_bytes());
            return data;
        }

        let mut buf = Vec::with_capacity(256);
        buf.extend_from_slice(&MAGIC.to_be_bytes());
        buf.push(VERSION);
        buf.push(self.channel);
        buf.push(self.regions.len() as u8);

        for reg in &self.regions {
            serialize_region(&mut buf, reg);
        }
        buf
    }

    /// Deserializes a frame produced by [`serialize`](Self::serialize).
    ///
    /// Input whose first two bytes are not the magic number is interpreted as a
    /// legacy `[channel][text…]` frame. A truncated structured frame yields
    /// [`CodecError::UnexpectedEof`].
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(bytes = data.len()))
    )]
    pub fn deserialize(data: &[u8]) -> Result<CaptionFrame, CodecError> {
        if data.len() < 2 {
            return Err(CodecError::Empty);
        }

        let magic = u16::from_be_bytes([data[0], data[1]]);
        if magic != MAGIC {
            // Legacy: channel byte followed by plain text.
            let text = std::str::from_utf8(&data[1..])?.to_owned();
            return Ok(CaptionFrame {
                channel: data[0],
                text,
                ..Default::default()
            });
        }

        if data.len() < 5 {
            return Err(CodecError::UnexpectedEof);
        }
        let version = data[2];
        let channel = data[3];
        let region_count = data[4];

        let mut reader = Reader::new(&data[5..]);
        let mut regions = Vec::with_capacity(region_count as usize);
        for _ in 0..region_count {
            regions.push(deserialize_region(&mut reader, version)?);
        }

        Ok(CaptionFrame {
            channel,
            regions,
            ..Default::default()
        })
    }
}

fn serialize_region(buf: &mut Vec<u8>, reg: &CaptionRegion) {
    buf.push(reg.id);

    let mut flags = (reg.justify as u8 & 0x03)
        | ((reg.scroll_direction as u8 & 0x03) << 2)
        | ((reg.print_direction as u8 & 0x03) << 4);
    if reg.word_wrap {
        flags |= 0x40;
    }
    if reg.relative_toggle {
        flags |= 0x80;
    }
    buf.push(flags);

    let fill_flags = ((reg.fill_opacity as u8 & 0x03) << 6)
        | ((reg.border_type as u8 & 0x07) << 3)
        | (reg.priority & 0x07);
    buf.push(fill_flags);

    push_color(buf, reg.fill_color);
    push_color(buf, reg.border_color);
    buf.push(reg.anchor_v);
    buf.push(reg.anchor_h);
    buf.push(reg.anchor_id as u8);

    buf.extend_from_slice(&(reg.rows.len() as u16).to_be_bytes());
    for row in &reg.rows {
        buf.push(row.row);
        buf.push(row.spans.len() as u8);
        for span in &row.spans {
            serialize_span(buf, span);
        }
    }
}

fn serialize_span(buf: &mut Vec<u8>, span: &CaptionSpan) {
    let text = span.text.as_bytes();
    buf.extend_from_slice(&(text.len() as u16).to_be_bytes());
    buf.extend_from_slice(text);
    push_color(buf, span.fg);
    push_color(buf, span.bg);

    // pen_size and edge_type straddle byte boundaries; pack each through its
    // shared helper so the split layout has a single definition.
    let (pen_size_a0, pen_size_a1) = pack_pen_size(span.pen_size);
    let (edge_a1, edge_a2) = pack_edge_type(span.edge_type);

    let mut attr0 =
        ((span.fg_opacity as u8 & 0x03) << 6) | ((span.bg_opacity as u8 & 0x03) << 4);
    if span.italic {
        attr0 |= 0x08;
    }
    if span.underline {
        attr0 |= 0x04;
    }
    if span.flash {
        attr0 |= 0x02;
    }
    attr0 |= pen_size_a0;
    buf.push(attr0);

    let attr1 = pen_size_a1
        | ((span.font as u8 & 0x07) << 4)
        | ((span.offset as u8 & 0x03) << 2)
        | edge_a1;
    buf.push(attr1);

    buf.push(edge_a2);

    push_color(buf, span.edge_color);
}

// pen_size (2 bits) and edge_type (3 bits) are the two style fields split across
// byte boundaries in the frozen v2 wire format. Each split is defined once here
// so the serialize and deserialize sides cannot drift out of sync.

/// Packs the 2-bit pen size: high bit into attr0 bit 0, low bit into attr1 bit 7.
/// Returns `(attr0_bits, attr1_bits)` to OR into those bytes.
fn pack_pen_size(pen_size: PenSize) -> (u8, u8) {
    let v = pen_size as u8;
    ((v >> 1) & 0x01, (v & 0x01) << 7)
}

/// Inverse of [`pack_pen_size`].
fn unpack_pen_size(attr0: u8, attr1: u8) -> PenSize {
    PenSize::from(((attr0 & 0x01) << 1) | ((attr1 >> 7) & 0x01))
}

/// Packs the 3-bit edge type: low 2 bits into attr1 bits 0-1, bit 2 into attr2
/// bit 7. Returns `(attr1_bits, attr2_bits)` to OR into those bytes.
fn pack_edge_type(edge: EdgeType) -> (u8, u8) {
    let v = edge as u8;
    (v & 0x03, ((v >> 2) & 0x01) << 7)
}

/// Inverse of [`pack_edge_type`].
fn unpack_edge_type(attr1: u8, attr2: u8) -> EdgeType {
    EdgeType::from((attr1 & 0x03) | (((attr2 >> 7) & 0x01) << 2))
}

fn deserialize_region(r: &mut Reader, version: u8) -> Result<CaptionRegion, CodecError> {
    let id = r.u8()?;

    let flags = r.u8()?;
    let justify = Justification::from(flags & 0x03);
    let scroll_direction = ScrollDirection::from((flags >> 2) & 0x03);
    let print_direction = PrintDirection::from((flags >> 4) & 0x03);
    let word_wrap = flags & 0x40 != 0;
    let relative_toggle = flags & 0x80 != 0;

    let fill_flags = r.u8()?;
    let fill_opacity = Opacity::from((fill_flags >> 6) & 0x03);
    let border_type = BorderType::from((fill_flags >> 3) & 0x07);
    let priority = fill_flags & 0x07;

    let (fill_color, border_color, anchor_v, anchor_h, anchor_id) = if version >= 2 {
        (
            r.color()?,
            r.color()?,
            r.u8()?,
            r.u8()?,
            AnchorId::from(r.u8()?),
        )
    } else {
        (Color::BLACK, Color::BLACK, 0, 0, AnchorId::UpperLeft)
    };

    let row_count = r.u16()?;
    let mut rows = Vec::with_capacity(row_count as usize);
    for _ in 0..row_count {
        let row_idx = r.u8()?;
        let span_count = r.u8()?;
        let mut spans = SpanList::with_capacity(span_count as usize);
        for _ in 0..span_count {
            spans.push(deserialize_span(r)?);
        }
        rows.push(CaptionRow {
            row: row_idx,
            spans,
        });
    }

    Ok(CaptionRegion {
        id,
        justify,
        scroll_direction,
        print_direction,
        word_wrap,
        fill_color,
        fill_opacity,
        border_color,
        border_type,
        anchor_v,
        anchor_h,
        anchor_id,
        relative_toggle,
        priority,
        rows,
    })
}

fn deserialize_span(r: &mut Reader) -> Result<CaptionSpan, CodecError> {
    let text_len = r.u16()? as usize;
    let text = std::str::from_utf8(r.take(text_len)?)?.to_owned();
    let fg = r.color()?;
    let bg = r.color()?;

    let attr0 = r.u8()?;
    let attr1 = r.u8()?;
    let attr2 = r.u8()?;

    let fg_opacity = Opacity::from((attr0 >> 6) & 0x03);
    let bg_opacity = Opacity::from((attr0 >> 4) & 0x03);
    let italic = attr0 & 0x08 != 0;
    let underline = attr0 & 0x04 != 0;
    let flash = attr0 & 0x02 != 0;
    let pen_size = unpack_pen_size(attr0, attr1);
    let font = FontTag::from((attr1 >> 4) & 0x07);
    let offset = PenOffset::from((attr1 >> 2) & 0x03);
    let edge_type = unpack_edge_type(attr1, attr2);
    let edge_color = r.color()?;

    Ok(CaptionSpan {
        text,
        fg,
        bg,
        fg_opacity,
        bg_opacity,
        italic,
        underline,
        flash,
        pen_size,
        font,
        offset,
        edge_type,
        edge_color,
    })
}

fn push_color(buf: &mut Vec<u8>, c: Color) {
    buf.extend_from_slice(&[c.r, c.g, c.b]);
}

/// A bounds-checked, big-endian cursor over the structured frame body.
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Reader { data, pos: 0 }
    }

    fn u8(&mut self) -> Result<u8, CodecError> {
        let v = *self.data.get(self.pos).ok_or(CodecError::UnexpectedEof)?;
        self.pos += 1;
        Ok(v)
    }

    fn u16(&mut self) -> Result<u16, CodecError> {
        let hi = self.u8()? as u16;
        let lo = self.u8()? as u16;
        Ok((hi << 8) | lo)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(n).ok_or(CodecError::UnexpectedEof)?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or(CodecError::UnexpectedEof)?;
        self.pos = end;
        Ok(slice)
    }

    fn color(&mut self) -> Result<Color, CodecError> {
        let b = self.take(3)?;
        Ok(Color::rgb(b[0], b[1], b[2]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use smallvec::smallvec;

    /// A frame whose single region's two spans drive every split attribute field
    /// to both halves: pen_size 1 (low bit set) and 2 (high bit set); edge_type 4
    /// (bit 2 set, low 2 clear) and 3 (low 2 set, bit 2 clear).
    fn golden_frame() -> CaptionFrame {
        CaptionFrame {
            channel: 9,
            regions: vec![CaptionRegion {
                id: 0,
                justify: Justification::Center,
                scroll_direction: ScrollDirection::RightToLeft,
                print_direction: PrintDirection::TopToBottom,
                word_wrap: true,
                fill_opacity: Opacity::Flash,
                border_type: BorderType::Uniform,
                fill_color: Color::rgb(0x11, 0x22, 0x33),
                border_color: Color::MAGENTA,
                anchor_v: 50,
                anchor_h: 100,
                anchor_id: AnchorId::LowerCenter,
                relative_toggle: true,
                priority: 5,
                rows: vec![CaptionRow {
                    row: 1,
                    spans: smallvec![
                        CaptionSpan {
                            text: "A".into(),
                            fg: Color::RED,
                            bg: Color::BLUE,
                            fg_opacity: Opacity::Flash,
                            bg_opacity: Opacity::Transparent,
                            italic: true,
                            underline: false,
                            flash: true,
                            pen_size: PenSize::Standard,
                            font: FontTag::MonoSerif,
                            offset: PenOffset::Subscript,
                            edge_type: EdgeType::LeftDropShadow,
                            edge_color: Color::GREEN,
                        },
                        CaptionSpan {
                            text: "B".into(),
                            pen_size: PenSize::Large,
                            font: FontTag::SmallCaps,
                            offset: PenOffset::Superscript,
                            edge_type: EdgeType::Uniform,
                            ..Default::default()
                        },
                    ],
                }],
            }],
            ..Default::default()
        }
    }

    /// Byte-level golden test pinning the frozen v2 wire format. Unlike the
    /// roundtrip tests, this catches a refactor that changes the on-wire bytes
    /// (e.g. a consistent bit-swap mirrored in both serialize and deserialize).
    /// These bytes must never change without a format version bump.
    #[test]
    fn golden_wire_bytes_are_stable() {
        let expected: &[u8] = &[
            0xcc, 0x02, 0x02, 0x09, 0x01, 0x00, 0xe6, 0x5d, 0x11, 0x22, 0x33, 0xff, 0x00,
            0xff, 0x32, 0x64, 0x07, 0x00, 0x01, 0x01, 0x02, 0x00, 0x01, 0x41, 0xff, 0x00,
            0x00, 0x00, 0x00, 0xff, 0x7a, 0x90, 0x80, 0x00, 0xff, 0x00, 0x00, 0x01, 0x42,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x7b, 0x00, 0x00, 0x00, 0x00,
        ];
        assert_eq!(golden_frame().serialize(), expected);
        assert_eq!(CaptionFrame::deserialize(expected).unwrap(), golden_frame());
    }

    #[test]
    fn legacy_roundtrip() {
        let frame = CaptionFrame {
            channel: 1,
            text: "Hello captions".into(),
            ..Default::default()
        };
        let got = CaptionFrame::deserialize(&frame.serialize()).unwrap();
        assert_eq!(got.channel, 1);
        assert_eq!(got.text, "Hello captions");
    }

    #[test]
    fn structured_roundtrip_preserves_all_fields() {
        let frame = CaptionFrame {
            channel: 7,
            regions: vec![CaptionRegion {
                id: 0,
                justify: Justification::Center,
                scroll_direction: ScrollDirection::RightToLeft,
                print_direction: PrintDirection::TopToBottom,
                word_wrap: true,
                fill_opacity: Opacity::Flash,
                border_type: BorderType::Uniform,
                fill_color: Color::rgb(0x33, 0x00, 0x00),
                border_color: Color::MAGENTA,
                anchor_v: 50,
                anchor_h: 100,
                anchor_id: AnchorId::LowerCenter,
                relative_toggle: true,
                priority: 5,
                rows: vec![
                    CaptionRow {
                        row: 0,
                        spans: smallvec![
                            CaptionSpan {
                                text: "Hello ".into(),
                                fg: Color::WHITE,
                                bg: Color::BLACK,
                                pen_size: PenSize::Standard,
                                font: FontTag::PropSerif,
                                offset: PenOffset::Normal,
                                edge_color: Color::BLACK,
                                ..Default::default()
                            },
                            CaptionSpan {
                                text: "World".into(),
                                fg: Color::RED,
                                bg: Color::BLUE,
                                bg_opacity: Opacity::Translucent,
                                italic: true,
                                underline: true,
                                flash: true,
                                pen_size: PenSize::Large,
                                font: FontTag::Casual,
                                offset: PenOffset::Superscript,
                                edge_type: EdgeType::Uniform,
                                edge_color: Color::GREEN,
                                ..Default::default()
                            },
                        ],
                    },
                    CaptionRow {
                        row: 1,
                        spans: smallvec![CaptionSpan {
                            text: "Line two".into(),
                            fg: Color::GREEN,
                            edge_color: Color::BLACK,
                            ..Default::default()
                        }],
                    },
                ],
            }],
            ..Default::default()
        };

        let got = CaptionFrame::deserialize(&frame.serialize()).unwrap();
        assert_eq!(got, frame);
    }

    #[test]
    fn all_edge_types_roundtrip() {
        for et in [
            EdgeType::None,
            EdgeType::Raised,
            EdgeType::Depressed,
            EdgeType::Uniform,
            EdgeType::LeftDropShadow,
            EdgeType::RightDropShadow,
        ] {
            let frame = CaptionFrame {
                channel: 1,
                regions: vec![CaptionRegion {
                    rows: vec![CaptionRow {
                        row: 0,
                        spans: smallvec![CaptionSpan {
                            text: "x".into(),
                            edge_type: et,
                            edge_color: Color::RED,
                            ..Default::default()
                        }],
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            };
            let got = CaptionFrame::deserialize(&frame.serialize()).unwrap();
            assert_eq!(got.regions[0].rows[0].spans[0].edge_type, et);
        }
    }

    #[test]
    fn legacy_frame_has_no_magic_prefix() {
        let frame = CaptionFrame {
            channel: 3,
            text: "ab".into(),
            ..Default::default()
        };
        assert_eq!(frame.serialize(), vec![3, b'a', b'b']);
    }

    #[test]
    fn structured_header_is_stable() {
        let frame = CaptionFrame {
            channel: 1,
            regions: vec![CaptionRegion::default()],
            ..Default::default()
        };
        let bytes = frame.serialize();
        assert_eq!(&bytes[0..5], &[0xCC, 0x02, 0x02, 0x01, 0x01]);
    }

    #[test]
    fn deserialize_errors() {
        assert_eq!(CaptionFrame::deserialize(&[]), Err(CodecError::Empty));
        assert_eq!(CaptionFrame::deserialize(&[0x00]), Err(CodecError::Empty));
        // Magic present but truncated header.
        assert_eq!(
            CaptionFrame::deserialize(&[0xCC, 0x02, 0x02]),
            Err(CodecError::UnexpectedEof)
        );
        // Claims one region but provides no region bytes.
        assert_eq!(
            CaptionFrame::deserialize(&[0xCC, 0x02, 0x02, 0x01, 0x01]),
            Err(CodecError::UnexpectedEof)
        );
    }

    #[test]
    fn invalid_utf8_preserves_the_source_for_both_formats() {
        use std::error::Error;

        let marker = "private caption";
        let mut structured = CaptionFrame {
            regions: vec![CaptionRegion {
                rows: vec![CaptionRow {
                    spans: smallvec![CaptionSpan {
                        text: marker.into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        }
        .serialize();
        let text_offset = structured
            .windows(marker.len())
            .position(|bytes| bytes == marker.as_bytes())
            .unwrap();
        structured[text_offset + 1] = 0xFF;

        for input in [&[1, b'A', 0xFF][..], structured.as_slice()] {
            let error = CaptionFrame::deserialize(input).unwrap_err();
            let CodecError::InvalidUtf8(source) = error else {
                panic!("expected UTF-8 error, got {error}");
            };
            assert_eq!(source.valid_up_to(), 1);
            assert_eq!(source.error_len(), Some(1));
            assert_eq!(
                error
                    .source()
                    .unwrap()
                    .downcast_ref::<std::str::Utf8Error>(),
                Some(&source)
            );
            assert!(
                error
                    .to_string()
                    .contains("caption text is not valid UTF-8")
            );
            assert!(!error.to_string().contains(marker));
        }
    }
}
