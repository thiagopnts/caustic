//! DVB transport of teletext: splitting a PES payload into teletext packets
//! (ETSI EN 300 472 / EN 301 775 §4.4–4.5) and parsing the `teletext_descriptor`
//! (tag `0x56`, ETSI EN 300 468 §6.2.43).
//!
//! On the wire the 42 teletext bytes of a data unit are transmitted LSB-first, so
//! each is bit-reversed on entry to recover natural bit order; after reversal a
//! text byte holds its 7-bit code in the low bits. The leading field/line-offset
//! and framing-code bytes are stored directly (not bit-reversed) — the framing
//! code is the literal `0xE4`.

use super::PageNumber;
use super::hamming::reverse_bits;

const ENTRY_SIZE: usize = 5;
const DATA_UNIT_LENGTH: u8 = 0x2C; // 44 bytes
const DATA_UNIT_EBU_NON_SUBTITLE: u8 = 0x02;
const DATA_UNIT_EBU_SUBTITLE: u8 = 0x03;
const FRAMING_CODE: u8 = 0xE4; // stored directly in the data unit (not bit-reversed)

/// The kind of teletext page a `teletext_descriptor` entry points at
/// (EN 300 468, `teletext_type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TeletextType {
    /// Initial teletext page.
    Initial,
    /// Teletext subtitle page.
    Subtitle,
    /// Additional information page.
    AdditionalInfo,
    /// Programme schedule page.
    ProgrammeSchedule,
    /// Subtitle page for the hearing impaired.
    HearingImpairedSubtitle,
    /// Any other / reserved `teletext_type` value.
    Other(u8),
}

impl TeletextType {
    /// Decodes the 5-bit `teletext_type` field.
    #[must_use]
    pub const fn from_bits(bits: u8) -> Self {
        match bits {
            0x01 => TeletextType::Initial,
            0x02 => TeletextType::Subtitle,
            0x03 => TeletextType::AdditionalInfo,
            0x04 => TeletextType::ProgrammeSchedule,
            0x05 => TeletextType::HearingImpairedSubtitle,
            other => TeletextType::Other(other),
        }
    }

    /// Returns `true` for the two subtitle types (ordinary and hearing-impaired),
    /// the pages that carry captions.
    #[must_use]
    pub const fn is_subtitle(self) -> bool {
        matches!(
            self,
            TeletextType::Subtitle | TeletextType::HearingImpairedSubtitle
        )
    }
}

/// One entry of a DVB `teletext_descriptor`: a language, a page type, and the
/// page it describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TeletextDescriptorEntry {
    /// ISO 639-2 language code, three bytes (e.g. `*b"eng"`).
    pub language: [u8; 3],
    /// What kind of page this is.
    pub teletext_type: TeletextType,
    /// The page itself.
    pub page: PageNumber,
}

impl TeletextDescriptorEntry {
    /// The language code as a string slice, if it is valid UTF-8 (it always is
    /// for conformant streams).
    #[must_use]
    pub fn language_str(&self) -> &str {
        core::str::from_utf8(&self.language).unwrap_or("und")
    }
}

/// Parses the body of a DVB `teletext_descriptor` — the bytes after its tag and
/// length — into its entries.
///
/// Each entry is five bytes: a three-byte ISO 639-2 language code, a byte
/// packing the 5-bit `teletext_type` and 3-bit magazine, and the BCD page
/// number. A trailing partial entry is ignored.
///
/// ```
/// use insubs::teletext::{parse_teletext_descriptor, TeletextType};
///
/// // "eng", subtitle (type 2), magazine 1, page 0x88 → page 188.
/// let body = [b'e', b'n', b'g', (0x02 << 3) | 0x01, 0x88];
/// let entries = parse_teletext_descriptor(&body);
/// assert_eq!(entries[0].teletext_type, TeletextType::Subtitle);
/// assert_eq!(entries[0].page.number(), 188);
/// ```
#[must_use]
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = body.len()))
)]
pub fn parse_teletext_descriptor(body: &[u8]) -> Vec<TeletextDescriptorEntry> {
    body.as_chunks::<ENTRY_SIZE>()
        .0
        .iter()
        .map(|c| TeletextDescriptorEntry {
            language: [c[0], c[1], c[2]],
            teletext_type: TeletextType::from_bits(c[3] >> 3),
            page: PageNumber::new(c[3] & 0x07, c[4]),
        })
        .collect()
}

/// A teletext packet recovered from a DVB data unit: its two Hamming-protected
/// magazine/row address bytes followed by 40 data bytes, all in logical
/// (de-reversed) bit order.
pub(crate) struct LogicalPacket {
    pub(crate) bytes: [u8; 42],
}

/// Iterates the teletext packets carried in a DVB teletext PES payload.
///
/// `payload` begins with the `data_identifier` byte. Each EBU-teletext data unit
/// (subtitle or non-subtitle) is bit-reversed into a [`LogicalPacket`]; data
/// units of other types and malformed ones are skipped. Mirrors EN 301 775
/// §4.4–4.5.
pub(crate) fn packets(payload: &[u8]) -> impl Iterator<Item = LogicalPacket> + '_ {
    Packets {
        payload,
        // Skip the data_identifier byte.
        offset: usize::from(!payload.is_empty()),
    }
}

struct Packets<'a> {
    payload: &'a [u8],
    offset: usize,
}

impl Iterator for Packets<'_> {
    type Item = LogicalPacket;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "teletext_data_unit", level = "trace", skip_all, fields(offset = self.offset, bytes = self.payload.len()))
    )]
    fn next(&mut self) -> Option<LogicalPacket> {
        // Each data unit is: data_unit_id, data_unit_length, then length bytes.
        while self.offset + 2 <= self.payload.len() {
            let id = self.payload[self.offset];
            let len = self.payload[self.offset + 1] as usize;
            let body_start = self.offset + 2;
            let body_end = body_start + len;
            if body_end > self.payload.len() {
                log::debug!(
                    "truncated teletext data unit: declared={len}, available={}",
                    self.payload.len() - body_start
                );
                self.offset = self.payload.len();
                break;
            }
            self.offset = body_end;

            let is_teletext =
                id == DATA_UNIT_EBU_NON_SUBTITLE || id == DATA_UNIT_EBU_SUBTITLE;
            if !is_teletext || len != DATA_UNIT_LENGTH as usize {
                continue;
            }

            let unit = &self.payload[body_start..body_end];
            // unit[0] = field/line offset, unit[1] = framing code; both stored
            // directly. Only the 42 teletext bytes that follow are LSB-first.
            if unit[1] != FRAMING_CODE {
                log::trace!(
                    "discarding teletext data unit with invalid framing code: 0x{:02X}",
                    unit[1]
                );
                continue;
            }
            let mut bytes = [0u8; 42];
            for (dst, &src) in bytes.iter_mut().zip(&unit[2..44]) {
                *dst = reverse_bits(src);
            }
            return Some(LogicalPacket { bytes });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_descriptor_entries() {
        let body = [
            b'e',
            b'n',
            b'g',
            (0x02 << 3) | 0x01,
            0x88, // eng subtitle mag1 page88
            b'f',
            b'r',
            b'a',
            (0x05 << 3) | 0x02,
            0x50, // fra HoH subtitle mag2 page50
        ];
        let entries = parse_teletext_descriptor(&body);
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].language_str(), "eng");
        assert_eq!(entries[0].teletext_type, TeletextType::Subtitle);
        assert_eq!(entries[0].page, PageNumber::new(1, 0x88));
        assert_eq!(
            entries[1].teletext_type,
            TeletextType::HearingImpairedSubtitle
        );
        assert!(entries[1].teletext_type.is_subtitle());
        assert_eq!(entries[1].page, PageNumber::new(2, 0x50));
    }

    #[test]
    fn magazine_zero_is_eight() {
        // teletext_magazine_number 0 denotes magazine 8.
        let body = [b'e', b'n', b'g', 0x02 << 3, 0x88];
        let entries = parse_teletext_descriptor(&body);
        assert_eq!(entries[0].page.magazine, 8);
        assert_eq!(entries[0].page.number(), 888);
    }

    #[test]
    fn short_descriptor_ignored() {
        assert!(parse_teletext_descriptor(&[0x01, 0x02, 0x03]).is_empty());
    }

    /// Builds an on-wire DVB data unit around a logical 42-byte packet, the
    /// inverse of [`packets`], for round-trip testing.
    fn wire_data_unit(id: u8, logical: &[u8; 42]) -> Vec<u8> {
        let mut unit = vec![id, DATA_UNIT_LENGTH];
        unit.push(0x00); // field/line offset, stored directly
        unit.push(FRAMING_CODE); // framing code, stored directly
        unit.extend(logical.iter().map(|&b| reverse_bits(b)));
        unit
    }

    #[test]
    fn splits_pes_into_logical_packets() {
        let mut logical = [0u8; 42];
        logical[0] = 0x15; // arbitrary address bytes
        logical[1] = 0x02;
        for (i, b) in logical.iter_mut().skip(2).enumerate() {
            *b = i as u8;
        }

        let mut payload = vec![0x10]; // data_identifier
        payload.extend(wire_data_unit(DATA_UNIT_EBU_SUBTITLE, &logical));
        payload.extend(wire_data_unit(0xFF, &logical)); // stuffing: skipped

        let got: Vec<_> = packets(&payload).collect();
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].bytes, logical);
    }

    #[test]
    fn empty_and_truncated_payloads() {
        assert_eq!(packets(&[]).count(), 0);
        assert_eq!(packets(&[0x10]).count(), 0); // identifier only
        // A unit claiming 44 bytes but truncated is dropped.
        assert_eq!(packets(&[0x10, 0x03, 0x2C, 0x00]).count(), 0);
    }
}
