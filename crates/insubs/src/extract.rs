//! Pulling caption bytes out of H.264 and H.265/HEVC SEI NAL units.
//!
//! [`extract_captions`] (H.264) and [`extract_captions_hevc`] (H.265) walk the
//! SEI message loop of a NAL unit looking for the ATSC A/53
//! `user_data_registered_itu_t_t35` payload that carries closed captions. Both
//! handle emulation-prevention-byte removal, parity stripping, field routing,
//! and channel identification; the inner SEI and A/53 structure is identical
//! across the two codecs.
//!
//! The bytes they return feed the decoders: CEA-608 pairs go to
//! [`Cea608Decoder`](crate::Cea608Decoder) and DTVCC pairs to
//! [`Cea708Decoder`](crate::Cea708Decoder).

use core::ops::RangeInclusive;
use memchr::memmem;
use std::borrow::Cow;

/// CEA-608 control codes occupy the lead-byte band 0x10–0x1F (CTA-608-E §8). A
/// pair whose first byte falls here carries a control code, whose channel-select
/// bit drives field/channel routing below.
const CEA608_CONTROL_BAND: RangeInclusive<u8> = 0x10..=0x1F;

/// A CEA-608 byte pair with its decoded channel and field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CcPair {
    /// The two caption bytes, with parity already stripped.
    pub data: [u8; 2],
    /// CEA-608 channel: 1–2 for field 1, 3–4 for field 2.
    pub channel: u8,
    /// Field this pair belongs to: 0 for field 1, 1 for field 2.
    pub field: u8,
}

/// A DTVCC (CEA-708) byte pair and whether it begins a new packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DtvccPair {
    /// The two DTVCC bytes.
    pub data: [u8; 2],
    /// `true` if this pair starts a DTVCC packet (`cc_type == 3`).
    pub start: bool,
}

/// CEA-608 pairs and DTVCC data extracted from a single SEI NAL unit.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CaptionData {
    /// CEA-608 byte pairs, in stream order.
    pub cc608_pairs: Vec<CcPair>,
    /// DTVCC (CEA-708) byte pairs, in stream order.
    pub dtvcc: Vec<DtvccPair>,
}

/// H.264 NAL unit type for SEI.
pub const H264_NAL_TYPE_SEI: u8 = 6;
/// H.265/HEVC NAL unit type for prefix SEI.
pub const HEVC_NAL_TYPE_SEI_PREFIX: u8 = 39;
/// H.265/HEVC NAL unit type for suffix SEI.
pub const HEVC_NAL_TYPE_SEI_SUFFIX: u8 = 40;

/// Extracts only the CEA-608 byte pairs from an H.264 SEI NAL unit.
///
/// A convenience wrapper over [`extract_captions`]; see it for details.
#[must_use]
pub fn extract_cea608(nal: &[u8]) -> Vec<CcPair> {
    extract_captions(nal)
        .map(|cd| cd.cc608_pairs)
        .unwrap_or_default()
}

/// Extracts CEA-608 and DTVCC caption data from an H.264 SEI NAL unit.
///
/// `nal` must include the one-byte NAL header (type 6 for H.264 SEI). Returns
/// `None` if the NAL does not contain a recognizable A/53 caption payload. Use
/// [`extract_captions_hevc`] for H.265/HEVC.
#[must_use]
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = nal.len()))
)]
pub fn extract_captions(nal: &[u8]) -> Option<CaptionData> {
    if nal.len() < 2 {
        return None;
    }
    parse_sei_payloads(&remove_epb(&nal[1..]))
}

/// Extracts CEA-608 and DTVCC caption data from an H.265/HEVC SEI NAL unit.
///
/// HEVC uses a two-byte NAL header (versus one byte for H.264) and SEI NAL
/// types 39 (prefix) and 40 (suffix) instead of type 6. The inner SEI message
/// structure and A/53 caption payload are identical to H.264.
#[must_use]
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = nal.len()))
)]
pub fn extract_captions_hevc(nal: &[u8]) -> Option<CaptionData> {
    if nal.len() < 3 {
        return None;
    }
    parse_sei_payloads(&remove_epb(&nal[2..]))
}

/// Reports whether an H.264 NAL header byte denotes an SEI unit.
#[must_use]
pub fn is_h264_sei(nal_header: u8) -> bool {
    nal_header & 0x1F == H264_NAL_TYPE_SEI
}

/// Reports whether the first byte of a two-byte HEVC NAL header denotes a
/// prefix or suffix SEI unit.
#[must_use]
pub fn is_hevc_sei(nal_header0: u8) -> bool {
    let nal_type = (nal_header0 >> 1) & 0x3F;
    nal_type == HEVC_NAL_TYPE_SEI_PREFIX || nal_type == HEVC_NAL_TYPE_SEI_SUFFIX
}

/// Walks the SEI message payload loop looking for the
/// `user_data_registered_itu_t_t35` (payload type 4) message that carries A/53
/// captions. Identical for H.264 and H.265.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = raw.len()))
)]
fn parse_sei_payloads(raw: &[u8]) -> Option<CaptionData> {
    let mut i = 0;
    let mut result = None;

    while i < raw.len() {
        let mut payload_type = 0usize;
        while i < raw.len() && raw[i] == 0xFF {
            payload_type += 255;
            i += 1;
        }
        if i >= raw.len() {
            break;
        }
        payload_type += raw[i] as usize;
        i += 1;

        let mut payload_size = 0usize;
        while i < raw.len() && raw[i] == 0xFF {
            payload_size += 255;
            i += 1;
        }
        if i >= raw.len() {
            break;
        }
        payload_size += raw[i] as usize;
        i += 1;

        if i + payload_size > raw.len() {
            log::debug!(
                "truncated SEI payload: payload_type={payload_type} expected_bytes={payload_size} remaining_bytes={}",
                raw.len() - i
            );
            break;
        }

        let payload = &raw[i..i + payload_size];
        i += payload_size;

        if payload_type == 4
            && let Some(cd) = parse_a53_payload(payload)
        {
            result = Some(cd);
        }
    }
    result
}

fn parse_a53_payload(payload: &[u8]) -> Option<CaptionData> {
    if payload.len() < 10 {
        return None;
    }
    // itu_t_t35_country_code == 0xB5 (USA), provider 0x0031, user identifier "GA94".
    if payload[0] != 0xB5 || payload[1] != 0x00 || payload[2] != 0x31 {
        return None;
    }
    if &payload[3..7] != b"GA94" {
        return None;
    }
    if payload[7] != 0x03 {
        return None;
    }

    let cc_header = payload[8];
    // process_cc_data_flag
    if cc_header & 0x40 == 0 {
        return None;
    }
    let cc_count = (cc_header & 0x1F) as usize;

    let triplet_start = 10;
    if triplet_start + cc_count * 3 > payload.len() {
        log::debug!(
            "truncated caption triplets: expected_pairs={cc_count} available_bytes={}",
            payload.len() - triplet_start
        );
        return None;
    }

    let mut cd = CaptionData::default();
    // active_channel[field] tracks the last selected channel per field so that
    // continuation pairs (which carry no control code) route correctly.
    let mut active_channel = [1u8, 3u8];

    for j in 0..cc_count {
        let offset = triplet_start + j * 3;
        let marker = payload[offset];
        let mut cc_data1 = payload[offset + 1];
        let mut cc_data2 = payload[offset + 2];

        // cc_valid
        if marker & 0x04 == 0 {
            continue;
        }

        let cc_type = marker & 0x03;

        if cc_type >= 2 {
            cd.dtvcc.push(DtvccPair {
                data: [cc_data1, cc_data2],
                start: cc_type == 3,
            });
            continue;
        }

        // Strip odd-parity bit from CEA-608 data.
        cc_data1 &= 0x7F;
        cc_data2 &= 0x7F;

        if cc_data1 == 0x00 && cc_data2 == 0x00 {
            continue;
        }

        let channel = if CEA608_CONTROL_BAND.contains(&cc_data1) {
            let is_primary = cc_data1 & 0x08 == 0;
            let channel = match (cc_type, is_primary) {
                (0, true) => 1,
                (0, false) => 2,
                (_, true) => 3,
                (_, false) => 4,
            };
            active_channel[cc_type as usize] = channel;
            channel
        } else {
            active_channel[cc_type as usize]
        };

        cd.cc608_pairs.push(CcPair {
            data: [cc_data1, cc_data2],
            channel,
            field: cc_type,
        });
    }

    if cd.cc608_pairs.is_empty() && cd.dtvcc.is_empty() {
        return None;
    }
    Some(cd)
}

/// Removes emulation-prevention bytes: the sequence `00 00 03` becomes `00 00`.
/// H.264 and H.265 use the same scheme.
///
/// Payloads without any escape sequence — the common case — are returned
/// borrowed, so the full copy is only paid when bytes actually need removing.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = data.len()))
)]
fn remove_epb(data: &[u8]) -> Cow<'_, [u8]> {
    let Some(first) = memmem::find(data, &[0x00, 0x00, 0x03]) else {
        return Cow::Borrowed(data);
    };
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&data[..first]);
    let mut i = first;
    while i < data.len() {
        if i + 2 < data.len()
            && data[i] == 0x00
            && data[i + 1] == 0x00
            && data[i + 2] == 0x03
        {
            out.push(0x00);
            out.push(0x00);
            i += 3;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds an H.264 SEI NAL wrapping an A/53 payload with the given triplets.
    fn build_sei_nal(triplets: &[u8], cc_count: u8) -> Vec<u8> {
        build_sei_nal_custom(0xB5, 0x00, 0x31, triplets, cc_count)
    }

    fn build_sei_nal_custom(
        country: u8,
        prov_hi: u8,
        prov_lo: u8,
        triplets: &[u8],
        cc_count: u8,
    ) -> Vec<u8> {
        let mut t35 = vec![
            country,
            prov_hi,
            prov_lo,
            b'G',
            b'A',
            b'9',
            b'4',
            0x03,
            0x40 | (cc_count & 0x1F),
            0xFF,
        ];
        t35.extend_from_slice(triplets);
        let mut nal = vec![0x06, 0x04, t35.len() as u8];
        nal.extend_from_slice(&t35);
        nal
    }

    #[test]
    fn valid_sei_yields_pairs() {
        let nal = build_sei_nal(&[0xFC, b'H', b'i', 0xFC, b'!', 0x00], 2);
        let pairs = extract_cea608(&nal);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].data, [b'H', b'i']);
        assert_eq!(pairs[0].channel, 1);
        assert_eq!(pairs[1].data, [b'!', 0x00]);
    }

    #[test]
    fn null_pairs_skipped() {
        let nal = build_sei_nal(&[0xFC, 0x00, 0x00, 0xFC, b'A', b'B'], 2);
        let pairs = extract_cea608(&nal);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].data, [b'A', b'B']);
    }

    #[test]
    fn field2_routes_to_channels_3_and_4() {
        let nal = build_sei_nal(&[0xFD, b'A', b'B', 0xFC, b'C', b'D'], 2);
        let pairs = extract_cea608(&nal);
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].channel, 3);
        assert_eq!(pairs[1].channel, 1);
    }

    #[test]
    fn channel_routing_follows_control_codes() {
        let nal = build_sei_nal(
            &[
                0xFC, 0x94, 0xA5, // ch1 control
                0xFC, b'H', b'i', // continues ch1
                0xFC, 0x9C, 0xA5, // ch2 control
                0xFC, b'A', b'B', // continues ch2
                0xFC, 0x94, 0xA0, // back to ch1
                0xFC, b'O', b'K',
            ],
            6,
        );
        let pairs = extract_cea608(&nal);
        let channels: Vec<u8> = pairs.iter().map(|p| p.channel).collect();
        assert_eq!(channels, vec![1, 1, 2, 2, 1, 1]);
    }

    #[test]
    fn dtvcc_separated_from_cea608() {
        let nal =
            build_sei_nal(&[0xFE, 0xAA, 0xBB, 0xFF, 0xCC, 0xDD, 0xFC, b'H', b'i'], 3);
        let cd = extract_captions(&nal).expect("caption data");
        assert_eq!(cd.cc608_pairs.len(), 1);
        assert_eq!(cd.cc608_pairs[0].data, [b'H', b'i']);
        assert_eq!(cd.dtvcc.len(), 2);
        assert_eq!(
            cd.dtvcc[0],
            DtvccPair {
                data: [0xAA, 0xBB],
                start: false
            }
        );
        assert_eq!(
            cd.dtvcc[1],
            DtvccPair {
                data: [0xCC, 0xDD],
                start: true
            }
        );
    }

    #[test]
    fn parity_is_stripped() {
        // 0xC8/0xE9 are 'H'/'i' with odd parity set.
        let nal = build_sei_nal(&[0xFC, 0xC8, 0xE9], 1);
        let pairs = extract_cea608(&nal);
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].data, [b'H', b'i']);
    }

    #[test]
    fn wrong_country_code_rejected() {
        let nal = build_sei_nal_custom(0x00, 0x00, 0x31, &[0xFC, b'A', b'B'], 1);
        assert!(extract_captions(&nal).is_none());
    }

    #[test]
    fn not_t35_rejected() {
        let nal = [0x06, 0x05, 0x03, 0x01, 0x02, 0x03];
        assert!(extract_captions(&nal).is_none());
    }

    #[test]
    fn short_input_rejected() {
        assert!(extract_captions(&[]).is_none());
        assert!(extract_captions(&[0x06]).is_none());
    }

    #[test]
    fn remove_epb_collapses_escape() {
        assert_eq!(
            remove_epb(&[0x00, 0x00, 0x03, 0x01, 0xFF]).as_ref(),
            &[0x00, 0x00, 0x01, 0xFF]
        );
    }

    #[test]
    fn sei_detection() {
        assert!(is_h264_sei(0x06));
        assert!(is_h264_sei(0x66));
        assert!(!is_h264_sei(0x65));
        assert!(is_hevc_sei(39 << 1));
        assert!(is_hevc_sei(40 << 1));
        assert!(!is_hevc_sei(19 << 1));
        assert!(!is_hevc_sei(0x00));
    }
}
