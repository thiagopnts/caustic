//! Packetized Elementary Stream (PES) parsing: stream id, PTS/DTS, payload.

use bytes::Bytes;

use crate::ParseError;

/// A 90 kHz MPEG timestamp — a 33-bit presentation (PTS) or decode (DTS) clock
/// reference.
///
/// MPEG-TS timestamps tick at 90 kHz. The helpers convert to wall-clock units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Timestamp(pub i64);

impl Timestamp {
    /// The MPEG-TS timestamp clock rate, in Hz.
    pub const HZ: i64 = 90_000;

    /// The raw 90 kHz tick count.
    #[inline]
    pub const fn ticks(self) -> i64 {
        self.0
    }

    /// Converts to microseconds. Saturates rather than overflowing for values
    /// outside the 33-bit range the parser produces.
    #[inline]
    pub const fn as_micros(self) -> i64 {
        sat_i64(self.0 as i128 * 1_000_000 / Self::HZ as i128)
    }

    /// Converts to milliseconds. Saturates rather than overflowing.
    #[inline]
    pub const fn as_millis(self) -> i64 {
        sat_i64(self.0 as i128 * 1_000 / Self::HZ as i128)
    }

    /// Converts to a [`std::time::Duration`]. Negative values clamp to zero;
    /// out-of-range positive values saturate.
    #[inline]
    pub fn as_duration(self) -> std::time::Duration {
        let nanos = (self.0.max(0) as u128 * 1_000_000_000 / Self::HZ as u128)
            .min(u64::MAX as u128);
        std::time::Duration::from_nanos(nanos as u64)
    }
}

/// Clamps a widened value back into `i64`, saturating at the bounds.
const fn sat_i64(v: i128) -> i64 {
    if v > i64::MAX as i128 {
        i64::MAX
    } else if v < i64::MIN as i128 {
        i64::MIN
    } else {
        v as i64
    }
}

/// A reassembled PES packet: stream id, optional timestamps, and the
/// elementary-stream payload.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pes {
    /// The PES `stream_id` (e.g. `0xE0`-`0xEF` video, `0xC0`-`0xDF` audio).
    pub stream_id: u8,
    /// Presentation timestamp, if signalled in the optional header.
    pub pts: Option<Timestamp>,
    /// Decode timestamp, if signalled in the optional header.
    pub dts: Option<Timestamp>,
    /// The elementary-stream data (a zero-copy slice of the reassembled payload).
    pub data: Bytes,
    /// Packets of this PES were lost: their continuity counters skip, so
    /// `data` is what arrived around the gap.
    pub corrupt: bool,
    /// A packet of this PES set the `discontinuity_indicator`: its
    /// timestamps may jump from the previous PES's.
    pub discontinuity: bool,
}

/// Returns `true` if `data` starts with the PES start-code prefix `00 00 01`.
#[inline]
pub fn is_pes_payload(data: &[u8]) -> bool {
    data.len() >= 3 && data[0] == 0x00 && data[1] == 0x00 && data[2] == 0x01
}

/// `stream_id` values that, per ISO/IEC 13818-1 §2.4.3.7, carry no optional
/// PES header (no flags byte, no `PES_header_data_length`, no PTS/DTS): their
/// bytes after `PES_packet_length` are payload.
pub(crate) fn has_optional_header(stream_id: u8) -> bool {
    !matches!(
        stream_id,
        0xBC // program_stream_map
        | 0xBE // padding_stream
        | 0xBF // private_stream_2
        | 0xF0 // ECM_stream
        | 0xF1 // EMM_stream
        | 0xF2 // DSMCC_stream
        | 0xF8 // ITU-T Rec. H.222.1 type E
        | 0xFF // program_stream_directory
    )
}

/// Parses a reassembled PES packet payload.
///
/// `payload` is the concatenation of one PES unit's TS-packet payloads. The
/// returned [`Pes::data`] is a zero-copy slice of it, and the packet-level
/// flags are clear. Never panics.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = payload.len()))
)]
pub fn parse_pes(payload: Bytes) -> Result<Pes, ParseError> {
    if payload.len() < 6 {
        return Err(ParseError::PesTooShort(payload.len()));
    }
    if !is_pes_payload(&payload) {
        return Err(ParseError::PesStartCode);
    }

    let stream_id = payload[3];
    let packet_length = (usize::from(payload[4]) << 8) | usize::from(payload[5]);
    let len = payload.len();

    // Streams without an optional header: everything after byte 6 is payload,
    // bounded by packet_length when it is set.
    if !has_optional_header(stream_id) {
        let end = if packet_length > 0 {
            (6 + packet_length).min(len)
        } else {
            len
        };
        return Ok(Pes {
            stream_id,
            pts: None,
            dts: None,
            data: payload.slice(6..end),
            corrupt: false,
            discontinuity: false,
        });
    }

    if len < 9 {
        return Err(ParseError::PesTooShort(len));
    }

    // Optional header:
    //   [6] markers / scrambling / priority / alignment / copyright / original
    //   [7] PTS_DTS_flags(2) | ESCR | ES_rate | trick | copy | CRC | extension
    //   [8] PES_header_data_length
    let pts_dts_flags = (payload[7] >> 6) & 0x03;
    let header_data_length = usize::from(payload[8]);
    let data_start = (9 + header_data_length).min(len);

    // PTS/DTS must fit within both the declared optional header and the buffer.
    let mut pts = None;
    let mut dts = None;
    match pts_dts_flags {
        0b10 if header_data_length >= 5 && len >= 14 => {
            pts = parse_timestamp(&payload[9..14])
        }
        0b11 if header_data_length >= 10 && len >= 19 => {
            pts = parse_timestamp(&payload[9..14]);
            dts = parse_timestamp(&payload[14..19]);
        }
        _ => {}
    }

    // A zero packet length is unbounded. Clamping both ends allows malformed
    // header lengths to yield empty data without panicking.
    let end = if packet_length > 0 {
        (6 + packet_length).min(len)
    } else {
        len
    };
    let start = data_start.min(end);

    Ok(Pes {
        stream_id,
        pts,
        dts,
        data: payload.slice(start..end),
        corrupt: false,
        discontinuity: false,
    })
}

/// Extracts a 33-bit PTS/DTS value from its 5 timestamp bytes.
fn parse_timestamp(bs: &[u8]) -> Option<Timestamp> {
    if bs.len() < 5 {
        return None;
    }
    let base = i64::from((bs[0] >> 1) & 0x07) << 30
        | i64::from(bs[1]) << 22
        | i64::from((bs[2] >> 1) & 0x7F) << 15
        | i64::from(bs[3]) << 7
        | i64::from((bs[4] >> 1) & 0x7F);
    Some(Timestamp(base))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Encodes a 33-bit PTS/DTS value into 5 bytes with marker bits.
    fn encode_ts(marker: u8, value: i64) -> [u8; 5] {
        [
            marker << 4 | ((value >> 29) & 0x0E) as u8 | 0x01,
            (value >> 22) as u8,
            ((value >> 14) & 0xFE) as u8 | 0x01,
            (value >> 7) as u8,
            ((value << 1) & 0xFE) as u8 | 0x01,
        ]
    }

    fn build_pes(
        stream_id: u8,
        pts: i64,
        dts: i64,
        has_pts: bool,
        has_dts: bool,
        data: &[u8],
    ) -> Bytes {
        let mut opt = Vec::new();
        let flags = if has_pts && has_dts {
            opt.extend_from_slice(&encode_ts(0x03, pts));
            opt.extend_from_slice(&encode_ts(0x01, dts));
            0b11
        } else if has_pts {
            opt.extend_from_slice(&encode_ts(0x02, pts));
            0b10
        } else {
            0
        };
        let total = 3 + opt.len() + data.len();
        // Video stream id => unbounded length.
        let packet_length = if stream_id == 0xE0 { 0 } else { total };

        let mut buf = Vec::with_capacity(6 + 3 + opt.len() + data.len());
        buf.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
        buf.extend_from_slice(&[(packet_length >> 8) as u8, packet_length as u8]);
        buf.push(0x80); // marker bits
        buf.push(flags << 6);
        buf.push(opt.len() as u8);
        buf.extend_from_slice(&opt);
        buf.extend_from_slice(data);
        Bytes::from(buf)
    }

    #[test]
    fn pts_only() {
        let pes = parse_pes(build_pes(0xC0, 90000, 0, true, false, &[0xAA, 0xBB, 0xCC]))
            .unwrap();
        assert_eq!(pes.stream_id, 0xC0);
        assert_eq!(pes.pts, Some(Timestamp(90000)));
        assert_eq!(pes.dts, None);
        assert_eq!(&pes.data[..], &[0xAA, 0xBB, 0xCC]);
    }

    #[test]
    fn pts_and_dts() {
        let pes = parse_pes(build_pes(0xE0, 2790000, 2782492, true, true, &[0x01, 0x02]))
            .unwrap();
        assert_eq!(pes.pts, Some(Timestamp(2790000)));
        assert_eq!(pes.dts, Some(Timestamp(2782492)));
    }

    #[test]
    fn no_timestamps() {
        let pes = parse_pes(build_pes(0xC0, 0, 0, false, false, &[0x01])).unwrap();
        assert_eq!(pes.pts, None);
        assert_eq!(pes.dts, None);
    }

    #[test]
    fn video_unbounded_length() {
        let data: Vec<u8> = (0..500).map(|i| i as u8).collect();
        let pes = parse_pes(build_pes(0xE0, 90000, 0, true, false, &data)).unwrap();
        assert_eq!(pes.data.len(), 500);
    }

    #[test]
    fn padding_stream_has_no_optional_header() {
        let buf = Bytes::from_static(&[
            0x00, 0x00, 0x01, 0xBE, 0x00, 0x04, 0xFF, 0xFF, 0xFF, 0xFF,
        ]);
        let pes = parse_pes(buf).unwrap();
        assert_eq!(pes.stream_id, 0xBE);
        assert_eq!(pes.pts, None);
        assert_eq!(pes.data.len(), 4);
    }

    #[test]
    fn known_pts_values_round_trip() {
        for pts in [0, 1, 90000, 5_400_000, 2_790_000, 8_589_934_591] {
            let pes = parse_pes(build_pes(0xC0, pts, 0, true, false, &[0x00])).unwrap();
            assert_eq!(pes.pts, Some(Timestamp(pts)));
        }
    }

    #[test]
    fn detects_pes_start_code() {
        assert!(is_pes_payload(&[0x00, 0x00, 0x01, 0xE0]));
        assert!(!is_pes_payload(&[0x00, 0x00, 0x00]));
        assert!(!is_pes_payload(&[0x00, 0x00]));
    }

    #[test]
    fn timestamp_round_trip_via_parser() {
        for v in [0i64, 1, 90000, 2_790_000, 8_589_934_591] {
            let cr = parse_timestamp(&encode_ts(0x02, v)).unwrap();
            assert_eq!(cr.0, v);
        }
    }

    #[test]
    fn invalid_start_code() {
        let buf = Bytes::from_static(&[0x00, 0x00, 0x00, 0xE0, 0x00, 0x00]);
        assert!(matches!(parse_pes(buf), Err(ParseError::PesStartCode)));
    }

    #[test]
    fn too_short() {
        assert!(matches!(
            parse_pes(Bytes::from_static(&[0x00, 0x00, 0x01])),
            Err(ParseError::PesTooShort(3))
        ));
    }

    #[test]
    fn program_stream_map_has_no_optional_header() {
        // 0xBC must be treated as headerless; bytes after length are payload.
        let buf = Bytes::from_static(&[0x00, 0x00, 0x01, 0xBC, 0x00, 0x02, 0xAB, 0xCD]);
        let pes = parse_pes(buf).unwrap();
        assert_eq!(pes.stream_id, 0xBC);
        assert_eq!(pes.pts, None);
        assert_eq!(&pes.data[..], &[0xAB, 0xCD]);
    }

    #[test]
    fn oversized_header_data_length_does_not_panic() {
        // header_data_length huge, packet_length tiny: data_start would exceed
        // the unit end. Must yield empty data, not panic.
        let buf = Bytes::from_static(&[
            0x00, 0x00, 0x01, 0xE0, 0x00, 0x03, 0x80, 0x00, 0xFF, 0x11, 0x22,
        ]);
        let pes = parse_pes(buf).unwrap();
        assert!(pes.data.is_empty());
    }

    #[test]
    fn timestamp_conversions() {
        assert_eq!(Timestamp(90_000).as_micros(), 1_000_000);
        assert_eq!(Timestamp(90_000).as_millis(), 1_000);
        assert_eq!(
            Timestamp(90_000).as_duration(),
            std::time::Duration::from_secs(1)
        );
    }

    #[test]
    fn timestamp_conversions_saturate_not_panic() {
        // A caller-constructed out-of-range Timestamp must saturate, not panic.
        for t in [Timestamp(i64::MAX), Timestamp(i64::MIN)] {
            let _ = t.as_micros();
            let _ = t.as_millis();
            let _ = t.as_duration();
        }
        // as_micros scales up by 1e6/9e4 (~11x), so the extremes saturate.
        assert_eq!(Timestamp(i64::MAX).as_micros(), i64::MAX);
        assert_eq!(Timestamp(i64::MIN).as_micros(), i64::MIN);
        // Negative ticks clamp to a zero duration.
        assert_eq!(Timestamp(i64::MIN).as_duration(), std::time::Duration::ZERO);
    }

    #[test]
    fn pts_gated_on_header_data_length() {
        // The declared header cannot hold the five timestamp bytes.
        let buf = Bytes::from_static(&[
            0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x80, 0x03, 0xAA, 0xBB, 0xCC, 0xDD,
            0xEE,
        ]);
        let pes = parse_pes(buf).unwrap();
        assert_eq!(pes.pts, None);
    }

    #[test]
    fn pts_truncated_payload_is_none() {
        // flags claim PTS, header_data_length=5, but the payload is truncated
        // to 12 bytes (< 14): PTS None, no panic.
        let buf = Bytes::from_static(&[
            0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0x80, 0x05, 0xAA, 0xBB, 0xCC,
        ]);
        let pes = parse_pes(buf).unwrap();
        assert_eq!(pes.pts, None);
    }

    #[test]
    fn dts_gated_on_header_data_length() {
        // flags claim PTS+DTS, but header_data_length (8) can't hold both (10):
        // both None.
        let mut bytes = vec![0x00, 0x00, 0x01, 0xE0, 0x00, 0x00, 0x80, 0xC0, 0x08];
        bytes.extend_from_slice(&[0x00; 10]);
        let pes = parse_pes(Bytes::from(bytes)).unwrap();
        assert_eq!(pes.pts, None);
        assert_eq!(pes.dts, None);
    }
}
