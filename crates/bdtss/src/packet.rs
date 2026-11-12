//! The 188-byte MPEG-TS transport packet.

use bytes::Bytes;

use crate::ParseError;

/// Size of a raw MPEG-TS transport packet, in bytes.
pub const TS_PACKET_SIZE: usize = 188;

/// The transport-stream sync byte that prefixes every packet.
pub const SYNC_BYTE: u8 = 0x47;

/// The parsed header of a transport packet.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PacketHeader {
    /// Packet identifier (13 bits).
    pub pid: u16,
    /// Continuity counter (4 bits), incremented per payload-bearing packet.
    pub continuity_counter: u8,
    /// Whether an adaptation field is present.
    pub has_adaptation_field: bool,
    /// Whether a payload is present.
    pub has_payload: bool,
    /// `payload_unit_start_indicator`: this packet starts a new PES/PSI unit.
    pub payload_unit_start: bool,
    /// `transport_error_indicator`: the packet is flagged as corrupt.
    pub transport_error: bool,
    /// `discontinuity_indicator` from the adaptation field, if present: a
    /// continuity-counter jump after this packet is expected, not an error.
    pub discontinuity: bool,
}

/// A parsed transport packet: its [`PacketHeader`] and (a zero-copy slice of)
/// its payload.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Packet {
    /// The parsed header fields.
    pub header: PacketHeader,
    /// The packet payload, after the header and any adaptation field. Empty
    /// when the packet carries no payload (e.g. adaptation-field-only packets).
    pub payload: Bytes,
}

/// The PID of null packets, which carry nothing; as a PMT's PCR PID, it
/// says the program has no PCR.
pub const NULL_PID: u16 = 0x1FFF;

/// Parses one 188-byte transport packet.
///
/// `buf` must be exactly [`TS_PACKET_SIZE`] bytes and begin with the
/// [`SYNC_BYTE`]; otherwise a [`ParseError`] is returned. The payload is a
/// copy; [`PushDemuxer`](crate::PushDemuxer) slices payloads out of its input
/// instead.
///
/// This never panics, for any input.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = buf.len()))
)]
pub fn parse_packet(buf: &[u8]) -> Result<Packet, ParseError> {
    check_size(buf)?;
    parse(Bytes::copy_from_slice(buf))
}

/// Parses one transport packet whose payload stays a slice of `packet`.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(
        name = "parse_packet",
        level = "trace",
        skip_all,
        fields(bytes = packet.len())
    )
)]
pub(crate) fn parse(packet: Bytes) -> Result<Packet, ParseError> {
    check_size(&packet)?;
    let buf = &packet[..];
    let mut header = PacketHeader {
        transport_error: buf[1] & 0x80 != 0,
        payload_unit_start: buf[1] & 0x40 != 0,
        pid: (u16::from(buf[1] & 0x1F) << 8) | u16::from(buf[2]),
        has_adaptation_field: buf[3] & 0x20 != 0,
        has_payload: buf[3] & 0x10 != 0,
        continuity_counter: buf[3] & 0x0F,
        discontinuity: false,
    };

    let mut offset = 4usize;
    if header.has_adaptation_field {
        let af_len = usize::from(buf[offset]);
        // The adaptation field's first byte carries the discontinuity flag.
        if af_len > 0 {
            header.discontinuity = buf[offset + 1] & 0x80 != 0;
        }
        // Skip the length byte plus the adaptation field, clamping a malformed
        // over-long field to the packet boundary.
        offset = (offset + 1 + af_len).min(TS_PACKET_SIZE);
    }

    let payload = if header.has_payload && offset < TS_PACKET_SIZE {
        packet.slice(offset..)
    } else {
        Bytes::new()
    };
    Ok(Packet { header, payload })
}

fn check_size(buf: &[u8]) -> Result<(), ParseError> {
    if buf.len() != TS_PACKET_SIZE {
        return Err(ParseError::PacketSize {
            got: buf.len(),
            expected: TS_PACKET_SIZE,
        });
    }
    if buf[0] != SYNC_BYTE {
        return Err(ParseError::SyncByte(buf[0]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a payload-only TS packet, padded to 188 bytes.
    fn make_packet(pid: u16, cc: u8, pusi: bool, payload: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[1] = (pid >> 8) as u8 & 0x1F;
        buf[2] = pid as u8;
        buf[3] = 0x10 | (cc & 0x0F); // payload only
        if pusi {
            buf[1] |= 0x40;
        }
        buf[4..4 + payload.len()].copy_from_slice(payload);
        buf
    }

    /// Builds a packet with an adaptation field of `af_len` bytes.
    fn make_packet_with_af(pid: u16, cc: u8, af_len: usize, payload: &[u8]) -> Vec<u8> {
        let mut buf = vec![0u8; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[1] = (pid >> 8) as u8 & 0x1F;
        buf[2] = pid as u8;
        buf[3] = if payload.is_empty() {
            0x20 | (cc & 0x0F) // adaptation only
        } else {
            0x30 | (cc & 0x0F) // adaptation + payload
        };
        buf[4] = af_len as u8;
        let offset = 5 + af_len;
        if offset < TS_PACKET_SIZE && !payload.is_empty() {
            buf[offset..offset + payload.len()].copy_from_slice(payload);
        }
        buf
    }

    #[test]
    fn normal_packet() {
        let buf = make_packet(0x100, 5, false, &[0x01, 0x02, 0x03]);
        let p = parse_packet(&buf).unwrap();
        assert_eq!(p.header.pid, 0x100);
        assert_eq!(p.header.continuity_counter, 5);
        assert!(!p.header.payload_unit_start);
        assert!(p.header.has_payload);
        assert!(!p.header.has_adaptation_field);
        assert_eq!(p.payload.len(), 184);
        assert_eq!(&p.payload[..3], &[0x01, 0x02, 0x03]);
    }

    #[test]
    fn pusi_flag() {
        let buf = make_packet(0x1E1, 0, true, &[]);
        let p = parse_packet(&buf).unwrap();
        assert!(p.header.payload_unit_start);
        assert_eq!(p.header.pid, 0x1E1);
    }

    #[test]
    fn transport_error_flag() {
        let mut buf = make_packet(0x100, 0, false, &[]);
        buf[1] |= 0x80;
        let p = parse_packet(&buf).unwrap();
        assert!(p.header.transport_error);
    }

    #[test]
    fn adaptation_field_sizes() {
        for (af_len, payload, want_len) in
            [(1usize, vec![0xAA], 188 - 6), (10, vec![0xBB], 188 - 15)]
        {
            let buf = make_packet_with_af(0x100, 0, af_len, &payload);
            let p = parse_packet(&buf).unwrap();
            assert!(p.header.has_adaptation_field);
            assert!(p.header.has_payload);
            assert_eq!(p.payload.len(), want_len);
        }
    }

    #[test]
    fn adaptation_field_fills_packet() {
        let buf = make_packet_with_af(0x100, 0, 183, &[]);
        let p = parse_packet(&buf).unwrap();
        assert!(p.header.has_adaptation_field);
        assert_eq!(p.payload.len(), 0);
    }

    #[test]
    fn discontinuity_indicator() {
        let mut buf = make_packet_with_af(0x100, 0, 1, &[0x01]);
        buf[5] = 0x80; // discontinuity_indicator in first AF byte
        let p = parse_packet(&buf).unwrap();
        assert!(p.header.discontinuity);
    }

    #[test]
    fn bad_sync_byte() {
        let mut buf = vec![0u8; TS_PACKET_SIZE];
        buf[0] = 0x00;
        assert!(matches!(
            parse_packet(&buf),
            Err(ParseError::SyncByte(0x00))
        ));
    }

    #[test]
    fn wrong_size() {
        assert!(matches!(
            parse_packet(&[0x47, 0x00, 0x00]),
            Err(ParseError::PacketSize {
                got: 3,
                expected: 188
            })
        ));
    }

    #[test]
    fn max_pid() {
        let buf = make_packet(0x1FFF, 0, false, &[]);
        let p = parse_packet(&buf).unwrap();
        assert_eq!(p.header.pid, 0x1FFF);
    }

    #[test]
    fn over_long_adaptation_field_does_not_panic() {
        // af_len = 255 pushes the computed offset past 188; must clamp, not panic.
        let mut buf = vec![0u8; TS_PACKET_SIZE];
        buf[0] = SYNC_BYTE;
        buf[3] = 0x30; // adaptation + payload
        buf[4] = 0xFF; // af_len = 255
        let p = parse_packet(&buf).unwrap();
        assert_eq!(p.payload.len(), 0);
    }
}
