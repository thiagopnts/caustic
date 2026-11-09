//! Control Information Fields (CIFs) — the payloads of SRT control packets.
//!
//! This module covers the ACK, NAK, shutdown and drop-request CIFs along with
//! the handshake CIF and its extensions (handshake, key material, stream ID,
//! congestion, filter and group blocks).

use core::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

use bytes::Bytes;

use super::{Cif, Error, SubType, get_u16, get_u32, put_u16, put_u32};
use crate::packet::PacketEncryption;

/// Type of a handshake message (Table 4 of the SRT RFC).
///
/// Values other than the five known states denote a rejection; the numeric
/// code identifies the reason.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct HandshakeType(pub u32);

impl HandshakeType {
    /// Connection teardown acknowledged.
    pub const DONE: HandshakeType = HandshakeType(0xFFFF_FFFD);
    /// Rendezvous agreement.
    pub const AGREEMENT: HandshakeType = HandshakeType(0xFFFF_FFFE);
    /// Conclusion (final handshake phase).
    pub const CONCLUSION: HandshakeType = HandshakeType(0xFFFF_FFFF);
    /// Rendezvous wave-a-hand.
    pub const WAVEHAND: HandshakeType = HandshakeType(0x0000_0000);
    /// Induction (first handshake phase).
    pub const INDUCTION: HandshakeType = HandshakeType(0x0000_0001);

    /// Returns `true` if this is one of the five valid handshake states (i.e.
    /// not a rejection code).
    pub const fn is_handshake(self) -> bool {
        matches!(
            self,
            HandshakeType::DONE
                | HandshakeType::AGREEMENT
                | HandshakeType::CONCLUSION
                | HandshakeType::WAVEHAND
                | HandshakeType::INDUCTION
        )
    }

    /// Returns `true` if this handshake type denotes a rejection.
    pub const fn is_rejection(self) -> bool {
        !self.is_handshake()
    }

    /// Returns the raw value.
    #[inline]
    pub const fn value(self) -> u32 {
        self.0
    }
}

impl fmt::Display for HandshakeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match *self {
            HandshakeType::DONE => "DONE",
            HandshakeType::AGREEMENT => "AGREEMENT",
            HandshakeType::CONCLUSION => "CONCLUSION",
            HandshakeType::WAVEHAND => "WAVEHAND",
            HandshakeType::INDUCTION => "INDUCTION",
            other => return write!(f, "REJECT({})", other.0),
        };
        f.write_str(s)
    }
}

impl fmt::Debug for HandshakeType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HandshakeType({self})")
    }
}

impl Default for HandshakeType {
    fn default() -> HandshakeType {
        HandshakeType::INDUCTION
    }
}

/// Handshake Extension Message Flags (Table 6 of the SRT RFC).
pub mod flags {
    /// Sender supports TSBPD.
    pub const TSBPD_SEND: u32 = 1 << 0;
    /// Receiver supports TSBPD.
    pub const TSBPD_RECV: u32 = 1 << 1;
    /// Encryption is in use.
    pub const CRYPT: u32 = 1 << 2;
    /// Too-late-packet drop is enabled.
    pub const TLPKTDROP: u32 = 1 << 3;
    /// Periodic NAK reports are enabled.
    pub const PERIODIC_NAK: u32 = 1 << 4;
    /// Retransmission is supported.
    pub const REXMIT: u32 = 1 << 5;
    /// Stream (message) mode.
    pub const STREAM: u32 = 1 << 6;
    /// Packet filter (FEC) is in use.
    pub const PACKET_FILTER: u32 = 1 << 7;
}

/// The group sub-extension of a handshake (connection bonding).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct GroupExtension {
    /// Peer's group ID.
    pub group_id: u32,
    /// Group type: 1 = broadcast, 2 = backup.
    pub group_type: u8,
    /// Reserved flags.
    pub group_flags: u8,
    /// Member weight (0 = default).
    pub group_weight: u16,
}

/// The Control Information Field for handshake packets.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CifHandshake {
    /// Protocol version (4 or 5).
    pub version: u32,
    /// Cipher family: 0 = none, 2 = AES-128, 3 = AES-192, 4 = AES-256.
    pub encryption_field: u16,
    /// Extension presence bitmask (computed on marshal for v5 conclusions).
    pub extension_field: u16,

    /// Initial 31-bit packet sequence number.
    pub initial_packet_sequence_number: u32,
    /// Maximum transmission unit size.
    pub max_transmission_unit_size: u32,
    /// Maximum flow-control window size.
    pub max_flow_window_size: u32,
    /// Handshake phase / rejection code.
    pub handshake_type: HandshakeType,
    /// Sender's SRT socket ID.
    pub srt_socket_id: u32,
    /// SYN cookie.
    pub syn_cookie: u32,
    /// Peer IP. `None` serialises as all-zero; parsing always yields `Some`.
    pub peer_ip: Option<IpAddr>,

    /// `true` for request extensions (HSREQ/KMREQ), `false` for responses.
    pub is_request: bool,

    /// Handshake (HSREQ/HSRSP) extension.
    pub hs: Option<CifHandshakeExtension>,
    /// Key-material (KMREQ/KMRSP) extension.
    pub km: Option<CifKeyMaterial>,
    /// Stream ID extension.
    pub stream_id: Option<String>,
    /// Congestion controller extension ("live" or "file").
    pub congestion: Option<String>,
    /// Packet-filter configuration extension.
    pub filter: Option<String>,
    /// Group (bonding) extension.
    pub group: Option<GroupExtension>,
}

impl Cif for CifHandshake {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        let has_sid = self.stream_id.as_deref().is_some_and(|s| !s.is_empty());
        let has_congestion = self.congestion.is_some();
        let has_filter = self.filter.is_some();
        let has_group = self.group.is_some();

        let mut enc_field = self.encryption_field;
        let mut ext_field = self.extension_field;

        if self.version == 5 && self.handshake_type == HandshakeType::CONCLUSION {
            ext_field = 0;
            if self.hs.is_some() {
                ext_field |= 1;
            }
            if self.km.is_some() {
                ext_field |= 2;
            }
            if has_sid || has_congestion || has_filter || has_group {
                ext_field |= 4; // HS_EXT_CONFIG
            }
        } else if self.version == 4 {
            enc_field = 0;
            ext_field = 2;
        }

        let mut buf = vec![0u8; 48];

        put_u32(&mut buf, 0, self.version);
        put_u16(&mut buf, 4, enc_field);
        put_u16(&mut buf, 6, ext_field);
        put_u32(
            &mut buf,
            8,
            self.initial_packet_sequence_number & 0x7FFF_FFFF,
        );
        put_u32(&mut buf, 12, self.max_transmission_unit_size);
        put_u32(&mut buf, 16, self.max_flow_window_size);
        put_u32(&mut buf, 20, self.handshake_type.0);
        put_u32(&mut buf, 24, self.srt_socket_id);
        put_u32(&mut buf, 28, self.syn_cookie);
        marshal_ip(&mut buf[32..48], self.peer_ip);

        if let Some(hs) = &self.hs {
            let ext_type = if self.is_request {
                SubType::HSREQ
            } else {
                SubType::HSRSP
            };
            append_extension(&mut buf, ext_type, &hs.marshal());
        }

        if has_sid {
            let sid = self.stream_id.as_deref().unwrap_or_default();
            append_extension(&mut buf, SubType::SID, &marshal_stream_id(sid));
        }

        if has_congestion {
            let cc = self.congestion.as_deref().unwrap_or_default();
            append_extension(&mut buf, SubType::CONGESTION, &marshal_stream_id(cc));
        }

        if let Some(filter) = self.filter.as_deref().filter(|s| !s.is_empty()) {
            append_extension(&mut buf, SubType::FILTER, &marshal_stream_id(filter));
        }

        if let Some(group) = self.group.filter(|g| g.group_id != 0) {
            let mut data = [0u8; 8];
            put_u32(&mut data, 0, group.group_id);
            let dataword = (group.group_type as u32) << 24
                | (group.group_flags as u32) << 16
                | group.group_weight as u32;
            put_u32(&mut data, 4, dataword);
            append_extension(&mut buf, SubType::GROUP, &data);
        }

        // KMREQ/KMRSP must be last per SRT extension ordering.
        if let Some(km) = &self.km {
            let ext_type = if self.is_request {
                SubType::KMREQ
            } else {
                SubType::KMRSP
            };
            append_extension(&mut buf, ext_type, &km.marshal_cif()?);
        }

        Ok(Bytes::from(buf))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifHandshake, Error> {
        if data.len() < 48 {
            return Err(Error::HandshakeTooShort(data.len()));
        }

        let mut c = CifHandshake {
            version: get_u32(data, 0),
            encryption_field: get_u16(data, 4),
            extension_field: get_u16(data, 6),
            initial_packet_sequence_number: get_u32(data, 8) & 0x7FFF_FFFF,
            max_transmission_unit_size: get_u32(data, 12),
            max_flow_window_size: get_u32(data, 16),
            handshake_type: HandshakeType(get_u32(data, 20)),
            srt_socket_id: get_u32(data, 24),
            syn_cookie: get_u32(data, 28),
            peer_ip: Some(unmarshal_ip(&data[32..48])),
            ..Default::default()
        };

        if c.handshake_type == HandshakeType::INDUCTION
            || c.handshake_type != HandshakeType::CONCLUSION
        {
            return Ok(c);
        }

        if c.extension_field == 0 || data.len() <= 48 {
            return Ok(c);
        }

        // Validate encryption field.
        match c.encryption_field {
            0 | 2 | 3 | 4 => {}
            other => return Err(Error::InvalidEncryptionField(other)),
        }

        // Parse extensions, tracking seen types to reject duplicates.
        let mut pivot = &data[48..];
        let mut seen_ext: u32 = 0;
        while pivot.len() >= 4 {
            let ext_type = SubType(get_u16(pivot, 0));
            let ext_len = get_u16(pivot, 2) as usize * 4;
            pivot = &pivot[4..];

            if pivot.len() < ext_len {
                return Err(Error::ExtensionTruncated {
                    ext: ext_type,
                    got: pivot.len(),
                    want: ext_len,
                });
            }

            let ext_bit = 1u32 << (ext_type.0 as u32 & 31);
            if seen_ext & ext_bit != 0 {
                return Err(Error::DuplicateExtension(ext_type));
            }
            seen_ext |= ext_bit;

            let ext_data = &pivot[..ext_len];

            match ext_type {
                SubType::HSREQ | SubType::HSRSP => {
                    if ext_len != 12 {
                        return Err(Error::HsExtensionWrongLength(ext_len));
                    }
                    c.is_request = ext_type == SubType::HSREQ;
                    c.hs = Some(CifHandshakeExtension::unmarshal_cif(ext_data)?);
                }
                SubType::KMREQ | SubType::KMRSP => {
                    c.is_request = ext_type == SubType::KMREQ;
                    c.km = Some(CifKeyMaterial::unmarshal_cif(ext_data)?);
                }
                SubType::SID => {
                    if ext_len > 512 {
                        return Err(Error::StreamIdTooLong(ext_len));
                    }
                    c.stream_id = Some(unmarshal_stream_id(ext_data));
                }
                SubType::CONGESTION => {
                    c.congestion = Some(unmarshal_stream_id(ext_data));
                }
                SubType::FILTER => {
                    c.filter = Some(unmarshal_stream_id(ext_data));
                }
                SubType::GROUP if ext_len >= 8 => {
                    let dataword = get_u32(ext_data, 4);
                    c.group = Some(GroupExtension {
                        group_id: get_u32(ext_data, 0),
                        group_type: (dataword >> 24) as u8,
                        group_flags: (dataword >> 16) as u8,
                        group_weight: dataword as u16,
                    });
                }
                _ => {
                    // Unknown extension — skip for forward compatibility.
                }
            }

            if pivot.len() > ext_len {
                pivot = &pivot[ext_len..];
            } else {
                break;
            }
        }

        Ok(c)
    }
}

/// The SRT Handshake Extension (HSREQ/HSRSP).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CifHandshakeExtension {
    /// Peer SRT library version.
    pub srt_version: u32,
    /// Capability/behaviour flags (see [`flags`]).
    pub srt_flags: u32,
    /// Receiver TSBPD delay, in milliseconds.
    pub recv_tsbpd_delay: u16,
    /// Sender TSBPD delay, in milliseconds.
    pub send_tsbpd_delay: u16,
}

impl CifHandshakeExtension {
    /// Serialises the 12-byte extension.
    fn marshal(&self) -> [u8; 12] {
        let mut buf = [0u8; 12];
        put_u32(&mut buf, 0, self.srt_version);
        put_u32(&mut buf, 4, self.srt_flags);
        put_u16(&mut buf, 8, self.recv_tsbpd_delay);
        put_u16(&mut buf, 10, self.send_tsbpd_delay);
        buf
    }
}

impl Cif for CifHandshakeExtension {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        Ok(Bytes::copy_from_slice(&self.marshal()))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifHandshakeExtension, Error> {
        if data.len() < 12 {
            return Err(Error::HsExtensionTooShort(data.len()));
        }
        Ok(CifHandshakeExtension {
            srt_version: get_u32(data, 0),
            srt_flags: get_u32(data, 4),
            recv_tsbpd_delay: get_u16(data, 8),
            send_tsbpd_delay: get_u16(data, 10),
        })
    }
}

/// The Key Material Extension (KMREQ/KMRSP).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CifKeyMaterial {
    /// Non-zero indicates an error response carrying only this code.
    pub error: u32,
    /// `S` bit.
    pub s: u8,
    /// KM version (must be 1).
    pub version: u8,
    /// Packet type (must be 2).
    pub packet_type: u8,
    /// Signature (must be `0x2029`).
    pub sign: u16,
    /// Which key(s) are wrapped.
    pub key_based_encryption: PacketEncryption,
    /// Key-encryption-key index.
    pub key_encryption_key_index: u32,
    /// Cipher: 2 = AES-CTR, 4 = AES-GCM.
    pub cipher: u8,
    /// Authentication: 0 = none, 1 = GCM.
    pub authentication: u8,
    /// Stream encapsulation (must be 2).
    pub stream_encapsulation: u8,
    /// Salt length in bytes.
    pub salt_len: u16,
    /// Key length in bytes.
    pub key_len: u16,
    /// Salt.
    pub salt: Bytes,
    /// Wrapped key(s) with their 8-byte integrity prefix.
    pub wrap: Bytes,
}

impl Cif for CifKeyMaterial {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        if self.error != 0 {
            let mut buf = [0u8; 4];
            put_u32(&mut buf, 0, self.error);
            return Ok(Bytes::copy_from_slice(&buf));
        }

        let size = 16 + self.salt_len as usize + self.wrap.len();
        let mut buf = vec![0u8; size];

        buf[0] = ((self.s << 7) & 0x80)
            | ((self.version << 4) & 0x70)
            | (self.packet_type & 0x0F);
        put_u16(&mut buf, 1, self.sign);
        buf[3] = self.key_based_encryption.bits() & 0x03;
        put_u32(&mut buf, 4, self.key_encryption_key_index);
        buf[8] = self.cipher;
        buf[9] = self.authentication;
        buf[10] = self.stream_encapsulation;
        // bytes 11..14 are reserved (already zero).
        buf[14] = (self.salt_len / 4) as u8;
        buf[15] = (self.key_len / 4) as u8;

        let mut offset = 16;
        if self.salt_len > 0 {
            buf[offset..offset + self.salt.len()].copy_from_slice(&self.salt);
            offset += self.salt_len as usize;
        }
        buf[offset..offset + self.wrap.len()].copy_from_slice(&self.wrap);

        Ok(Bytes::from(buf))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifKeyMaterial, Error> {
        if data.len() == 4 {
            return Ok(CifKeyMaterial {
                error: get_u32(data, 0),
                ..Default::default()
            });
        }

        if data.len() < 16 {
            return Err(Error::KeyMaterialTooShort(data.len()));
        }

        let version = (data[0] >> 4) & 0x07;
        let packet_type = data[0] & 0x0F;
        if version != 1 {
            return Err(Error::KeyMaterial("invalid version"));
        }
        if packet_type != 2 {
            return Err(Error::KeyMaterial("invalid packet type"));
        }

        let sign = get_u16(data, 1);
        if sign != 0x2029 {
            return Err(Error::KeyMaterial("invalid signature"));
        }

        let key_based_encryption = PacketEncryption::from_bits(data[3] & 0x03);
        if key_based_encryption == PacketEncryption::None {
            return Err(Error::KeyMaterial("no key indicated (KF=0)"));
        }

        let cipher = data[8];
        let authentication = data[9];
        let stream_encapsulation = data[10];

        match cipher {
            2 | 4 => {}
            _ => return Err(Error::KeyMaterial("unsupported cipher")),
        }
        if cipher == 4 && authentication != 1 {
            return Err(Error::KeyMaterial("GCM cipher requires GCM auth"));
        }
        if cipher == 2 && authentication != 0 {
            return Err(Error::KeyMaterial("CTR cipher requires no auth"));
        }
        if stream_encapsulation != 2 {
            return Err(Error::KeyMaterial("invalid stream encapsulation"));
        }

        let salt_len = data[14] as u16 * 4;
        let key_len = data[15] as u16 * 4;
        match key_len {
            16 | 24 | 32 => {}
            _ => return Err(Error::KeyMaterial("invalid key length")),
        }

        let mut offset = 16;
        let salt = if salt_len > 0 {
            if salt_len != 16 {
                return Err(Error::KeyMaterial("invalid salt length"));
            }
            if data[offset..].len() < salt_len as usize {
                return Err(Error::KeyMaterial("data too short for salt"));
            }
            let s = Bytes::copy_from_slice(&data[offset..offset + salt_len as usize]);
            offset += salt_len as usize;
            s
        } else {
            Bytes::new()
        };

        // Wrap: 8 + n * key_len bytes, where n is the number of keys.
        let n = if key_based_encryption == PacketEncryption::Both {
            2
        } else {
            1
        };
        let wrap_len = n * key_len as usize + 8;
        if data[offset..].len() < wrap_len {
            return Err(Error::KeyMaterial("data too short for wrapped key(s)"));
        }

        let expected_len = 16 + salt_len as usize + wrap_len;
        if data.len() != expected_len {
            return Err(Error::KeyMaterial("length inconsistent"));
        }

        Ok(CifKeyMaterial {
            error: 0,
            s: (data[0] >> 7) & 0x01,
            version,
            packet_type,
            sign,
            key_based_encryption,
            key_encryption_key_index: get_u32(data, 4),
            cipher,
            authentication,
            stream_encapsulation,
            salt_len,
            key_len,
            salt,
            wrap: Bytes::copy_from_slice(&data[offset..offset + wrap_len]),
        })
    }
}

// ---- Helpers --------------------------------------------------------------

/// Appends an extension block (4-byte header + word-aligned data) to `buf`.
pub(super) fn append_extension(buf: &mut Vec<u8>, ext_type: SubType, data: &[u8]) {
    let mut hdr = [0u8; 4];
    put_u16(&mut hdr, 0, ext_type.0);
    put_u16(&mut hdr, 2, (data.len() / 4) as u16);
    buf.extend_from_slice(&hdr);
    buf.extend_from_slice(data);
}

/// Writes an IP into the 16-byte SRT handshake format (IPv4 in the first 4
/// bytes, the rest zero; IPv6 fills all 16).
fn marshal_ip(buf: &mut [u8], ip: Option<IpAddr>) {
    let buf = &mut buf[..16];
    buf.fill(0);
    match ip {
        None => {}
        Some(IpAddr::V4(v4)) => buf[0..4].copy_from_slice(&v4.octets()),
        Some(IpAddr::V6(v6)) => buf[0..16].copy_from_slice(&v6.octets()),
    }
}

/// Reads an IP from the 16-byte SRT handshake format. Bytes 4..16 being zero
/// signals an IPv4 address.
fn unmarshal_ip(data: &[u8]) -> IpAddr {
    let data = &data[..16];
    if data[4..16].iter().all(|&b| b == 0) {
        IpAddr::V4(Ipv4Addr::new(data[0], data[1], data[2], data[3]))
    } else {
        let mut octets = [0u8; 16];
        octets.copy_from_slice(&data[0..16]);
        IpAddr::V6(Ipv6Addr::from(octets))
    }
}

/// Encodes a stream ID with the SRT 4-byte word reversal, padding to a word
/// boundary.
pub(super) fn marshal_stream_id(sid: &str) -> Vec<u8> {
    let mut size = sid.len();
    if !size.is_multiple_of(4) {
        size += 4 - size % 4;
    }
    let mut data = vec![0u8; size];
    data[..sid.len()].copy_from_slice(sid.as_bytes());
    for chunk in data.as_chunks_mut::<4>().0 {
        chunk.reverse();
    }
    data
}

/// Decodes a stream ID from the SRT 4-byte word reversal, trimming trailing
/// NUL padding.
pub(super) fn unmarshal_stream_id(data: &[u8]) -> String {
    let mut out = Vec::with_capacity(data.len());
    for &[a, b, c, d] in data.as_chunks::<4>().0 {
        out.extend_from_slice(&[d, c, b, a]);
    }
    while out.last() == Some(&0) {
        out.pop();
    }
    String::from_utf8_lossy(&out).into_owned()
}
