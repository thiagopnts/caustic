//! The 16-byte SRT packet header and its associated type/position/encryption
//! enumerations.

use core::fmt;
use std::net::SocketAddr;

use super::{Error, HEADER_SIZE, get_u16, get_u32, put_u16, put_u32};

/// SRT control-packet type (Table 1 of the SRT RFC).
///
/// A 15-bit field on the wire. Known values have associated constants; any
/// other value round-trips faithfully and renders as `CTRL(n)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct CtrlType(pub u16);

impl CtrlType {
    /// Handshake.
    pub const HANDSHAKE: CtrlType = CtrlType(0x0000);
    /// Keep-alive.
    pub const KEEPALIVE: CtrlType = CtrlType(0x0001);
    /// Acknowledgement.
    pub const ACK: CtrlType = CtrlType(0x0002);
    /// Negative acknowledgement (loss report).
    pub const NAK: CtrlType = CtrlType(0x0003);
    /// Warning — reserved for future use.
    pub const WARN: CtrlType = CtrlType(0x0004);
    /// Shutdown.
    pub const SHUTDOWN: CtrlType = CtrlType(0x0005);
    /// Acknowledgement of an acknowledgement.
    pub const ACKACK: CtrlType = CtrlType(0x0006);
    /// Message drop request.
    pub const DROPREQ: CtrlType = CtrlType(0x0007);
    /// Peer error.
    pub const PEER_ERROR: CtrlType = CtrlType(0x0008);
    /// User-defined.
    pub const USER: CtrlType = CtrlType(0x7FFF);

    /// Returns the raw 15-bit type value.
    #[inline]
    pub const fn value(self) -> u16 {
        self.0
    }
}

impl fmt::Display for CtrlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match *self {
            CtrlType::HANDSHAKE => "HANDSHAKE",
            CtrlType::KEEPALIVE => "KEEPALIVE",
            CtrlType::ACK => "ACK",
            CtrlType::NAK => "NAK",
            CtrlType::SHUTDOWN => "SHUTDOWN",
            CtrlType::ACKACK => "ACKACK",
            CtrlType::DROPREQ => "DROPREQ",
            CtrlType::USER => "USER",
            other => return write!(f, "CTRL({})", other.0),
        };
        f.write_str(s)
    }
}

impl fmt::Debug for CtrlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CtrlType({self})")
    }
}

/// Handshake extension sub-type (Table 5 of the SRT RFC).
///
/// Carried in the sub-type field of a handshake control packet and as the
/// type tag of each handshake extension block.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SubType(pub u16);

impl SubType {
    /// No extension.
    pub const NONE: SubType = SubType(0);
    /// Handshake request (HSREQ).
    pub const HSREQ: SubType = SubType(1);
    /// Handshake response (HSRSP).
    pub const HSRSP: SubType = SubType(2);
    /// Key-material request (KMREQ).
    pub const KMREQ: SubType = SubType(3);
    /// Key-material response (KMRSP).
    pub const KMRSP: SubType = SubType(4);
    /// Stream ID.
    pub const SID: SubType = SubType(5);
    /// Congestion controller name.
    pub const CONGESTION: SubType = SubType(6);
    /// Packet filter configuration.
    pub const FILTER: SubType = SubType(7);
    /// Group (connection bonding).
    pub const GROUP: SubType = SubType(8);

    /// Returns the raw sub-type value.
    #[inline]
    pub const fn value(self) -> u16 {
        self.0
    }
}

impl fmt::Display for SubType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let s = match *self {
            SubType::NONE => "NONE",
            SubType::HSREQ => "HSREQ",
            SubType::HSRSP => "HSRSP",
            SubType::KMREQ => "KMREQ",
            SubType::KMRSP => "KMRSP",
            SubType::SID => "SID",
            SubType::CONGESTION => "CONGESTION",
            SubType::FILTER => "FILTER",
            SubType::GROUP => "GROUP",
            other => return write!(f, "EXT({})", other.0),
        };
        f.write_str(s)
    }
}

impl fmt::Debug for SubType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SubType({self})")
    }
}

/// Position of a data packet within a message (the `PP` field).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum PacketPosition {
    /// Middle packet of a multi-packet message.
    #[default]
    Middle = 0b00,
    /// Last packet of a multi-packet message.
    Last = 0b01,
    /// First packet of a multi-packet message.
    First = 0b10,
    /// The message fits in a single packet.
    Single = 0b11,
}

impl PacketPosition {
    /// Decodes a 2-bit field value.
    #[inline]
    pub const fn from_bits(v: u8) -> PacketPosition {
        match v & 0b11 {
            0b00 => PacketPosition::Middle,
            0b01 => PacketPosition::Last,
            0b10 => PacketPosition::First,
            _ => PacketPosition::Single,
        }
    }

    /// Returns the 2-bit field value.
    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }
}

/// Encryption status of a packet (the `KK` field).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[repr(u8)]
#[non_exhaustive]
pub enum PacketEncryption {
    /// Not encrypted.
    #[default]
    None = 0b00,
    /// Encrypted with the even key.
    Even = 0b01,
    /// Encrypted with the odd key.
    Odd = 0b10,
    /// Both keys present (control packets only).
    Both = 0b11,
}

impl PacketEncryption {
    /// Decodes a 2-bit field value.
    #[inline]
    pub const fn from_bits(v: u8) -> PacketEncryption {
        match v & 0b11 {
            0b00 => PacketEncryption::None,
            0b01 => PacketEncryption::Even,
            0b10 => PacketEncryption::Odd,
            _ => PacketEncryption::Both,
        }
    }

    /// Returns the 2-bit field value.
    #[inline]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    /// Returns the other single-key slot (the SRT key-rotation toggle). `Even`
    /// maps to `Odd`; every other value (including `Odd`, `None`, `Both`) maps to
    /// `Even`.
    #[inline]
    pub const fn opposite(self) -> PacketEncryption {
        match self {
            PacketEncryption::Even => PacketEncryption::Odd,
            _ => PacketEncryption::Even,
        }
    }
}

/// The data-packet-specific portion of a header.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct DataHeader {
    /// 31-bit sequence number.
    pub sequence_number: u32,
    /// Position within the message.
    pub position: PacketPosition,
    /// In-order delivery flag.
    pub order: bool,
    /// Encryption status.
    pub encryption: PacketEncryption,
    /// Whether this packet is a retransmission.
    pub retransmitted: bool,
    /// 26-bit message number.
    pub message_number: u32,
}

/// The control-packet-specific portion of a header.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ControlHeader {
    /// Control packet type.
    pub control_type: CtrlType,
    /// Sub-type (used by handshake extensions; zero otherwise).
    pub sub_type: SubType,
    /// Type-specific information (e.g. the ACK sub-sequence number).
    pub type_specific: u32,
}

impl Default for CtrlType {
    fn default() -> CtrlType {
        CtrlType::HANDSHAKE
    }
}

impl Default for SubType {
    fn default() -> SubType {
        SubType::NONE
    }
}

/// The body of a header — either a control or a data packet. The high bit of
/// the first wire word selects between the two.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum HeaderBody {
    /// A control packet.
    Control(ControlHeader),
    /// A data packet.
    Data(DataHeader),
}

impl Default for HeaderBody {
    fn default() -> HeaderBody {
        HeaderBody::Data(DataHeader::default())
    }
}

/// The 16-byte SRT packet header.
///
/// SRT packets are either control or data packets, distinguished by the high
/// bit of the first 32-bit word, modelled here by [`HeaderBody`]. The `addr`
/// field is I/O metadata (the packet's peer address) and is not part of the
/// wire format.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Header {
    /// Peer address (I/O metadata, not serialised).
    pub addr: Option<SocketAddr>,
    /// Packet timestamp in microseconds since connection start (wraps at 2^32).
    pub timestamp: u32,
    /// Destination SRT socket ID.
    pub destination_socket_id: u32,
    /// Control- or data-specific fields.
    pub body: HeaderBody,
}

impl Header {
    /// Returns `true` if this is a control packet.
    #[inline]
    pub const fn is_control(&self) -> bool {
        matches!(self.body, HeaderBody::Control(_))
    }

    /// Returns the control-specific fields, if this is a control packet.
    #[inline]
    pub const fn control(&self) -> Option<&ControlHeader> {
        match &self.body {
            HeaderBody::Control(c) => Some(c),
            HeaderBody::Data(_) => None,
        }
    }

    /// Returns the data-specific fields, if this is a data packet.
    #[inline]
    pub const fn data(&self) -> Option<&DataHeader> {
        match &self.body {
            HeaderBody::Data(d) => Some(d),
            HeaderBody::Control(_) => None,
        }
    }

    /// Returns the control type, if this is a control packet.
    #[inline]
    pub fn control_type(&self) -> Option<CtrlType> {
        self.control().map(|c| c.control_type)
    }

    /// Serialises the header into the first [`HEADER_SIZE`] bytes of `buf`.
    ///
    /// # Panics
    /// Panics if `buf` is shorter than [`HEADER_SIZE`].
    pub fn marshal(&self, buf: &mut [u8]) {
        let buf = &mut buf[..HEADER_SIZE];

        match self.body {
            HeaderBody::Control(c) => {
                put_u16(buf, 0, c.control_type.0 | 0x8000);
                put_u16(buf, 2, c.sub_type.0);
                put_u32(buf, 4, c.type_specific);
            }
            HeaderBody::Data(d) => {
                put_u32(buf, 0, d.sequence_number & 0x7FFF_FFFF);
                let mut field = 0u32;
                field |= (d.position.bits() as u32 & 0b11) << 30;
                if d.order {
                    field |= 1 << 29;
                }
                field |= (d.encryption.bits() as u32 & 0b11) << 27;
                if d.retransmitted {
                    field |= 1 << 26;
                }
                field |= d.message_number & 0x03FF_FFFF;
                put_u32(buf, 4, field);
            }
        }

        put_u32(buf, 8, self.timestamp);
        put_u32(buf, 12, self.destination_socket_id);
    }

    /// Parses a 16-byte header from `buf`, leaving `addr` as `None`.
    pub fn unmarshal(buf: &[u8]) -> Result<Header, Error> {
        if buf.len() < HEADER_SIZE {
            return Err(Error::HeaderTooShort(buf.len()));
        }

        let is_control = (buf[0] & 0x80) != 0;
        let body = if is_control {
            HeaderBody::Control(ControlHeader {
                control_type: CtrlType(get_u16(buf, 0) & 0x7FFF),
                sub_type: SubType(get_u16(buf, 2)),
                type_specific: get_u32(buf, 4),
            })
        } else {
            let field = get_u32(buf, 4);
            HeaderBody::Data(DataHeader {
                sequence_number: get_u32(buf, 0) & 0x7FFF_FFFF,
                position: PacketPosition::from_bits(((field >> 30) & 0b11) as u8),
                order: (field >> 29) & 1 != 0,
                encryption: PacketEncryption::from_bits(((field >> 27) & 0b11) as u8),
                retransmitted: (field >> 26) & 1 != 0,
                message_number: field & 0x03FF_FFFF,
            })
        };

        Ok(Header {
            addr: None,
            timestamp: get_u32(buf, 8),
            destination_socket_id: get_u32(buf, 12),
            body,
        })
    }
}
