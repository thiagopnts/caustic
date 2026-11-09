//! SRT packet wire format: the 16-byte header, the packet container, and the
//! Control Information Fields (CIFs) carried by control packets.
//!
//! The central type is [`Packet`], a [`Header`] plus a [`Bytes`] payload. For
//! data packets the payload is media; for control packets it is a CIF, which
//! can be (de)serialised via the [`Cif`] trait or the
//! [`Packet::marshal_cif`] / [`Packet::unmarshal_cif`] helpers.
//!
//! Parsing never panics on malformed input — it returns an [`Error`] — and all
//! multi-byte fields are big-endian, as required by the protocol.

mod cif;
mod header;

use bytes::{Bytes, BytesMut};

pub use cif::{
    CifHandshake, CifHandshakeExtension, CifKeyMaterial, GroupExtension, HandshakeType,
    flags,
};
pub use header::{
    ControlHeader, CtrlType, DataHeader, Header, HeaderBody, PacketEncryption,
    PacketPosition, SubType,
};

/// Fixed size of an SRT packet header, in bytes.
pub const HEADER_SIZE: usize = 16;

/// Combined IP + UDP + SRT header overhead per packet (20 + 8 + 16).
pub const WIRE_HEADER_SIZE: usize = 44;

/// Default maximum payload size (MTU 1500 − [`WIRE_HEADER_SIZE`]).
pub const MAX_PAYLOAD_SIZE: usize = 1456;

// ---- Little big-endian helpers (panic-free at fixed, in-bounds offsets) ----

#[inline]
pub(crate) fn get_u16(b: &[u8], i: usize) -> u16 {
    u16::from_be_bytes([b[i], b[i + 1]])
}

#[inline]
pub(crate) fn get_u32(b: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

#[inline]
pub(crate) fn put_u16(b: &mut [u8], i: usize, v: u16) {
    b[i..i + 2].copy_from_slice(&v.to_be_bytes());
}

#[inline]
pub(crate) fn put_u32(b: &mut [u8], i: usize, v: u32) {
    b[i..i + 4].copy_from_slice(&v.to_be_bytes());
}

/// Errors produced while parsing or serialising packets and CIFs.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A header was shorter than [`HEADER_SIZE`].
    #[error("packet: header too short ({0} bytes)")]
    HeaderTooShort(usize),
    /// Raw packet data was shorter than [`HEADER_SIZE`].
    #[error("packet: data too short ({0} bytes)")]
    PacketTooShort(usize),
    /// The destination buffer for [`Packet::marshal`] was too small.
    #[error("packet: buffer too small ({got} < {needed})")]
    BufferTooSmall {
        /// Available bytes.
        got: usize,
        /// Required bytes.
        needed: usize,
    },
    /// An ACK CIF was shorter than its minimum (4 bytes).
    #[error("packet: ACK CIF too short ({0} bytes)")]
    AckTooShort(usize),
    /// A NAK range was missing its end word.
    #[error("packet: NAK range incomplete at offset {0}")]
    NakRangeIncomplete(usize),
    /// A NAK loss list exceeded the safety bound.
    #[error("packet: NAK loss list too large ({0} entries)")]
    NakLossListTooLarge(usize),
    /// A drop-request CIF was shorter than 12 bytes.
    #[error("packet: DropReq CIF too short ({0} bytes)")]
    DropReqTooShort(usize),
    /// A handshake CIF was shorter than its 48-byte base.
    #[error("packet: handshake CIF too short ({0} bytes)")]
    HandshakeTooShort(usize),
    /// The handshake encryption field held an unsupported value.
    #[error("packet: invalid encryption field ({0})")]
    InvalidEncryptionField(u16),
    /// A handshake extension claimed more data than was present.
    #[error("packet: extension {ext} truncated ({got} < {want})")]
    ExtensionTruncated {
        /// Extension type.
        ext: SubType,
        /// Bytes available.
        got: usize,
        /// Bytes claimed.
        want: usize,
    },
    /// The same extension type appeared twice in one handshake.
    #[error("packet: duplicate extension type {0}")]
    DuplicateExtension(SubType),
    /// An HSREQ/HSRSP extension was not exactly 12 bytes.
    #[error("packet: HS extension wrong length ({0})")]
    HsExtensionWrongLength(usize),
    /// A stream-ID extension exceeded 512 bytes.
    #[error("packet: stream ID too long ({0})")]
    StreamIdTooLong(usize),
    /// An HSREQ/HSRSP extension body was shorter than 12 bytes.
    #[error("packet: HS extension too short ({0} bytes)")]
    HsExtensionTooShort(usize),
    /// A key-material extension was shorter than its 16-byte header.
    #[error("packet: KM extension too short ({0} bytes)")]
    KeyMaterialTooShort(usize),
    /// A key-material extension failed validation.
    #[error("packet: KM: {0}")]
    KeyMaterial(&'static str),
    /// A CIF marshaller failed.
    #[error("packet: {0}")]
    Marshal(&'static str),
}

/// A Control Information Field: the (de)serialisable payload of a control
/// packet.
pub trait Cif: Sized {
    /// Serialises this CIF into a fresh buffer.
    fn marshal_cif(&self) -> Result<Bytes, Error>;
    /// Parses this CIF from `data`.
    fn unmarshal_cif(data: &[u8]) -> Result<Self, Error>;
}

/// An SRT packet: a [`Header`] and a payload.
///
/// The payload is a [`Bytes`] handle, so cloning a packet shares the buffer
/// rather than copying it. For data packets the payload is media content; for
/// control packets it is the marshalled CIF.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct Packet {
    /// The packet header.
    pub header: Header,
    /// The packet payload (media data, or a marshalled CIF).
    pub data: Bytes,
}

impl Packet {
    /// Creates an empty data packet addressed to `addr`.
    pub fn new(addr: Option<std::net::SocketAddr>) -> Packet {
        Packet {
            header: Header {
                addr,
                ..Default::default()
            },
            data: Bytes::new(),
        }
    }

    /// Creates a control packet of the given type.
    pub fn new_control(
        addr: Option<std::net::SocketAddr>,
        control_type: CtrlType,
        destination_socket_id: u32,
        timestamp: u32,
    ) -> Packet {
        Packet {
            header: Header {
                addr,
                timestamp,
                destination_socket_id,
                body: HeaderBody::Control(ControlHeader {
                    control_type,
                    ..Default::default()
                }),
            },
            data: Bytes::new(),
        }
    }

    /// Creates a data packet with the given sequence number and payload.
    ///
    /// The packet position defaults to [`PacketPosition::Single`] and the
    /// message number to 1.
    pub fn new_data(
        addr: Option<std::net::SocketAddr>,
        sequence_number: u32,
        timestamp: u32,
        destination_socket_id: u32,
        payload: impl Into<Bytes>,
    ) -> Packet {
        Packet {
            header: Header {
                addr,
                timestamp,
                destination_socket_id,
                body: HeaderBody::Data(DataHeader {
                    sequence_number,
                    position: PacketPosition::Single,
                    message_number: 1,
                    ..Default::default()
                }),
            },
            data: payload.into(),
        }
    }

    /// Parses an SRT packet from raw bytes received from `addr`.
    ///
    /// The payload is copied into an owned [`Bytes`].
    pub fn parse(
        rawdata: &[u8],
        addr: Option<std::net::SocketAddr>,
    ) -> Result<Packet, Error> {
        if rawdata.len() < HEADER_SIZE {
            return Err(Error::PacketTooShort(rawdata.len()));
        }

        let mut header = Header::unmarshal(&rawdata[..HEADER_SIZE])?;
        header.addr = addr;

        Ok(Packet {
            header,
            data: Bytes::copy_from_slice(&rawdata[HEADER_SIZE..]),
        })
    }

    /// Serialises the packet into `buf`, returning the number of bytes written.
    pub fn marshal(&self, buf: &mut [u8]) -> Result<usize, Error> {
        let needed = HEADER_SIZE + self.data.len();
        if buf.len() < needed {
            return Err(Error::BufferTooSmall {
                got: buf.len(),
                needed,
            });
        }
        self.header.marshal(&mut buf[..HEADER_SIZE]);
        buf[HEADER_SIZE..needed].copy_from_slice(&self.data);
        Ok(needed)
    }

    /// Serialises the packet into a freshly allocated buffer.
    pub fn marshal_to(&self) -> Bytes {
        let mut buf = BytesMut::zeroed(HEADER_SIZE + self.data.len());
        // Infallible: the buffer is exactly sized.
        let _ = self.marshal(&mut buf);
        buf.freeze()
    }

    /// Replaces the packet payload.
    pub fn set_data(&mut self, data: impl Into<Bytes>) {
        self.data = data.into();
    }

    /// Returns the payload length.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// Returns `true` if the payload is empty.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Serialises `cif` into the packet payload.
    pub fn marshal_cif<C: Cif>(&mut self, cif: &C) -> Result<(), Error> {
        self.data = cif.marshal_cif()?;
        Ok(())
    }

    /// Parses the packet payload as a CIF of type `C`.
    pub fn unmarshal_cif<C: Cif>(&self) -> Result<C, Error> {
        C::unmarshal_cif(&self.data)
    }
}

// ---- ACK ------------------------------------------------------------------

/// An ACK Control Information Field (Section 3.2.3).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CifAck {
    /// Sequence number of the last acknowledged packet (+1).
    pub last_ack_packet_sequence_number: u32,
    /// Round-trip time, in microseconds.
    pub rtt: u32,
    /// Round-trip-time variance, in microseconds.
    pub rtt_variance: u32,
    /// Available receiver buffer size, in packets.
    pub available_buffer_size: u32,
    /// Packet receiving rate, in packets/sec.
    pub packets_receiving_rate: u32,
    /// Estimated link capacity, in packets/sec.
    pub estimated_link_capacity: u32,
    /// Receiving rate, in bytes/sec.
    pub receiving_rate: u32,
}

impl CifAck {
    /// Marshals only the first four fields (16 bytes) — a "small" ACK.
    pub fn marshal_small(&self) -> Bytes {
        let mut buf = [0u8; 16];
        put_u32(&mut buf, 0, self.last_ack_packet_sequence_number);
        put_u32(&mut buf, 4, self.rtt);
        put_u32(&mut buf, 8, self.rtt_variance);
        put_u32(&mut buf, 12, self.available_buffer_size);
        Bytes::copy_from_slice(&buf)
    }

    /// Marshals the first six fields (24 bytes) for pre-v1.0.3 peers.
    pub fn marshal_udt_base(&self) -> Bytes {
        let mut buf = [0u8; 24];
        put_u32(&mut buf, 0, self.last_ack_packet_sequence_number);
        put_u32(&mut buf, 4, self.rtt);
        put_u32(&mut buf, 8, self.rtt_variance);
        put_u32(&mut buf, 12, self.available_buffer_size);
        put_u32(&mut buf, 16, self.packets_receiving_rate);
        put_u32(&mut buf, 20, self.estimated_link_capacity);
        Bytes::copy_from_slice(&buf)
    }

    /// Marshals all eight fields (32 bytes) for v1.0.2 peers, appending the
    /// `xm_rate` (transmission rate) field.
    pub fn marshal_v102(&self, xm_rate: u32) -> Bytes {
        let mut buf = [0u8; 32];
        put_u32(&mut buf, 0, self.last_ack_packet_sequence_number);
        put_u32(&mut buf, 4, self.rtt);
        put_u32(&mut buf, 8, self.rtt_variance);
        put_u32(&mut buf, 12, self.available_buffer_size);
        put_u32(&mut buf, 16, self.packets_receiving_rate);
        put_u32(&mut buf, 20, self.estimated_link_capacity);
        put_u32(&mut buf, 24, self.receiving_rate);
        put_u32(&mut buf, 28, xm_rate);
        Bytes::copy_from_slice(&buf)
    }
}

impl Cif for CifAck {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        let mut buf = [0u8; 28];
        put_u32(&mut buf, 0, self.last_ack_packet_sequence_number);
        put_u32(&mut buf, 4, self.rtt);
        put_u32(&mut buf, 8, self.rtt_variance);
        put_u32(&mut buf, 12, self.available_buffer_size);
        put_u32(&mut buf, 16, self.packets_receiving_rate);
        put_u32(&mut buf, 20, self.estimated_link_capacity);
        put_u32(&mut buf, 24, self.receiving_rate);
        Ok(Bytes::copy_from_slice(&buf))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifAck, Error> {
        if data.len() < 4 {
            return Err(Error::AckTooShort(data.len()));
        }

        // 4 bytes = Lite ACK, 16 = Small ACK, 28 = Full ACK.
        let mut ack = CifAck {
            last_ack_packet_sequence_number: get_u32(data, 0),
            ..Default::default()
        };
        if data.len() >= 16 {
            ack.rtt = get_u32(data, 4);
            ack.rtt_variance = get_u32(data, 8);
            ack.available_buffer_size = get_u32(data, 12);
        }
        if data.len() >= 28 {
            ack.packets_receiving_rate = get_u32(data, 16);
            ack.estimated_link_capacity = get_u32(data, 20);
            ack.receiving_rate = get_u32(data, 24);
        }
        Ok(ack)
    }
}

// ---- NAK ------------------------------------------------------------------

/// A NAK Control Information Field (Section 3.2.4): the sequence numbers of
/// lost packets, encoded as individual numbers or ranges.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct CifNak {
    /// Lost sequence numbers (ranges expanded).
    pub loss_list: Vec<u32>,
}

impl CifNak {
    /// Maximum number of losses accepted while decoding, to bound memory
    /// against malicious peers (the default flow-control window).
    const MAX_LOSSES: usize = 8192;
}

impl Cif for CifNak {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        if self.loss_list.is_empty() {
            return Ok(Bytes::new());
        }

        let mut encoded: Vec<u32> = Vec::with_capacity(self.loss_list.len());
        let mut i = 0;
        while i < self.loss_list.len() {
            let start = self.loss_list[i];
            let mut end = start;
            // Extend the contiguous range.
            while i + 1 < self.loss_list.len() && self.loss_list[i + 1] == end + 1 {
                i += 1;
                end = self.loss_list[i];
            }
            if start == end {
                encoded.push(start & 0x7FFF_FFFF);
            } else {
                encoded.push(start | 0x8000_0000);
                encoded.push(end & 0x7FFF_FFFF);
            }
            i += 1;
        }

        let mut buf = vec![0u8; encoded.len() * 4];
        for (j, v) in encoded.iter().enumerate() {
            put_u32(&mut buf, j * 4, *v);
        }
        Ok(Bytes::from(buf))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifNak, Error> {
        let mut loss_list = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            let val = get_u32(data, i);
            if val & 0x8000_0000 != 0 {
                if i + 7 >= data.len() {
                    return Err(Error::NakRangeIncomplete(i));
                }
                let start = val & 0x7FFF_FFFF;
                let end = get_u32(data, i + 4) & 0x7FFF_FFFF;
                let mut seq = start;
                while seq != (end + 1) & 0x7FFF_FFFF {
                    loss_list.push(seq);
                    if loss_list.len() > CifNak::MAX_LOSSES {
                        return Err(Error::NakLossListTooLarge(loss_list.len()));
                    }
                    seq = (seq + 1) & 0x7FFF_FFFF;
                }
                i += 8;
            } else {
                loss_list.push(val);
                i += 4;
            }
        }
        Ok(CifNak { loss_list })
    }
}

// ---- Shutdown -------------------------------------------------------------

/// An empty CIF for shutdown control packets.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CifShutdown;

impl Cif for CifShutdown {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        Ok(Bytes::new())
    }
    fn unmarshal_cif(_data: &[u8]) -> Result<CifShutdown, Error> {
        Ok(CifShutdown)
    }
}

// ---- Drop request ---------------------------------------------------------

/// A Drop Request Control Information Field.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct CifDropReq {
    /// Message ID to drop.
    pub msg_id: u32,
    /// First sequence number of the dropped range.
    pub first_seq_no: u32,
    /// Last sequence number of the dropped range.
    pub last_seq_no: u32,
}

impl Cif for CifDropReq {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        let mut buf = [0u8; 12];
        put_u32(&mut buf, 0, self.msg_id);
        put_u32(&mut buf, 4, self.first_seq_no);
        put_u32(&mut buf, 8, self.last_seq_no);
        Ok(Bytes::copy_from_slice(&buf))
    }

    fn unmarshal_cif(data: &[u8]) -> Result<CifDropReq, Error> {
        if data.len() < 12 {
            return Err(Error::DropReqTooShort(data.len()));
        }
        Ok(CifDropReq {
            msg_id: get_u32(data, 0),
            first_seq_no: get_u32(data, 4),
            last_seq_no: get_u32(data, 8),
        })
    }
}

#[cfg(test)]
mod tests;
