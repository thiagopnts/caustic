//! The SRT connection-handshake message layer.
//!
//! This module builds and parses the control packets exchanged during the SRT
//! handshake — both the caller/listener two-phase flow (INDUCTION then
//! CONCLUSION) and the rendezvous flow (WAVEHAND / CONCLUSION / AGREEMENT) —
//! plus the post-handshake `UMSG_EXT` extension messages used in HSv4 mode.
//!
//! It is pure message construction over [`crate::packet`]: the connection
//! state machine decides when to send each message. The
//! [`SynCookie`] generator provides listener-side protection against spoofed
//! handshakes; its time source is injected so the layer stays runtime-agnostic.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use md5::{Digest, Md5};

use crate::packet::{
    CifHandshake, CifHandshakeExtension, CifKeyMaterial, CtrlType, GroupExtension,
    HandshakeType, HeaderBody, Packet, SubType, flags,
};

mod rendezvous;
pub use rendezvous::{
    RdvSide, RdvState, RdvTransition, rdv_cookie_contest, rdv_switch_state,
};

/// SRT library version advertised in handshakes (v1.5.3).
pub const SRT_VERSION: u32 = 0x01_05_03;
/// Magic number placed in the listener INDUCTION response extension field.
pub const SRT_MAGIC: u16 = 0x4A17;
/// `ExtensionField` value marking a UDT v4 DGRAM handshake.
pub const UDT_V4_MARKER: u16 = 2;

/// Default SRT feature flags for HSREQ/HSRSP.
pub const DEFAULT_FLAGS: u32 = flags::TSBPD_SEND
    | flags::TSBPD_RECV
    | flags::CRYPT
    | flags::TLPKTDROP
    | flags::PERIODIC_NAK
    | flags::REXMIT;

/// Errors produced by the handshake layer.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The system random source failed.
    #[error("handshake: random source failure")]
    Random,
    /// An HSREQ extension payload was shorter than 12 bytes.
    #[error("handshake: HSREQ data too short ({0} bytes)")]
    HsreqTooShort(usize),
    /// A nested CIF failed to marshal.
    #[error("handshake: {0}")]
    Packet(#[from] crate::packet::Error),
}

/// Connection parameters present in every handshake CIF.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConnInfo {
    /// Sender's SRT socket ID.
    pub socket_id: u32,
    /// Initial packet sequence number.
    pub isn: u32,
    /// Maximum transmission unit size.
    pub mss: u32,
    /// Maximum flow-control window size.
    pub fc: u32,
}

/// The optional extension content of a CONCLUSION handshake.
#[derive(Clone, Debug, Default)]
pub struct ConclusionExt {
    /// Receiver TSBPD delay, in milliseconds.
    pub recv_latency: u16,
    /// Sender TSBPD delay, in milliseconds.
    pub send_latency: u16,
    /// SRT feature flags; 0 selects [`DEFAULT_FLAGS`].
    pub srt_flags: u32,
    /// Stream ID (omitted when empty).
    pub stream_id: Option<String>,
    /// Congestion controller; `None` selects `"live"`.
    pub congestion: Option<String>,
    /// Packet-filter (FEC) configuration (omitted when empty).
    pub filter: Option<String>,
    /// Group (bonding) membership.
    pub group: Option<GroupExtension>,
    /// Key material for encryption negotiation.
    pub km: Option<CifKeyMaterial>,
}

impl ConclusionExt {
    /// Applies the shared extension fields to a CONCLUSION handshake CIF.
    fn apply(&self, hs: &mut CifHandshake) {
        let srt_flags = if self.srt_flags == 0 {
            DEFAULT_FLAGS
        } else {
            self.srt_flags
        };
        hs.hs = Some(CifHandshakeExtension {
            srt_version: SRT_VERSION,
            srt_flags,
            recv_tsbpd_delay: self.recv_latency,
            send_tsbpd_delay: self.send_latency,
        });
        hs.stream_id = self.stream_id.clone().filter(|s| !s.is_empty());
        hs.congestion = Some(self.congestion.clone().unwrap_or_else(|| "live".into()));
        hs.filter = self.filter.clone().filter(|s| !s.is_empty());
        hs.group = self.group.filter(|g| g.group_id != 0);
        hs.km = self.km.clone();
    }
}

/// Encodes a PBKEYLEN (0/16/24/32 bytes) as a handshake encryption field
/// (`keyLen >> 3`: 16→2, 24→3, 32→4, 0→0).
fn enc_field(key_length: usize) -> u16 {
    if key_length > 0 {
        (key_length >> 3) as u16
    } else {
        0
    }
}

fn extract_ip(addr: Option<SocketAddr>) -> Option<IpAddr> {
    Some(addr.map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |a| a.ip()))
}

/// Marshals a handshake CIF into a fresh control packet. Infallible for the
/// CIFs constructed in this module (their key material is always valid).
fn handshake_packet(
    addr: Option<SocketAddr>,
    dest_socket_id: u32,
    hs: &CifHandshake,
) -> Packet {
    let mut p = Packet::new_control(addr, CtrlType::HANDSHAKE, dest_socket_id, 0);
    p.marshal_cif(hs).expect("handshake CIF marshals");
    p
}

// ---- Caller / listener handshake ------------------------------------------

/// Builds the caller's initial INDUCTION handshake.
pub fn build_induction(info: ConnInfo, addr: Option<SocketAddr>) -> Packet {
    let hs = CifHandshake {
        version: 4,
        encryption_field: 0,
        extension_field: UDT_V4_MARKER,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::INDUCTION,
        srt_socket_id: info.socket_id,
        syn_cookie: 0,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, 0, &hs)
}

/// Builds the listener's INDUCTION response carrying the SYN cookie.
///
/// `key_length` is the configured PBKEYLEN in bytes (0/16/24/32), advertised in
/// the encryption field.
pub fn build_induction_response(
    caller_hs: &CifHandshake,
    cookie: u32,
    listener_addr: Option<SocketAddr>,
    caller_addr: Option<SocketAddr>,
    key_length: usize,
) -> Packet {
    let hs = CifHandshake {
        version: 5,
        encryption_field: enc_field(key_length),
        extension_field: SRT_MAGIC,
        initial_packet_sequence_number: caller_hs.initial_packet_sequence_number,
        max_transmission_unit_size: caller_hs.max_transmission_unit_size,
        max_flow_window_size: caller_hs.max_flow_window_size,
        handshake_type: HandshakeType::INDUCTION,
        srt_socket_id: 0, // listener doesn't reveal its ID yet
        syn_cookie: cookie,
        peer_ip: extract_ip(listener_addr),
        ..Default::default()
    };
    handshake_packet(caller_addr, caller_hs.srt_socket_id, &hs)
}

/// Builds the caller's CONCLUSION handshake with extensions.
pub fn build_conclusion(
    info: ConnInfo,
    cookie: u32,
    ext: &ConclusionExt,
    addr: Option<SocketAddr>,
) -> Packet {
    let mut hs = CifHandshake {
        version: 5,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: info.socket_id,
        syn_cookie: cookie,
        peer_ip: extract_ip(addr),
        is_request: true,
        ..Default::default()
    };
    ext.apply(&mut hs);
    handshake_packet(addr, 0, &hs)
}

/// Builds the listener's CONCLUSION response.
pub fn build_conclusion_response(
    info: ConnInfo,
    caller_socket_id: u32,
    ext: &ConclusionExt,
    addr: Option<SocketAddr>,
) -> Packet {
    let mut hs = CifHandshake {
        version: 5,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: info.socket_id,
        syn_cookie: 0,
        peer_ip: extract_ip(addr),
        is_request: false,
        ..Default::default()
    };
    ext.apply(&mut hs);
    handshake_packet(addr, caller_socket_id, &hs)
}

/// Builds the caller's HSv4 CONCLUSION (basic UDT, no SRT extensions).
pub fn build_conclusion_v4(
    info: ConnInfo,
    cookie: u32,
    addr: Option<SocketAddr>,
) -> Packet {
    let hs = CifHandshake {
        version: 4,
        encryption_field: 0,
        extension_field: UDT_V4_MARKER,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: info.socket_id,
        syn_cookie: cookie,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, 0, &hs)
}

/// Builds the listener's HSv4 CONCLUSION response (basic UDT, no extensions).
pub fn build_conclusion_response_v4(
    info: ConnInfo,
    caller_socket_id: u32,
    addr: Option<SocketAddr>,
) -> Packet {
    let hs = CifHandshake {
        version: 4,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: info.socket_id,
        syn_cookie: 0,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, caller_socket_id, &hs)
}

/// Builds an HSv5 rejection handshake carrying `reason` (a code ≥ 1000),
/// addressed to the caller. The caller's dialer recognises the rejection type
/// and aborts the handshake.
pub fn build_rejection(
    reason: HandshakeType,
    caller_socket_id: u32,
    addr: Option<SocketAddr>,
) -> Packet {
    let hs = CifHandshake {
        version: 5,
        handshake_type: reason,
        srt_socket_id: 0,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, caller_socket_id, &hs)
}

// ---- Rendezvous handshake -------------------------------------------------

/// Builds a WAVEHAND handshake for rendezvous mode.
pub fn build_wavehand(
    info: ConnInfo,
    cookie: u32,
    key_length: usize,
    addr: Option<SocketAddr>,
) -> Packet {
    let hs = CifHandshake {
        version: 5,
        encryption_field: enc_field(key_length),
        extension_field: 0,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::WAVEHAND,
        srt_socket_id: info.socket_id,
        syn_cookie: cookie,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, 0, &hs)
}

/// Builds an AGREEMENT packet, sent by the rendezvous initiator to finalize.
pub fn build_agreement(
    info: ConnInfo,
    peer_socket_id: u32,
    addr: Option<SocketAddr>,
) -> Packet {
    let hs = CifHandshake {
        version: 5,
        encryption_field: 0,
        extension_field: 0,
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::AGREEMENT,
        srt_socket_id: info.socket_id,
        syn_cookie: 0,
        peer_ip: extract_ip(addr),
        ..Default::default()
    };
    handshake_packet(addr, peer_socket_id, &hs)
}

/// Builds a CONCLUSION for rendezvous mode.
///
/// Unlike [`build_conclusion`], the destination socket ID is the peer's, and
/// PBKEYLEN is always advertised (CONCLUSION may be the first message a party
/// receives). `is_request` selects HSREQ/KMREQ (initiator) versus HSRSP/KMRSP
/// (responder); `has_ext` controls whether any extensions are included.
#[allow(clippy::too_many_arguments)]
pub fn build_rendezvous_conclusion(
    info: ConnInfo,
    peer_socket_id: u32,
    cookie: u32,
    is_request: bool,
    ext: &ConclusionExt,
    has_ext: bool,
    key_length: usize,
    addr: Option<SocketAddr>,
) -> Packet {
    let mut hs = CifHandshake {
        version: 5,
        encryption_field: enc_field(key_length),
        initial_packet_sequence_number: info.isn,
        max_transmission_unit_size: info.mss,
        max_flow_window_size: info.fc,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: info.socket_id,
        syn_cookie: cookie,
        peer_ip: extract_ip(addr),
        is_request,
        ..Default::default()
    };
    if has_ext {
        ext.apply(&mut hs);
    }
    handshake_packet(addr, peer_socket_id, &hs)
}

// ---- HSv4 post-handshake UMSG_EXT messages --------------------------------

fn set_sub_type(p: &mut Packet, sub_type: SubType) {
    if let HeaderBody::Control(c) = &mut p.header.body {
        c.sub_type = sub_type;
    }
}

fn build_ext_hs(
    sub_type: SubType,
    dest_socket_id: u32,
    srt_version: u32,
    srt_flags: u32,
    latency: u16,
    addr: Option<SocketAddr>,
) -> Packet {
    let mut p = Packet::new_control(addr, CtrlType::USER, dest_socket_id, 0);
    set_sub_type(&mut p, sub_type);
    let srt_flags = if srt_flags == 0 {
        DEFAULT_FLAGS
    } else {
        srt_flags
    };
    let mut buf = [0u8; 12];
    buf[0..4].copy_from_slice(&srt_version.to_be_bytes());
    buf[4..8].copy_from_slice(&srt_flags.to_be_bytes());
    buf[8..12].copy_from_slice(&(latency as u32).to_be_bytes());
    p.set_data(buf.to_vec());
    p
}

/// Builds a `UMSG_EXT` packet carrying an HSREQ payload (HSv4 mode).
pub fn build_ext_hsreq(
    dest_socket_id: u32,
    srt_version: u32,
    srt_flags: u32,
    latency: u16,
    addr: Option<SocketAddr>,
) -> Packet {
    build_ext_hs(
        SubType::HSREQ,
        dest_socket_id,
        srt_version,
        srt_flags,
        latency,
        addr,
    )
}

/// Builds a `UMSG_EXT` packet carrying an HSRSP payload (HSv4 mode).
pub fn build_ext_hsrsp(
    dest_socket_id: u32,
    srt_version: u32,
    srt_flags: u32,
    latency: u16,
    addr: Option<SocketAddr>,
) -> Packet {
    build_ext_hs(
        SubType::HSRSP,
        dest_socket_id,
        srt_version,
        srt_flags,
        latency,
        addr,
    )
}

fn build_ext_km(
    sub_type: SubType,
    dest_socket_id: u32,
    km: &CifKeyMaterial,
    addr: Option<SocketAddr>,
) -> Result<Packet, Error> {
    use crate::packet::Cif;
    let mut p = Packet::new_control(addr, CtrlType::USER, dest_socket_id, 0);
    set_sub_type(&mut p, sub_type);
    p.set_data(km.marshal_cif()?);
    Ok(p)
}

/// Builds a `UMSG_EXT` packet carrying a KMREQ payload (HSv4 mode).
pub fn build_ext_kmreq(
    dest_socket_id: u32,
    km: &CifKeyMaterial,
    addr: Option<SocketAddr>,
) -> Result<Packet, Error> {
    build_ext_km(SubType::KMREQ, dest_socket_id, km, addr)
}

/// Builds a `UMSG_EXT` packet carrying a KMRSP payload (HSv4 mode).
pub fn build_ext_kmrsp(
    dest_socket_id: u32,
    km: &CifKeyMaterial,
    addr: Option<SocketAddr>,
) -> Result<Packet, Error> {
    build_ext_km(SubType::KMRSP, dest_socket_id, km, addr)
}

/// Parses an HSREQ payload from a `UMSG_EXT` packet, returning the SRT version,
/// flags, and (HSv4 single 16-bit) latency.
pub fn parse_ext_hsreq(data: &[u8]) -> Result<(u32, u32, u16), Error> {
    if data.len() < 12 {
        return Err(Error::HsreqTooShort(data.len()));
    }
    let srt_version = u32::from_be_bytes(data[0..4].try_into().unwrap());
    let srt_flags = u32::from_be_bytes(data[4..8].try_into().unwrap());
    let latency = (u32::from_be_bytes(data[8..12].try_into().unwrap()) & 0xFFFF) as u16;
    Ok((srt_version, srt_flags, latency))
}

// ---- Negotiation helpers --------------------------------------------------

/// Negotiates latency as the maximum of each side's requested values.
pub fn negotiate_latency(
    caller_recv: u16,
    caller_send: u16,
    listener_recv: u16,
    listener_send: u16,
) -> (u16, u16) {
    (
        caller_recv.max(listener_recv),
        caller_send.max(listener_send),
    )
}

/// Negotiates the MSS as the smaller of the two values.
pub fn negotiate_mss(caller_mss: u32, listener_mss: u32) -> u32 {
    caller_mss.min(listener_mss)
}

// ---- Random identifiers ---------------------------------------------------

fn random_u32() -> Result<u32, Error> {
    let mut buf = [0u8; 4];
    getrandom::getrandom(&mut buf).map_err(|_| Error::Random)?;
    Ok(u32::from_be_bytes(buf))
}

/// Generates a random non-zero SRT socket ID (0 is reserved for handshakes).
pub fn generate_socket_id() -> Result<u32, Error> {
    Ok(random_u32()?.max(1))
}

/// Generates a random 31-bit initial sequence number.
pub fn generate_isn() -> Result<u32, Error> {
    Ok(random_u32()? & 0x7FFF_FFFF)
}

/// Generates a random non-zero cookie for rendezvous handshakes.
pub fn generate_random_cookie() -> Result<u32, Error> {
    Ok(random_u32()?.max(1))
}

// ---- SYN cookie -----------------------------------------------------------

/// Generates and validates listener-side SYN cookies, protecting against
/// spoofed handshakes.
///
/// The time source is injected: callers pass the current Unix time in seconds
/// so the cookie window (`unix_secs >> 6`, ~64-second granularity) can be
/// computed deterministically and tested without a real clock.
#[derive(Clone)]
pub struct SynCookie {
    secret1: [u8; 16],
    secret2: [u8; 16],
    addr: String,
}

impl SynCookie {
    /// Creates a generator for `listener_addr`, seeded with random secrets.
    pub fn new(listener_addr: impl Into<String>) -> Result<SynCookie, Error> {
        let mut secret1 = [0u8; 16];
        let mut secret2 = [0u8; 16];
        getrandom::getrandom(&mut secret1).map_err(|_| Error::Random)?;
        getrandom::getrandom(&mut secret2).map_err(|_| Error::Random)?;
        Ok(SynCookie {
            secret1,
            secret2,
            addr: listener_addr.into(),
        })
    }

    /// Generates a cookie for `src_addr` at the given Unix time (seconds).
    pub fn generate(&self, src_addr: &str, unix_secs: i64) -> u32 {
        self.compute(src_addr, unix_secs >> 6)
    }

    /// Verifies a cookie for `src_addr`, accepting the current or previous
    /// ~64-second window.
    pub fn verify(&self, src_addr: &str, cookie: u32, unix_secs: i64) -> bool {
        let counter = unix_secs >> 6;
        self.compute(src_addr, counter) == cookie
            || self.compute(src_addr, counter - 1) == cookie
    }

    fn compute(&self, src_addr: &str, counter: i64) -> u32 {
        let mut h = Md5::new();
        h.update(self.secret1);
        h.update(self.addr.as_bytes());
        h.update(src_addr.as_bytes());
        h.update(self.secret2);
        h.update(counter.to_string().as_bytes());
        let sum = h.finalize();
        u32::from_be_bytes([sum[0], sum[1], sum[2], sum[3]])
    }
}

#[cfg(test)]
mod tests;
