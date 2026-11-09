//! The caller side of the SRT handshake (INDUCTION → CONCLUSION).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use super::HandshakeError;
use super::conn::Conn;
use super::mux::{Mux, PacketTransport};
use crate::clock::Microseconds;
use crate::config::{Config, CongestionType};
use crate::conn::{ConnConfig, Connection};
use crate::crypto::Context;
use crate::handshake::{
    ConclusionExt, ConnInfo, SRT_MAGIC, UDT_V4_MARKER, build_conclusion,
    build_conclusion_v4, build_induction, generate_isn, generate_socket_id,
    negotiate_mss,
};
use crate::packet::flags;
use crate::packet::{
    CifHandshake, CifKeyMaterial, CtrlType, HandshakeType, Packet, PacketEncryption,
    WIRE_HEADER_SIZE,
};
use crate::seq::Number;

/// Handshake retransmission interval (the UDP datagram may be lost).
const RETRY: Duration = Duration::from_millis(250);

/// Group membership parameters for a grouped dial: the group's coordinated send
/// ISN (so all member links share one sequence space, matching libsrt's
/// `w_snd_isn = m_iLastSchedSeqNo`) and the group handshake-extension fields.
pub(super) struct GroupDialParams {
    pub isn: u32,
    pub group_id: u32,
    pub group_type: u8,
    pub group_weight: u16,
}

/// Dials an SRT listener at `remote` over `socket`, performing the caller
/// handshake and returning a connected [`Conn`].
pub async fn dial(
    socket: UdpSocket,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    dial_inner(Arc::new(socket), remote, config, None).await
}

/// Dials an SRT listener at `remote` over a custom [`PacketTransport`].
/// Dropping the returned [`Conn`] releases its transport.
pub async fn dial_packet_conn(
    transport: impl PacketTransport,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    dial_inner(Arc::new(transport), remote, config, None).await
}

/// Dials as a member of a bonded group: forces the group's shared ISN and sends
/// the group handshake extension so the listener marks the link group-aware.
pub(super) async fn dial_grouped(
    socket: UdpSocket,
    remote: SocketAddr,
    config: &Config,
    group: GroupDialParams,
) -> Result<Conn, HandshakeError> {
    dial_inner(Arc::new(socket), remote, config, Some(group)).await
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(peer = %remote))
)]
async fn dial_inner(
    socket: Arc<dyn PacketTransport>,
    remote: SocketAddr,
    config: &Config,
    group: Option<GroupDialParams>,
) -> Result<Conn, HandshakeError> {
    let mut cfg = config.clone();
    cfg.validate()?;

    let socket_id = generate_socket_id()?;
    ::log::debug!("starting caller handshake: socket_id={socket_id} peer={remote}");
    let isn = match &group {
        Some(g) => g.isn,
        None => generate_isn()?,
    };
    let info = ConnInfo {
        socket_id,
        isn,
        mss: cfg.mss as u32,
        fc: cfg.fc as u32,
    };

    let (mux, _handshake) = Mux::with_transport(socket, cfg.mss as usize);
    let mut recv = mux.register(socket_id);

    // --- INDUCTION ---
    let induction = build_induction(info, Some(remote));
    mux.send(&induction).await?;
    let (ind_resp, _) = await_handshake(
        &mut recv,
        &mux,
        &induction,
        HandshakeType::INDUCTION,
        cfg.conn_timeout,
    )
    .await?;
    if ind_resp.extension_field != SRT_MAGIC {
        // A legacy HSv4 listener answers INDUCTION with version 4 and the
        // UDT_DGRAM extension marker (no SRT magic). Fall back to the basic UDT
        // (HSv4) handshake; SRT features are then negotiated post-handshake over
        // UMSG_EXT. A grouped dial is HSv5-only, so it still requires the magic.
        if group.is_none()
            && ind_resp.version == 4
            && ind_resp.extension_field == UDT_V4_MARKER
        {
            return dial_conclusion_v4(
                mux,
                recv,
                &cfg,
                info,
                ind_resp.syn_cookie,
                remote,
            )
            .await;
        }
        return Err(HandshakeError::Protocol(
            "listener did not return SRT magic",
        ));
    }
    let cookie = ind_resp.syn_cookie;

    // PBKEYLEN encodes key lengths 16/24/32 as 2/3/4.
    if !cfg.passphrase.is_empty()
        && cfg.key_length == 0
        && matches!(ind_resp.encryption_field, 2..=4)
    {
        cfg.key_length = (ind_resp.encryption_field as i32) << 3;
    }

    // The caller generates the encryption keys and sends them wrapped in KMREQ.
    // Data transmission initially uses the even key slot.
    let mut crypto_ctx: Option<Context> = None;
    let mut active_key = PacketEncryption::None;
    let km = if !cfg.passphrase.is_empty() {
        let ctx = Context::new_with_mode(cfg.key_length_bytes(), cfg.cipher_mode())?;
        let mut km = CifKeyMaterial::default();
        ctx.marshal_km(&mut km, &cfg.passphrase, PacketEncryption::Even)?;
        crypto_ctx = Some(ctx);
        active_key = PacketEncryption::Even;
        Some(km)
    } else {
        None
    };

    let ext = ConclusionExt {
        recv_latency: cfg.recv_latency_ms(),
        send_latency: cfg.peer_latency_ms(),
        srt_flags: cfg.srt_flags(),
        stream_id: non_empty(&cfg.stream_id),
        congestion: Some(cfg.congestion_string().to_string()),
        filter: non_empty(&cfg.packet_filter),
        // A grouped dial advertises the group handshake extension so the listener
        // marks this link group-aware (and echoes it back). The CIF marshal gates
        // emission on group_id != 0.
        group: group.as_ref().map(|g| crate::packet::GroupExtension {
            group_id: g.group_id,
            group_type: g.group_type,
            group_flags: 0,
            group_weight: g.group_weight,
        }),
        km,
    };
    let conclusion = build_conclusion(info, cookie, &ext, Some(remote));
    mux.send(&conclusion).await?;
    let (concl_resp, peer_start_time) = await_handshake(
        &mut recv,
        &mux,
        &conclusion,
        HandshakeType::CONCLUSION,
        cfg.conn_timeout,
    )
    .await?;

    if concl_resp.initial_packet_sequence_number > Number::MAX.value() {
        return Err(HandshakeError::Protocol("peer ISN out of range"));
    }
    // SRT seeds a single sequence space from the caller's ISN: a conformant
    // listener echoes the caller's ISN in its CONCLUSION response. Enforce it
    // (libsrt's caller does the same — core.cpp:4082, rejecting MN_SECURITY on a
    // mismatch). This also keeps send_isn == recv_isn on the caller side.
    if concl_resp.initial_packet_sequence_number != info.isn {
        return Err(HandshakeError::Protocol(
            "listener ISN does not echo caller ISN",
        ));
    }
    if concl_resp.max_flow_window_size < 2 {
        return Err(HandshakeError::Protocol("peer flow window too small"));
    }

    // KMRSP acknowledges the caller's keys. A missing response permits cleartext
    // only when encryption is not enforced. A four-byte KMRSP error rejects the
    // connection before it can enter an unusable crypto state.
    if crypto_ctx.is_some() {
        match &concl_resp.km {
            Some(km) if km.error != 0 => return Err(HandshakeError::Rejected(km.error)),
            Some(_) => {}
            None => {
                if cfg.enforced_encryption.unwrap_or(true) {
                    return Err(HandshakeError::Protocol(
                        "listener did not echo key material (encryption mismatch)",
                    ));
                }
                crypto_ctx = None;
                active_key = PacketEncryption::None;
            }
        }
    }

    // The listener's CONCLUSION response already carries the negotiated latencies
    // (it took the max against its own config), so read them straight through.
    let (recv_latency, peer_send) = match &concl_resp.hs {
        Some(h) => (h.recv_tsbpd_delay, h.send_tsbpd_delay),
        None => (cfg.latency_ms(), 0),
    };

    // Adopt the listener's agreed filter even when no local filter was set, so
    // both directions use the same FEC pipeline.
    let negotiated_filter =
        negotiate_filter(&cfg.packet_filter, concl_resp.filter.as_deref())?;

    let conn_cfg = build_conn_config(
        &cfg,
        &info,
        &concl_resp,
        remote,
        peer_start_time,
        recv_latency,
        peer_send,
        crypto_ctx,
        active_key,
        negotiated_filter,
        false, // caller (dial) side: not the server
        // Our own group id (0 when not a grouped dial); the peer's group fields
        // are read from the listener's echoed group extension inside.
        group.as_ref().map(|g| g.group_id).unwrap_or(0),
        0,     // HSv5 dial: hs_version left at the default (0 ⇒ treated as HSv5)
        false, // HSv5: no post-handshake initiator role
    );
    let connection = Connection::new(conn_cfg);
    Ok(Conn::start(
        connection,
        mux,
        recv,
        socket_id,
        cfg.stream_id.clone(),
        Some(remote),
    ))
}

/// Completes a legacy HSv4 handshake with no SRT extensions. The sender
/// negotiates SRT features afterward via [`Connection::init_hsv4_extensions`].
async fn dial_conclusion_v4(
    mux: Arc<Mux>,
    mut recv: mpsc::Receiver<Packet>,
    cfg: &Config,
    info: ConnInfo,
    cookie: u32,
    remote: SocketAddr,
) -> Result<Conn, HandshakeError> {
    let conclusion = build_conclusion_v4(info, cookie, Some(remote));
    mux.send(&conclusion).await?;
    let (concl_resp, peer_start_time) = await_handshake(
        &mut recv,
        &mux,
        &conclusion,
        HandshakeType::CONCLUSION,
        cfg.conn_timeout,
    )
    .await?;

    if concl_resp.initial_packet_sequence_number > Number::MAX.value() {
        return Err(HandshakeError::Protocol("peer ISN out of range"));
    }
    if concl_resp.max_flow_window_size < 2 {
        return Err(HandshakeError::Protocol("peer flow window too small"));
    }
    // HSv4 adopts the listener's ISN as its receive base rather than requiring
    // the caller's ISN to be echoed.

    let is_initiator = cfg.sender == Some(true);

    // HSv4 encryption is initiator-driven. Install the key before KMREQ and keep
    // its state as SECURING until KMRSP. See `Connection::init_hsv4_extensions`.
    let mut crypto_ctx: Option<Context> = None;
    let mut active_key = PacketEncryption::None;
    if is_initiator && !cfg.passphrase.is_empty() {
        crypto_ctx = Some(Context::new_with_mode(
            cfg.key_length_bytes(),
            cfg.cipher_mode(),
        )?);
        active_key = PacketEncryption::Even;
    }

    // HSv4 requires live congestion control and the message API.
    let mut v4cfg = cfg.clone();
    v4cfg.congestion = Some(CongestionType::Live);
    v4cfg.message_api = Some(true);
    let conn_cfg = build_conn_config(
        &v4cfg,
        &info,
        &concl_resp,
        remote,
        peer_start_time,
        0, // recv latency 0 → Connection::new applies the 120 ms live default
        // The initiator's HSREQ declares this peer/send latency, read back from
        // `peer_tsbpd_delay` by init_hsv4_extensions; a non-initiator leaves it 0.
        if is_initiator {
            cfg.peer_latency_ms()
        } else {
            0
        },
        crypto_ctx,
        active_key,
        String::new(), // no FEC filter in HSv4
        false,         // caller (dial) side: not the server
        0,             // HSv4 has no group extension
        4,             // hs_version = HSv4
        is_initiator,
    );
    let connection = Connection::new(conn_cfg);
    Ok(Conn::start(
        connection,
        mux,
        recv,
        info.socket_id,
        cfg.stream_id.clone(),
        Some(remote),
    ))
}

/// Returns `Some(s)` if `s` is non-empty.
pub(super) fn non_empty(s: &str) -> Option<String> {
    (!s.is_empty()).then(|| s.to_string())
}

/// Negotiates a caller/listener FEC filter. Adopt the peer's filter if present;
/// when both are configured, cols, rows, layout, and ARQ settings must match.
pub(super) fn negotiate_filter(
    local: &str,
    peer: Option<&str>,
) -> Result<String, crate::filter::Error> {
    match peer {
        Some(pf) if !pf.is_empty() => {
            // Always validate the peer's (untrusted) filter — even with no local
            // filter to negotiate against. `Config::parse` bounds cols/rows, so a
            // hostile config is rejected at the handshake gate (REJ_FILTER / dial
            // failure) rather than adopted and either silently dropped by the
            // connection or expanded into a huge FEC allocation.
            let p = crate::filter::Config::parse(pf)?;
            if !local.is_empty() {
                let l = crate::filter::Config::parse(local)?;
                l.negotiate(p)?;
            }
            Ok(pf.to_string())
        }
        _ => Ok(local.to_string()),
    }
}

/// Builds the [`ConnConfig`] from the negotiated handshake.
///
/// `recv_latency_ms` is our negotiated TSBPD receive delay and `peer_send_ms` is
/// the peer's TSBPD delay (how long it buffers before delivery, used to size our
/// sender too-late-drop threshold). The caller computes these per role: the
/// dialer reads them straight from the listener's CONCLUSION response (already
/// the negotiated values), while the listener takes the max of the caller's
/// requested values and its own config (latency negotiation).
#[allow(clippy::too_many_arguments)]
pub(super) fn build_conn_config(
    cfg: &Config,
    info: &ConnInfo,
    peer: &CifHandshake,
    remote: SocketAddr,
    peer_start_time: u32,
    recv_latency_ms: u16,
    peer_send_ms: u16,
    crypto: Option<Context>,
    active_key: PacketEncryption,
    packet_filter: String,
    is_server: bool,
    local_group_id: u32,
    hs_version: u8,
    is_initiator: bool,
) -> ConnConfig {
    let negotiated_mss = negotiate_mss(info.mss, peer.max_transmission_unit_size);
    let mut payload_size = negotiated_mss as usize - WIRE_HEADER_SIZE;
    if cfg.payload_size > 0 && (cfg.payload_size as usize) < payload_size {
        payload_size = cfg.payload_size as usize;
    }
    let fc = (cfg.fc).min(peer.max_flow_window_size as i32).max(2);

    // The peer's SRT extension carries its version and NAK-report flag.
    let (peer_nak_report, peer_srt_version) = match &peer.hs {
        Some(h) => (h.srt_flags & flags::PERIODIC_NAK != 0, h.srt_version),
        None => (false, 0),
    };

    let congestion = cfg.congestion.unwrap_or(CongestionType::Live);

    // A nonzero peer group ID enables shared sequence space across bonded links.
    let (peer_group_id, group_type, group_weight) = match &peer.group {
        Some(g) => (g.group_id, g.group_type, g.group_weight),
        None => (0, 0, 0),
    };

    ConnConfig {
        socket_id: info.socket_id,
        remote_addr: Some(remote),
        peer_socket_id: peer.srt_socket_id,
        send_isn: Number::new(info.isn),
        recv_isn: Number::new(peer.initial_packet_sequence_number),
        send_buf_size: cfg.send_buf_size.max(0) as usize,
        recv_buf_size: cfg.recv_buf_size.max(0) as usize,
        tsbpd_delay: Microseconds(recv_latency_ms as i64 * Microseconds::MILLISECOND.0),
        peer_nak_report,
        nak_report: cfg.nak_report.unwrap_or(true),
        retransmit_algo: cfg.retransmit_algo(),
        peer_idle_timeout: Microseconds::from_duration(cfg.peer_idle_timeout),
        fc,
        payload_size,
        max_bw: cfg.max_bw,
        congestion,
        message_api: cfg.message_api_enabled(),
        snd_ts_base: 0,
        crypto,
        active_key,
        packet_filter,
        peer_start_time,
        peer_srt_version,
        peer_tsbpd_delay: Microseconds(peer_send_ms as i64 * Microseconds::MILLISECOND.0),
        snd_drop_delay: cfg.snd_drop_delay,
        drift_tracer: cfg.drift_tracer_enabled(),
        passphrase: cfg.passphrase.clone(),
        km_refresh_rate: cfg.km_refresh_rate,
        km_pre_announce: cfg.km_pre_announce,
        loss_max_ttl: cfg.loss_max_ttl,
        max_rexmit_bw: cfg.max_rexmit_bw,
        input_bw: cfg.input_bw,
        min_input_bw: cfg.min_input_bw,
        overhead_bw: cfg.overhead_bw,
        is_server,
        enforced_encryption: cfg.enforced_encryption.unwrap_or(true),
        group_connect: cfg.group_connect,
        group_id: local_group_id,
        peer_group_id,
        group_type,
        group_weight,
        hs_version,
        is_initiator,
        min_version: cfg.min_version,
        linger: cfg.linger,
    }
}

/// Awaits a handshake response of the expected type, retransmitting `resend`
/// every [`RETRY`] until the response arrives or `timeout` elapses. Returns the
/// parsed handshake CIF and the response packet's SRT wire timestamp (the peer's
/// clock epoch, used to seed the TSBPD time base).
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(handshake_type = want.0))
)]
async fn await_handshake(
    recv: &mut mpsc::Receiver<Packet>,
    mux: &Mux,
    resend: &Packet,
    want: HandshakeType,
    timeout: Duration,
) -> Result<(CifHandshake, u32), HandshakeError> {
    let result = tokio::time::timeout(timeout, async {
        let mut retry = tokio::time::interval(RETRY);
        retry.tick().await; // consume the immediate first tick
        loop {
            tokio::select! {
                maybe = recv.recv() => {
                    let Some(pkt) = maybe else {
                        return Err(HandshakeError::Protocol("mux closed during handshake"));
                    };
                    // SHUTDOWN rejects the handshake immediately instead of waiting for timeout.
                    if pkt.header.control().is_some_and(|c| c.control_type == CtrlType::SHUTDOWN) {
                        return Err(HandshakeError::Protocol("peer sent shutdown during handshake"));
                    }
                    if let Some(hs) = parse_handshake(&pkt) {
                        if hs.handshake_type.is_rejection() {
                            ::log::debug!("caller handshake rejected: reason={}", hs.handshake_type.0);
                            return Err(HandshakeError::Rejected(hs.handshake_type.0));
                        }
                        if hs.handshake_type == want {
                            return Ok((hs, pkt.header.timestamp));
                        }
                    }
                }
                _ = retry.tick() => {
                    ::log::trace!("retrying caller handshake: handshake_type={}", want.0);
                    mux.send(resend).await?;
                }
            }
        }
    })
    .await;

    match result {
        Ok(inner) => inner,
        Err(_) => {
            ::log::debug!("caller handshake timed out: handshake_type={}", want.0);
            Err(HandshakeError::Timeout)
        }
    }
}

/// Extracts a handshake CIF from a control packet, if present.
fn parse_handshake(pkt: &Packet) -> Option<CifHandshake> {
    let ctrl = pkt.header.control()?;
    if ctrl.control_type != CtrlType::HANDSHAKE {
        return None;
    }
    pkt.unmarshal_cif::<CifHandshake>().ok()
}
