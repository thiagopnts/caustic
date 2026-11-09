//! The listener side of the SRT handshake (responds to INDUCTION, accepts on
//! CONCLUSION).

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use super::HandshakeError;
use super::conn::Conn;
use super::dialer::{build_conn_config, negotiate_filter, non_empty};
use super::mux::{Mux, PacketTransport};
use crate::config::{Config, CongestionType, MAX_MSS, MIN_MSS, MIN_PAYLOAD};
use crate::conn::Connection;
use crate::crypto::Context;
use crate::errors::{
    REJ_BAD_SECRET, REJ_CONGESTION, REJ_FILTER, REJ_GROUP, REJ_MESSAGE_API, REJ_ROGUE,
    REJ_UNSECURE, REJ_VERSION, RejectReason,
};
use crate::handshake::{
    ConclusionExt, ConnInfo, SynCookie, UDT_V4_MARKER, build_conclusion_response,
    build_conclusion_response_v4, build_induction_response, build_rejection,
    generate_socket_id, negotiate_latency, negotiate_mss,
};
use crate::packet::{
    CifHandshake, CifKeyMaterial, CtrlType, HandshakeType, Packet, PacketEncryption,
    WIRE_HEADER_SIZE, flags,
};
use crate::seq::Number;

/// Minimum SRT version implementing HSv5 (1.3.0).
const SRT_VERSION_FEAT_HSV5: u32 = 0x01_03_00;
/// Wire group type for the unsupported balancing mode.
const GROUP_BALANCING: u8 = 3;
/// Retention period for successful handshake responses used during retransmission.
const CONCLUDED_RETENTION: Duration = Duration::from_secs(10);

/// An incoming connection request, passed to a [`Listener`]'s accept callback
/// during the handshake so it can authorize or route by stream ID.
#[derive(Clone, Debug)]
pub struct ConnRequest {
    /// The stream identifier from the caller's handshake (empty if none).
    pub stream_id: String,
    /// The caller's address.
    pub remote_addr: SocketAddr,
    /// The handshake version (4 or 5).
    pub hs_version: u32,
    /// The caller's group ID, or zero for an unbonded connection.
    pub group_id: u32,
    /// The caller's group type (1 = broadcast, 2 = backup; 0 = none).
    pub group_type: u8,
}

/// The accept callback: `None` accepts the connection, `Some(reason)` rejects it
/// with that code.
type AcceptFn = Box<dyn FnMut(&ConnRequest) -> Option<RejectReason> + Send>;

/// A cached CONCLUSION response, resent verbatim if the caller retransmits its
/// CONCLUSION (its first response may have been lost). Caching the response —
/// rather than re-running the handshake — is what makes lost-first-response
/// recovery idempotent: a retransmit never mints a second connection or re-runs
/// key-material negotiation. Retained for [`CONCLUDED_RETENTION`].
struct ConcludedConn {
    response: Packet,
    created_at: Instant,
}

/// An SRT listener accepting incoming connections over a shared UDP socket.
pub struct Listener {
    mux: Arc<Mux>,
    handshake_rx: mpsc::Receiver<Packet>,
    cookie: SynCookie,
    cfg: Config,
    local_addr: SocketAddr,
    on_accept: Option<AcceptFn>,
    /// Concluded handshakes, keyed on the caller's own socket ID
    /// (`hs.srt_socket_id`), for duplicate-CONCLUSION retransmit recovery.
    concluded: HashMap<u32, ConcludedConn>,
}

impl Listener {
    /// Binds a listener to a tokio UDP `socket` (the default transport) with the
    /// given configuration.
    pub fn bind(socket: UdpSocket, config: Config) -> Result<Listener, HandshakeError> {
        Listener::bind_transport(Arc::new(socket), config)
    }

    /// Creates a listener over a custom [`PacketTransport`]. The transport is
    /// released when the listener and all accepted connections are dropped.
    pub fn listen_packet_conn(
        transport: impl PacketTransport,
        config: Config,
    ) -> Result<Listener, HandshakeError> {
        Listener::bind_transport(Arc::new(transport), config)
    }

    /// Shared constructor over any [`PacketTransport`].
    fn bind_transport(
        socket: Arc<dyn PacketTransport>,
        config: Config,
    ) -> Result<Listener, HandshakeError> {
        let mut cfg = config;
        cfg.validate()?;
        let local_addr = socket.local_addr()?;
        let (mux, handshake_rx) = Mux::with_transport(socket, cfg.mss as usize);
        let cookie = SynCookie::new(local_addr.to_string())?;
        Ok(Listener {
            mux,
            handshake_rx,
            cookie,
            cfg,
            local_addr,
            on_accept: None,
            concluded: HashMap::new(),
        })
    }

    /// The local address the listener is bound to.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Sets a callback invoked during each handshake to authorize the
    /// connection. It receives the caller's [`ConnRequest`] (including the
    /// stream ID) and returns `None` to accept or `Some(reason)` to reject with
    /// that code (e.g. [`REJ_PEER`](crate::errors::REJ_PEER) or an access-control
    /// code). With no callback set, every valid handshake is accepted.
    ///
    /// ```no_run
    /// # use surto::{Listener, default_config};
    /// # use surto::errors::REJ_X_FORBIDDEN;
    /// # async fn f(mut l: Listener) {
    /// l.set_on_accept(|req| {
    ///     if req.stream_id == "live/allowed" { None } else { Some(REJ_X_FORBIDDEN) }
    /// });
    /// # }
    /// ```
    pub fn set_on_accept(
        &mut self,
        f: impl FnMut(&ConnRequest) -> Option<RejectReason> + Send + 'static,
    ) {
        self.on_accept = Some(Box::new(f));
    }

    /// Accepts the next incoming connection, completing its handshake.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(local_addr = %self.local_addr))
    )]
    pub async fn accept(&mut self) -> Result<Conn, HandshakeError> {
        loop {
            let Some(pkt) = self.handshake_rx.recv().await else {
                return Err(HandshakeError::ListenerClosed);
            };
            let Some(hs) = parse_handshake(&pkt) else {
                continue;
            };
            let Some(caller) = pkt.header.addr else {
                continue;
            };
            let now_secs = unix_secs();

            // Sweep cached responses on incoming handshakes; there is no background timer.
            self.sweep_concluded();

            match hs.handshake_type {
                HandshakeType::INDUCTION => {
                    let cookie = self.cookie.generate(&caller.to_string(), now_secs);
                    // Advertise the key length so an unconfigured caller can adopt it.
                    let pbkeylen = if self.cfg.passphrase.is_empty() {
                        0
                    } else {
                        self.cfg.key_length_bytes()
                    };
                    let resp = build_induction_response(
                        &hs,
                        cookie,
                        Some(self.local_addr),
                        Some(caller),
                        pbkeylen,
                    );
                    self.mux.send(&resp).await?;
                }
                HandshakeType::CONCLUSION => {
                    // Every rejection path sends its own response (or, for an
                    // unverified cookie, silently drops) and yields `None`, so the
                    // accept loop keeps serving other callers — one rogue caller
                    // can never tear down `accept()`.
                    match self
                        .handle_conclusion(hs, caller, pkt.header.timestamp, now_secs)
                        .await?
                    {
                        Some(conn) => return Ok(conn),
                        None => continue,
                    }
                }
                _ => {}
            }
        }
    }

    /// Drops cached CONCLUSION responses older than [`CONCLUDED_RETENTION`].
    fn sweep_concluded(&mut self) {
        let now = Instant::now();
        self.concluded
            .retain(|_, c| now.duration_since(c.created_at) <= CONCLUDED_RETENTION);
    }

    /// Validates an HSv5 CONCLUSION and returns a connection on success.
    /// `peer_start_time` seeds TSBPD timing; `now_secs` verifies the SYN cookie.
    /// Rejected requests return `None` so other callers can still connect.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            peer = %caller,
            peer_socket_id = hs.srt_socket_id,
            handshake_version = hs.version
        ))
    )]
    async fn handle_conclusion(
        &mut self,
        hs: CifHandshake,
        caller: SocketAddr,
        peer_start_time: u32,
        now_secs: i64,
    ) -> Result<Option<Conn>, HandshakeError> {
        // An invalid cookie has not proven return-routability. Drop silently to
        // avoid reflecting a rejection packet toward a spoofed source.
        if !self
            .cookie
            .verify(&caller.to_string(), hs.syn_cookie, now_secs)
        {
            ::log::debug!("discarding conclusion with invalid cookie: peer={caller}");
            return Ok(None);
        }

        // HSv4 negotiates its SRT features after the basic UDT handshake.
        if hs.version == 4 {
            return self.handle_conclusion_v4(hs, caller, peer_start_time).await;
        }
        if hs.version != 5 {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_VERSION)
                .await;
        }

        // Gate 3 — an HSv5 CONCLUSION must advertise at least one extension
        // (HSREQ and/or KMREQ). This is the only hard requirement; a present
        // HSREQ is NOT required (a KM-only caller is valid).
        if hs.extension_field == 0 {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_ROGUE).await;
        }

        // Version constraints require an HSREQ extension; KM-only callers omit it.
        if let Some(h) = &hs.hs {
            if h.srt_version < SRT_VERSION_FEAT_HSV5 {
                return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_ROGUE)
                    .await;
            }
            if self.cfg.min_version > 0 && h.srt_version < self.cfg.min_version {
                return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_VERSION)
                    .await;
            }
        }

        // Gate 6 — MSS bounds.
        if hs.max_transmission_unit_size < MIN_MSS as u32
            || hs.max_transmission_unit_size > MAX_MSS as u32
        {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_ROGUE).await;
        }

        // Gate 7 — ISN range + flow-window floor. (Previously a fatal `Err` that
        // propagated out of `accept()` and killed the listener on one rogue ISN;
        // now a clean rejection that lets the accept loop keep serving.)
        if hs.initial_packet_sequence_number > Number::MAX.value()
            || hs.max_flow_window_size < 2
        {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_ROGUE).await;
        }

        // Gate 8 — message-API vs stream-mode must agree (the only flag-based
        // rejection; all other capability flags are negotiated, never rejected).
        // Defaults to message mode when the caller sent no HSREQ.
        let peer_flags = hs.hs.as_ref().map_or(0, |h| h.srt_flags);
        let peer_message_api = peer_flags & flags::STREAM == 0;
        if peer_message_api != self.cfg.message_api_enabled() {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_MESSAGE_API)
                .await;
        }

        // Bonding requires explicit opt-in; balancing is unsupported.
        if let Some(g) = &hs.group
            && (!self.cfg.group_connect || g.group_type == GROUP_BALANCING)
        {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_GROUP).await;
        }

        // Gate 10 — congestion controller must match (defaults to "live").
        let peer_congestion = hs
            .congestion
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or("live");
        if peer_congestion != self.cfg.congestion_string() {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_CONGESTION)
                .await;
        }

        // Gate 11 — duplicate CONCLUSION. A retransmitted CONCLUSION (its first
        // response was lost) resends the cached response WITHOUT minting a second
        // connection, re-running KM/crypto, or re-invoking the accept callback.
        // The cheap stateless gates above still re-run; the per-connection work
        // below does not.
        if let Some(cached) = self.concluded.get(&hs.srt_socket_id) {
            let resp = cached.response.clone();
            self.mux.send(&resp).await?;
            return Ok(None);
        }

        // Gate 13 — accept callback (stream-ID access control). Runs once per
        // fresh CONCLUSION; retransmits are short-circuited by the cache above.
        let req = ConnRequest {
            stream_id: hs.stream_id.clone().unwrap_or_default(),
            remote_addr: caller,
            hs_version: hs.version,
            group_id: hs.group.as_ref().map(|g| g.group_id).unwrap_or(0),
            group_type: hs.group.as_ref().map(|g| g.group_type).unwrap_or(0),
        };
        if let Some(reason) = self.on_accept.as_mut().and_then(|cb| cb(&req)) {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, reason).await;
        }

        // Gate 14 — negotiate TSBPD latency (max of caller request and our config)
        // and MSS (min of the two). The negotiated values are echoed back so both
        // ends agree.
        let (caller_recv, caller_send) = match &hs.hs {
            Some(h) => (h.recv_tsbpd_delay, h.send_tsbpd_delay),
            None => (0, 0),
        };
        let (neg_recv, neg_send) = negotiate_latency(
            caller_recv,
            caller_send,
            self.cfg.recv_latency_ms(),
            self.cfg.peer_latency_ms(),
        );
        let negotiated_mss =
            negotiate_mss(self.cfg.mss as u32, hs.max_transmission_unit_size);

        if (negotiated_mss as i32) - (WIRE_HEADER_SIZE as i32) < MIN_PAYLOAD {
            return send_rejection(&self.mux, caller, hs.srt_socket_id, REJ_ROGUE).await;
        }

        // The listener unwraps the caller's keys, adopts its encryption parameters,
        // and acknowledges them with KMRSP.
        let enforced = self.cfg.enforced_encryption.unwrap_or(true);
        let mut crypto_ctx: Option<Context> = None;
        let mut active_key = PacketEncryption::None;
        let mut km_resp: Option<CifKeyMaterial> = None;
        match (&hs.km, self.cfg.passphrase.is_empty()) {
            // Caller requested encryption and we hold a passphrase: install + echo.
            (Some(km), false) => {
                // A crypto failure discards this request without stopping accept().
                let Ok(mut ctx) = Context::new(self.cfg.key_length_bytes()) else {
                    return Ok(None);
                };
                match ctx.unmarshal_km(km, &self.cfg.passphrase) {
                    Ok(()) => {
                        active_key = km.key_based_encryption;
                        // A data connection needs one active key slot; Both and None cannot encrypt.
                        if !matches!(
                            active_key,
                            PacketEncryption::Even | PacketEncryption::Odd
                        ) {
                            if enforced {
                                return send_rejection(
                                    &self.mux,
                                    caller,
                                    hs.srt_socket_id,
                                    REJ_BAD_SECRET,
                                )
                                .await;
                            }
                            active_key = PacketEncryption::None;
                        } else {
                            let mut resp = CifKeyMaterial::default();
                            // A marshal failure likewise drops only this handshake.
                            if ctx
                                .marshal_km(&mut resp, &self.cfg.passphrase, active_key)
                                .is_err()
                            {
                                return Ok(None);
                            }
                            km_resp = Some(resp);
                            crypto_ctx = Some(ctx);
                        }
                    }
                    Err(_) => {
                        if enforced {
                            return send_rejection(
                                &self.mux,
                                caller,
                                hs.srt_socket_id,
                                REJ_BAD_SECRET,
                            )
                            .await;
                        }
                        // EnforcedEncryption = false: fall back to cleartext.
                    }
                }
            }
            // Caller requested encryption but we have no passphrase.
            (Some(_), true) => {
                if enforced {
                    return send_rejection(
                        &self.mux,
                        caller,
                        hs.srt_socket_id,
                        REJ_UNSECURE,
                    )
                    .await;
                }
            }
            // We require encryption but the caller sent no key material.
            (None, false) => {
                if enforced {
                    return send_rejection(
                        &self.mux,
                        caller,
                        hs.srt_socket_id,
                        REJ_UNSECURE,
                    )
                    .await;
                }
            }
            // Neither side encrypts.
            (None, true) => {}
        }

        // Negotiate before registering with the mux so a rejection cannot leak a
        // connection entry. Echo and install the same filter configuration.
        let negotiated_filter =
            match negotiate_filter(&self.cfg.packet_filter, hs.filter.as_deref()) {
                Ok(f) => f,
                Err(_) => {
                    return send_rejection(
                        &self.mux,
                        caller,
                        hs.srt_socket_id,
                        REJ_FILTER,
                    )
                    .await;
                }
            };

        // Gate 17 — generate our socket ID and register with the mux. The listener
        // ADOPTS the caller's ISN as its own send sequence base and echoes it in
        // the CONCLUSION response. SRT seeds a single sequence space from the
        // caller's ISN; a reference libsrt caller enforces this echo as a security
        // check (core.cpp:4082 / acceptAndRespond core.cpp:6019). Both send_isn and
        // recv_isn derive from this one value (build_conn_config).
        let socket_id = generate_socket_id()?;
        let isn = hs.initial_packet_sequence_number;
        let info = ConnInfo {
            socket_id,
            isn,
            // Advertise the negotiated MSS and local flow window. The connection uses
            // the smaller flow window of the two peers.
            mss: negotiated_mss,
            fc: self.cfg.fc as u32,
        };
        let recv = self.mux.register(socket_id);

        // Honor the peer's REXMIT support. TLPKTDROP is incompatible with NAK
        // reporting on peers older than 1.0.8.
        let mut hsrsp_flags = self.cfg.srt_flags();
        if peer_flags & flags::REXMIT == 0 {
            hsrsp_flags &= !flags::REXMIT;
        }
        if let Some(h) = &hs.hs {
            let nak_enabled = self.cfg.nak_report.unwrap_or(true);
            if nak_enabled && h.srt_version <= 0x01_00_07 {
                hsrsp_flags &= !flags::TLPKTDROP;
            }
        }

        // Respond with our CONCLUSION (echoing the negotiated params + KMRSP).
        let ext = ConclusionExt {
            recv_latency: neg_recv,
            send_latency: neg_send,
            srt_flags: hsrsp_flags,
            stream_id: None,
            congestion: Some(self.cfg.congestion_string().to_string()),
            filter: non_empty(&negotiated_filter),
            // Echoing the caller's group ID supports bonded pairs, but does not
            // implement the separate local/peer IDs needed for libsrt multi-member groups.
            group: hs.group,
            km: km_resp,
        };
        let resp = build_conclusion_response(info, hs.srt_socket_id, &ext, Some(caller));
        if let Err(e) = self.mux.send(&resp).await {
            // `socket_id` was already registered above; a Conn (whose Drop would
            // unregister) is never created on this path, so unregister explicitly
            // to avoid leaking a dead dispatch entry in the mux.
            self.mux.unregister(socket_id);
            return Err(e.into());
        }

        // Cache the success response so a retransmitted CONCLUSION (gate 11) is
        // answered from the cache instead of re-running the whole handshake. Only
        // successes are cached — rejection paths above never reach here.
        self.concluded.insert(
            hs.srt_socket_id,
            ConcludedConn {
                response: resp,
                created_at: Instant::now(),
            },
        );

        let conn_cfg = build_conn_config(
            &self.cfg,
            &info,
            &hs,
            caller,
            peer_start_time,
            neg_recv,
            neg_send,
            crypto_ctx,
            active_key,
            negotiated_filter,
            true, // accepted (listener) side: the server
            // Interim: our group id == the echoed caller group id (see above).
            hs.group.as_ref().map(|g| g.group_id).unwrap_or(0),
            0,     // HSv5 conclusion: hs_version default (0 ⇒ treated as HSv5)
            false, // HSv5: no post-handshake initiator role
        );
        let connection = Connection::new(conn_cfg);
        let stream_id = hs.stream_id.clone().unwrap_or_default();
        Ok(Some(Conn::start(
            connection,
            self.mux.clone(),
            recv,
            socket_id,
            stream_id,
            Some(caller),
        )))
    }

    /// Completes a legacy HSv4 handshake without SRT extensions. SRT features can
    /// be negotiated later through HSREQ/HSRSP. The cookie is already verified.
    /// Rejections use SHUTDOWN because HSv4 does not interpret error handshakes.
    async fn handle_conclusion_v4(
        &mut self,
        hs: CifHandshake,
        caller: SocketAddr,
        peer_start_time: u32,
    ) -> Result<Option<Conn>, HandshakeError> {
        // UDT_DGRAM uses EncryptionField = 0 and ExtensionField = 2.
        if hs.encryption_field != 0 || hs.extension_field != UDT_V4_MARKER {
            return send_shutdown_rejection(&self.mux, caller, hs.srt_socket_id).await;
        }

        if self.cfg.min_version >= SRT_VERSION_FEAT_HSV5 {
            return send_shutdown_rejection(&self.mux, caller, hs.srt_socket_id).await;
        }

        if hs.max_transmission_unit_size < MIN_MSS as u32
            || hs.max_transmission_unit_size > MAX_MSS as u32
            || hs.initial_packet_sequence_number > Number::MAX.value()
            || hs.max_flow_window_size < 2
        {
            return send_shutdown_rejection(&self.mux, caller, hs.srt_socket_id).await;
        }

        if let Some(cached) = self.concluded.get(&hs.srt_socket_id) {
            let resp = cached.response.clone();
            self.mux.send(&resp).await?;
            return Ok(None);
        }

        // HSv4 does not carry a stream ID.
        let req = ConnRequest {
            stream_id: String::new(),
            remote_addr: caller,
            hs_version: hs.version,
            group_id: 0,
            group_type: 0,
        };
        if let Some(_reason) = self.on_accept.as_mut().and_then(|cb| cb(&req)) {
            return send_shutdown_rejection(&self.mux, caller, hs.srt_socket_id).await;
        }

        // Echo the caller's ISN for libsrt's validation; both send and receive
        // sequence spaces start from it.
        let negotiated_mss =
            negotiate_mss(self.cfg.mss as u32, hs.max_transmission_unit_size);
        if (negotiated_mss as i32) - (WIRE_HEADER_SIZE as i32) < MIN_PAYLOAD {
            return send_shutdown_rejection(&self.mux, caller, hs.srt_socket_id).await;
        }
        let socket_id = generate_socket_id()?;
        let info = ConnInfo {
            socket_id,
            isn: hs.initial_packet_sequence_number,
            mss: negotiated_mss,
            fc: self.cfg.fc as u32,
        };
        let recv = self.mux.register(socket_id);

        // Build + send the v4 conclusion response (no extensions; echoes caller
        // ISN). The cif marshal forces ExtensionField = 2 (UDT_DGRAM) for v4.
        let resp = build_conclusion_response_v4(info, hs.srt_socket_id, Some(caller));
        if let Err(e) = self.mux.send(&resp).await {
            self.mux.unregister(socket_id);
            return Err(e.into());
        }
        self.concluded.insert(
            hs.srt_socket_id,
            ConcludedConn {
                response: resp,
                created_at: Instant::now(),
            },
        );

        // HSv4 starts in live message mode without encryption. Later HSREQ
        // extensions may adjust TSBPD timing.
        let mut v4cfg = self.cfg.clone();
        v4cfg.congestion = Some(CongestionType::Live);
        v4cfg.message_api = Some(true);
        let conn_cfg = build_conn_config(
            &v4cfg,
            &info,
            &hs,
            caller,
            peer_start_time,
            0,    // recv latency 0 → Connection::new applies the 120 ms live default
            0,    // peer send delay unknown until an HSRSP
            None, // no crypto on the HSv4 listener
            PacketEncryption::None,
            String::new(), // no FEC filter
            true,          // accepted (listener) side: the server
            0,             // HSv4 has no group extension
            4,             // hs_version = HSv4
            false,         // the listener is always the responder
        );
        let connection = Connection::new(conn_cfg);
        Ok(Some(Conn::start(
            connection,
            self.mux.clone(),
            recv,
            socket_id,
            String::new(),
            Some(caller),
        )))
    }
}

/// Sends an HSv5 rejection handshake to `caller` and yields `Ok(None)` so the
/// accept loop continues serving other callers. Borrows only the [`Mux`] (not the
/// whole `Listener`) so the `accept` future stays `Send` across the `await` — the
/// accept callback (`dyn FnMut + Send`) is not `Sync`, which a shared `&Listener`
/// held across an await would require. The SYN cookie has already proven the
/// source address by the time any rejection is sent, so a reply is not a
/// reflection risk (unlike the unverified-cookie case, which is dropped silently).
async fn send_rejection(
    mux: &Mux,
    caller: SocketAddr,
    caller_socket_id: u32,
    reason: RejectReason,
) -> Result<Option<Conn>, HandshakeError> {
    ::log::debug!(
        "rejecting caller handshake: peer={caller} peer_socket_id={caller_socket_id} reason={}",
        reason.0
    );
    let rej = build_rejection(reason, caller_socket_id, Some(caller));
    mux.send(&rej).await?;
    Ok(None)
}

/// Rejects a legacy HSv4 caller with SHUTDOWN, addressed to its socket ID.
/// HSv4 cannot interpret error handshakes (libsrt `core.cpp:11888`).
async fn send_shutdown_rejection(
    mux: &Mux,
    caller: SocketAddr,
    caller_socket_id: u32,
) -> Result<Option<Conn>, HandshakeError> {
    ::log::debug!(
        "rejecting legacy caller handshake: peer={caller} peer_socket_id={caller_socket_id}"
    );
    let pkt = Packet::new_control(Some(caller), CtrlType::SHUTDOWN, caller_socket_id, 0);
    mux.send(&pkt).await?;
    Ok(None)
}

/// Current Unix time in seconds.
fn unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Extracts a handshake CIF from a control packet, if present.
fn parse_handshake(pkt: &Packet) -> Option<CifHandshake> {
    let ctrl = pkt.header.control()?;
    if ctrl.control_type != CtrlType::HANDSHAKE {
        return None;
    }
    pkt.unmarshal_cif::<CifHandshake>().ok()
}
