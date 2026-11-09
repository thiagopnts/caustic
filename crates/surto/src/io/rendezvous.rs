//! Rendezvous-mode dialing: peers connect simultaneously without a listener.
//! A cookie contest chooses their roles before the async driver advances the
//! [rendezvous state machine](crate::handshake::rdv_switch_state).

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use tokio::net::UdpSocket;

use super::HandshakeError;
use super::conn::Conn;
use super::dialer::{build_conn_config, non_empty};
use super::mux::{Mux, PacketTransport};
use crate::config::Config;
use crate::conn::Connection;
use crate::crypto::Context;
use crate::errors::{REJ_BAD_SECRET, REJ_FILTER, REJ_RDV_COOKIE};
use crate::handshake::{
    ConclusionExt, ConnInfo, RdvSide, RdvState, build_agreement,
    build_rendezvous_conclusion, build_wavehand, generate_isn, generate_random_cookie,
    generate_socket_id, negotiate_latency, rdv_cookie_contest, rdv_switch_state,
};
use crate::packet::{
    CifHandshake, CifHandshakeExtension, CifKeyMaterial, CtrlType, HandshakeType, Packet,
    PacketEncryption, flags,
};

/// Handshake retransmission interval (the UDP datagram may be lost).
const RETRY: Duration = Duration::from_millis(250);

/// Minimum SRT version implementing HSv5 (1.3.0).
const SRT_VERSION_FEAT_HSV5: u32 = 0x01_03_00;

/// Connects to a rendezvous peer at `remote` over the pre-bound `socket`,
/// performing the rendezvous handshake and returning a connected [`Conn`].
///
/// Both peers call this with the other's address; `socket` must be bound to the
/// local address the peer dials (use [`bind_udp`](super::bind_udp)). The role
/// (who sends HSREQ first) is decided by the cookie contest, so the call is
/// symmetric.
pub async fn dial_rendezvous(
    socket: UdpSocket,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    dial_rendezvous_inner(Arc::new(socket), remote, config).await
}

/// Connects to a rendezvous peer over a custom [`PacketTransport`].
/// Dropping the returned [`Conn`] releases its transport.
pub async fn dial_rendezvous_packet_conn(
    transport: impl PacketTransport,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    dial_rendezvous_inner(Arc::new(transport), remote, config).await
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(peer = %remote))
)]
async fn dial_rendezvous_inner(
    socket: Arc<dyn PacketTransport>,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    let mut cfg = config.clone();
    cfg.validate()?;

    let socket_id = generate_socket_id()?;
    ::log::debug!("starting rendezvous handshake: socket_id={socket_id} peer={remote}");
    let isn = generate_isn()?;
    let cookie = generate_random_cookie()?;
    let info = ConnInfo {
        socket_id,
        isn,
        mss: cfg.mss as u32,
        fc: cfg.fc as u32,
    };

    // Advertise a key length only when encryption is enabled.
    let key_length = if cfg.passphrase.is_empty() {
        0
    } else {
        cfg.key_length_bytes()
    };

    let (mux, mut handshake_rx) = Mux::with_transport(socket, cfg.mss as usize);
    // Register before sending so an immediate peer CONCLUSION can be received.
    let mut recv = mux.register(socket_id);

    // Send the initial WAVEHAND (destination socket id 0).
    let wavehand = build_wavehand(info, cookie, key_length, Some(remote));
    mux.send(&wavehand).await?;

    let conn_timeout = cfg.conn_timeout;
    let mut rdv = Rendezvous {
        cfg,
        info,
        cookie,
        remote,
        key_length,
        state: RdvState::Waving,
        side: RdvSide::Draw,
        crypto_ctx: None,
        km: None,
        // The initiator uses Even; the responder adopts the slot from peer key material.
        active_key: PacketEncryption::Even,
        negotiated: false,
        neg_recv: 0,
        neg_send: 0,
        peer_socket_id: 0,
        peer_isn: 0,
        peer_mss: 0,
        peer_fc: 0,
        peer_srt_version: 0,
        peer_nak_report: false,
        peer_start_time: 0,
        peer_filter: None,
        last_resp: Some(wavehand),
    };

    let result = tokio::time::timeout(conn_timeout, async {
        // One continuous ticker, created once and never reset across states.
        let mut retry = tokio::time::interval(RETRY);
        retry.tick().await; // consume the immediate first tick

        loop {
            let connected = tokio::select! {
                maybe = handshake_rx.recv() => {
                    let Some(pkt) = maybe else {
                        return Err(HandshakeError::Protocol("mux closed during handshake"));
                    };
                    rdv.process(&mux, pkt).await?
                }
                maybe = recv.recv() => {
                    let Some(pkt) = maybe else {
                        return Err(HandshakeError::Protocol("mux closed during handshake"));
                    };
                    rdv.process(&mux, pkt).await?
                }
                _ = retry.tick() => {
                    rdv.resend(&mux).await?;
                    None
                }
            };

            if let Some(connection) = connected {
                let stream_id = rdv.cfg.stream_id.clone();
                return Ok(Conn::start(
                    connection,
                    mux,
                    recv,
                    info.socket_id,
                    stream_id,
                    Some(remote),
                ));
            }
        }
    })
    .await;

    match result {
        Ok(inner) => inner,
        Err(_) => {
            ::log::debug!(
                "rendezvous handshake timed out: socket_id={socket_id} peer={remote}"
            );
            Err(HandshakeError::Timeout)
        }
    }
}

/// Shared state for inbound packets and retry ticks during a rendezvous handshake.
struct Rendezvous {
    cfg: Config,
    info: ConnInfo,
    cookie: u32,
    remote: SocketAddr,
    key_length: usize,

    state: RdvState,
    side: RdvSide,

    crypto_ctx: Option<Context>,
    km: Option<CifKeyMaterial>,
    active_key: PacketEncryption,

    negotiated: bool,
    neg_recv: u16,
    neg_send: u16,

    peer_socket_id: u32,
    peer_isn: u32,
    peer_mss: u32,
    peer_fc: u32,
    peer_srt_version: u32,
    peer_nak_report: bool,
    peer_start_time: u32,
    peer_filter: Option<String>,

    last_resp: Option<Packet>,
}

impl Rendezvous {
    /// Retransmits the most recently sent response (the retry tick).
    async fn resend(&self, mux: &Mux) -> Result<(), HandshakeError> {
        if let Some(pkt) = &self.last_resp {
            ::log::trace!(
                "retrying rendezvous handshake: socket_id={} state={:?}",
                self.info.socket_id,
                self.state
            );
            mux.send(pkt).await?;
        }
        Ok(())
    }

    /// Processes a packet and sends any response. Returns a connection on success,
    /// `None` while negotiating, or an error to abort the handshake.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            socket_id = self.info.socket_id,
            state = ?self.state
        ))
    )]
    async fn process(
        &mut self,
        mux: &Mux,
        pkt: Packet,
    ) -> Result<Option<Connection>, HandshakeError> {
        // (1) Non-handshake packet: SHUTDOWN rejects, everything else is ignored.
        let Some(ctrl) = pkt.header.control() else {
            return Ok(None); // a data packet during the handshake — ignore
        };
        if ctrl.control_type != CtrlType::HANDSHAKE {
            if ctrl.control_type == CtrlType::SHUTDOWN {
                return Err(HandshakeError::Protocol(
                    "peer sent shutdown during handshake",
                ));
            }
            return Ok(None);
        }

        // (2) Parse the handshake CIF; ignore malformed packets.
        let Ok(hs) = pkt.unmarshal_cif::<CifHandshake>() else {
            return Ok(None);
        };

        // (3) An explicit rejection from the peer.
        if hs.handshake_type.is_rejection() {
            ::log::debug!(
                "rendezvous handshake rejected: socket_id={} reason={}",
                self.info.socket_id,
                hs.handshake_type.0
            );
            return Err(HandshakeError::Rejected(hs.handshake_type.0));
        }

        // (4) Capture the peer's connection parameters from the first valid HS.
        if self.peer_socket_id == 0 && hs.srt_socket_id != 0 {
            self.peer_socket_id = hs.srt_socket_id;
            self.peer_isn = hs.initial_packet_sequence_number;
            self.peer_mss = hs.max_transmission_unit_size;
            self.peer_fc = hs.max_flow_window_size;
        }

        // Resolve roles before advancing the state machine. Zero or colliding
        // cookies leave the role undecided and must be rejected, as required by
        // libsrt's `processRendezvous` (`core.cpp:4301-4425`).
        if self.side == RdvSide::Draw {
            self.side = if self.cookie == 0 || hs.syn_cookie == 0 {
                RdvSide::Draw
            } else {
                rdv_cookie_contest(self.cookie, hs.syn_cookie)
            };
            if self.side == RdvSide::Draw {
                return Err(HandshakeError::Rejected(REJ_RDV_COOKIE.0));
            }
        }

        // (7) Did the received CONCLUSION carry extension flags?
        let has_ext_flags =
            hs.handshake_type == HandshakeType::CONCLUSION && hs.extension_field != 0;

        // (8) Process the peer's CONCLUSION extensions.
        if hs.handshake_type == HandshakeType::CONCLUSION && has_ext_flags {
            // 8a — HSREQ/HSRSP: version checks + one-shot latency negotiation.
            if let Some(h) = &hs.hs {
                self.peer_srt_version = h.srt_version;
                self.peer_nak_report = h.srt_flags & flags::PERIODIC_NAK != 0;

                if self.cfg.min_version > 0 && h.srt_version < self.cfg.min_version {
                    return Err(HandshakeError::Protocol(
                        "peer SRT version below MinVersion",
                    ));
                }
                if h.srt_version < SRT_VERSION_FEAT_HSV5 {
                    return Err(HandshakeError::Protocol(
                        "HSv5 peer reported SRT version < 1.3.0 (rogue)",
                    ));
                }
                if !self.negotiated {
                    let (r, s) = negotiate_latency(
                        self.cfg.recv_latency_ms(),
                        self.cfg.peer_latency_ms(),
                        h.recv_tsbpd_delay,
                        h.send_tsbpd_delay,
                    );
                    self.neg_recv = r;
                    self.neg_send = s;
                    self.negotiated = true;
                }
            }

            if self.peer_filter.is_none() {
                self.peer_filter = hs.filter.clone();
            }

            // 8b — RESPONDER unwraps the peer's KMREQ and prepares a KMRSP. (8c,
            // the INITIATOR receiving the peer's KMRSP, needs nothing extracted —
            // it falls through this block, since `hs.is_request` is false then.)
            if let Some(peer_km) = &hs.km
                && hs.is_request
                && self.crypto_ctx.is_none()
                && !self.cfg.passphrase.is_empty()
            {
                let mut ctx = Context::new(self.cfg.key_length_bytes())?;
                ctx.unmarshal_km(peer_km, &self.cfg.passphrase)?;
                let enforced = self.cfg.enforced_encryption.unwrap_or(true);
                if let Some(slot) =
                    responder_active_key(peer_km.key_based_encryption, enforced)?
                {
                    let mut km_resp = CifKeyMaterial::default();
                    ctx.marshal_km(&mut km_resp, &self.cfg.passphrase, slot)?;
                    self.active_key = slot;
                    self.km = Some(km_resp);
                    self.crypto_ctx = Some(ctx);
                }
                // else: a non-Even/Odd slot with encryption not enforced — fall
                // back to cleartext, leaving crypto uninstalled (see D3 below).
            }
        }

        // (9) Capture the peer's clock epoch for the TSBPD time base.
        self.peer_start_time = pkt.header.timestamp;

        // (10) Drive the state machine.
        let trans =
            rdv_switch_state(self.state, hs.handshake_type, self.side, has_ext_flags);
        if trans.rsp_type.is_rejection() {
            return Err(HandshakeError::Rejected(trans.rsp_type.0));
        }
        self.state = trans.new_state;

        // (11) Build and send the response.
        if trans.rsp_type == HandshakeType::CONCLUSION {
            // INITIATOR: generate our KMREQ on the first extension-bearing CONCLUSION.
            if trans.needs_ext
                && !trans.needs_hsrsp
                && self.crypto_ctx.is_none()
                && !self.cfg.passphrase.is_empty()
            {
                let ctx = Context::new_with_mode(
                    self.cfg.key_length_bytes(),
                    self.cfg.cipher_mode(),
                )?;
                let mut km = CifKeyMaterial::default();
                ctx.marshal_km(&mut km, &self.cfg.passphrase, self.active_key)?;
                self.crypto_ctx = Some(ctx);
                self.km = Some(km);
            }

            let conclusion_km = if trans.needs_ext {
                self.km.clone()
            } else {
                None
            };
            // The RESPONDER (sending HSRSP) echoes the negotiated latencies once
            // negotiated; otherwise each side advertises its own config.
            let (recv_latency, send_latency) = if trans.needs_hsrsp && self.negotiated {
                (self.neg_recv, self.neg_send)
            } else {
                (self.cfg.recv_latency_ms(), self.cfg.peer_latency_ms())
            };

            let ext = ConclusionExt {
                recv_latency,
                send_latency,
                srt_flags: self.cfg.srt_flags(),
                stream_id: non_empty(&self.cfg.stream_id),
                congestion: Some(self.cfg.congestion_string().to_string()),
                filter: non_empty(&self.cfg.packet_filter),
                group: None,
                km: conclusion_km,
            };
            let resp = build_rendezvous_conclusion(
                self.info,
                self.peer_socket_id,
                self.cookie,
                !trans.needs_hsrsp, // is_request=true ⇒ HSREQ/KMREQ (INITIATOR)
                &ext,
                trans.needs_ext,
                self.key_length,
                Some(self.remote),
            );
            mux.send(&resp).await?;
            self.last_resp = Some(resp);
        } else if trans.rsp_type == HandshakeType::AGREEMENT {
            let resp = build_agreement(self.info, self.peer_socket_id, Some(self.remote));
            mux.send(&resp).await?;
            self.last_resp = Some(resp);
        }
        // DONE: no response is sent, and `last_resp` is left unchanged (the loop
        // returns a Conn immediately afterwards, so the ticker never fires again).

        // (12) Connected?
        if self.state == RdvState::Connected {
            return Ok(Some(self.build_connection()?));
        }
        Ok(None)
    }

    /// Builds the connection once the handshake reaches CONNECTED. Reuses the
    /// shared [`build_conn_config`] by synthesizing a `CifHandshake` from the
    /// peer fields accumulated during the handshake (it reads only MSS/FC/socket
    /// id/ISN and `hs.{srt_flags & PERIODIC_NAK, srt_version}`).
    fn build_connection(&mut self) -> Result<Connection, HandshakeError> {
        let (recv_latency, peer_send) = if self.negotiated {
            (self.neg_recv, self.neg_send)
        } else {
            // Without peer HS extensions, retain the configured latency.
            (self.cfg.latency_ms(), self.cfg.latency_ms())
        };

        let effective_filter =
            rendezvous_filter(&self.cfg.packet_filter, self.peer_filter.as_deref())?;

        let peer_hs = CifHandshake {
            srt_socket_id: self.peer_socket_id,
            initial_packet_sequence_number: self.peer_isn,
            max_transmission_unit_size: self.peer_mss,
            max_flow_window_size: self.peer_fc,
            hs: Some(CifHandshakeExtension {
                srt_version: self.peer_srt_version,
                srt_flags: if self.peer_nak_report {
                    flags::PERIODIC_NAK
                } else {
                    0
                },
                recv_tsbpd_delay: 0, // never read by build_conn_config (latencies are params)
                send_tsbpd_delay: 0,
            }),
            ..Default::default()
        };

        let conn_cfg = build_conn_config(
            &self.cfg,
            &self.info,
            &peer_hs,
            self.remote,
            self.peer_start_time,
            recv_latency,
            peer_send,
            self.crypto_ctx.take(),
            self.active_key,
            effective_filter,
            false, // rendezvous is symmetric — not the server
            0,     // rendezvous does not participate in group bonding
            0,     // rendezvous is HSv5-only: hs_version default
            false, // HSv5: no post-handshake initiator role
        );
        Ok(Connection::new(conn_cfg))
    }
}

/// Validates a data connection's encryption slot. Only Even and Odd can encrypt
/// payloads; reject other slots when encryption is enforced, otherwise use
/// cleartext.
fn responder_active_key(
    ak: PacketEncryption,
    enforced: bool,
) -> Result<Option<PacketEncryption>, HandshakeError> {
    if matches!(ak, PacketEncryption::Even | PacketEncryption::Odd) {
        Ok(Some(ak))
    } else if enforced {
        Err(HandshakeError::Rejected(REJ_BAD_SECRET.0))
    } else {
        Ok(None)
    }
}

/// Validates the peer filter before adoption. If both peers configure a filter,
/// require an exact match (libsrt `checkApplyFilterConfig`, `core.cpp:3225`).
fn rendezvous_filter(local: &str, peer: Option<&str>) -> Result<String, HandshakeError> {
    match peer {
        Some(pf) if !pf.is_empty() => {
            crate::filter::Config::parse(pf)
                .map_err(|_| HandshakeError::Rejected(REJ_FILTER.0))?;
            if local.is_empty() {
                Ok(pf.to_string()) // adopt the now-validated peer (libsrt core.cpp:3270)
            } else if local == pf {
                Ok(local.to_string()) // exact match required (libsrt core.cpp:3225)
            } else {
                Err(HandshakeError::Rejected(REJ_FILTER.0))
            }
        }
        _ => Ok(local.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handshake::build_wavehand;

    /// A minimal `Rendezvous` for driving `process()` in isolation.
    fn test_rdv(cookie: u32) -> Rendezvous {
        Rendezvous {
            cfg: Config::default(),
            info: ConnInfo {
                socket_id: 1,
                isn: 1,
                mss: 1316,
                fc: 8192,
            },
            cookie,
            remote: "127.0.0.1:1".parse().unwrap(),
            key_length: 0,
            state: RdvState::Waving,
            side: RdvSide::Draw,
            crypto_ctx: None,
            km: None,
            active_key: PacketEncryption::Even,
            negotiated: false,
            neg_recv: 0,
            neg_send: 0,
            peer_socket_id: 0,
            peer_isn: 0,
            peer_mss: 0,
            peer_fc: 0,
            peer_srt_version: 0,
            peer_nak_report: false,
            peer_start_time: 0,
            peer_filter: None,
            last_resp: None,
        }
    }

    #[tokio::test]
    async fn process_rejects_zero_and_colliding_cookie() {
        let sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (mux, _hs) = Mux::new(sock, 1500);
        let peer = "127.0.0.1:2".parse().unwrap();
        let peer_info = ConnInfo {
            socket_id: 99,
            isn: 5,
            mss: 1316,
            fc: 8192,
        };

        // A zero peer cookie can never resolve a role → REJ_RDV_COOKIE, before
        // the FSM is driven (guards the WAVING→FINE→AGREEMENT fail-open).
        // (`process` returns `Option<Connection>`, which is not `Debug`, so match
        // with `matches!` rather than `unwrap_err`.)
        let mut rdv = test_rdv(0x1234_5678);
        let zero = build_wavehand(peer_info, 0, 0, Some(peer));
        let res = rdv.process(&mux, zero).await;
        assert!(
            matches!(res, Err(HandshakeError::Rejected(c)) if c == REJ_RDV_COOKIE.0),
            "zero cookie must be rejected with REJ_RDV_COOKIE"
        );
        assert_eq!(rdv.side, RdvSide::Draw, "side stays unresolved");

        // An equal (colliding) cookie is also a draw → REJ_RDV_COOKIE.
        let mut rdv = test_rdv(0x1234_5678);
        let collide = build_wavehand(peer_info, 0x1234_5678, 0, Some(peer));
        let res = rdv.process(&mux, collide).await;
        assert!(
            matches!(res, Err(HandshakeError::Rejected(c)) if c == REJ_RDV_COOKIE.0),
            "colliding cookie must be rejected with REJ_RDV_COOKIE"
        );
    }

    #[test]
    fn filter_both_empty_is_empty() {
        assert_eq!(rendezvous_filter("", None).unwrap(), "");
        assert_eq!(rendezvous_filter("", Some("")).unwrap(), "");
    }

    #[test]
    fn filter_adopts_peer_when_local_empty() {
        assert_eq!(
            rendezvous_filter("", Some("fec,cols:10")).unwrap(),
            "fec,cols:10"
        );
    }

    #[test]
    fn filter_keeps_local_when_peer_empty() {
        assert_eq!(
            rendezvous_filter("fec,cols:10", None).unwrap(),
            "fec,cols:10"
        );
        assert_eq!(
            rendezvous_filter("fec,cols:10", Some("")).unwrap(),
            "fec,cols:10"
        );
    }

    #[test]
    fn filter_exact_match_is_kept() {
        assert_eq!(
            rendezvous_filter("fec,cols:10", Some("fec,cols:10")).unwrap(),
            "fec,cols:10"
        );
    }

    #[test]
    fn filter_mismatch_rejects() {
        let err = rendezvous_filter("fec,cols:10", Some("fec,cols:8")).unwrap_err();
        assert!(matches!(err, HandshakeError::Rejected(code) if code == REJ_FILTER.0));
    }

    #[test]
    fn filter_malformed_peer_rejected_before_adopt() {
        // A hostile/malformed peer filter is parsed (and bounded) at the gate
        // rather than adopted as a raw string — closes the unbounded-FEC DoS.
        let err = rendezvous_filter("", Some("not-a-filter")).unwrap_err();
        assert!(matches!(err, HandshakeError::Rejected(code) if code == REJ_FILTER.0));
        // An out-of-bounds cols value (Config::parse caps it) is likewise rejected.
        let err = rendezvous_filter("", Some("fec,cols:100000")).unwrap_err();
        assert!(matches!(err, HandshakeError::Rejected(code) if code == REJ_FILTER.0));
    }

    #[test]
    fn responder_active_key_hardening() {
        use PacketEncryption::*;
        // Even/Odd pass through (the only slots a real peer emits).
        assert_eq!(responder_active_key(Even, true).unwrap(), Some(Even));
        assert_eq!(responder_active_key(Odd, true).unwrap(), Some(Odd));
        assert_eq!(responder_active_key(Even, false).unwrap(), Some(Even));
        // Both/None under enforced encryption → REJ_BAD_SECRET (D3 hardening).
        for ak in [Both, None] {
            let err = responder_active_key(ak, true).unwrap_err();
            assert!(
                matches!(err, HandshakeError::Rejected(code) if code == REJ_BAD_SECRET.0)
            );
        }
        // Both/None with encryption not enforced → cleartext fallback.
        assert_eq!(responder_active_key(Both, false).unwrap(), Option::None);
        assert_eq!(responder_active_key(None, false).unwrap(), Option::None);
    }
}
