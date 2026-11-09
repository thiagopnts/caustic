//! Socket options, connection state, and readiness for the sans-I/O core.
//!
//! The async `crate::io::Conn` forwards these operations to its driver task.
//! Options tied to socket identity, such as `StreamID`, are handled there.
//! Blocking flags and I/O timeout values are stored but have no protocol effect.

use std::time::Duration;

use super::{Connection, Error, KmState};
use crate::clock::Microseconds;
use crate::config::{CongestionType, DEFAULT_MAX_BW};

/// Poll event flag: data is available to read (`SRT_EPOLL_IN`).
pub const EVENT_IN: u32 = 0x1;
/// Poll event flag: the send buffer has space (`SRT_EPOLL_OUT`).
pub const EVENT_OUT: u32 = 0x4;
/// Poll event flag: the connection is broken/closed (`SRT_EPOLL_ERR`).
pub const EVENT_ERR: u32 = 0x8;

/// A runtime socket option. Most are read-only; the writable subset is listed
/// in [`SockOpt::is_readonly`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum SockOpt {
    /// Maximum sending bandwidth, bytes/sec (`SRTO_MAXBW`). Get/set.
    MaxBw,
    /// Negotiated maximum payload per packet (`SRTO_PAYLOADSIZE`). Get only.
    PayloadSize,
    /// Negotiated receive TSBPD latency (`SRTO_RCVLATENCY`). Get only.
    RcvLatency,
    /// Peer's TSBPD latency, drives sender-side drop (`SRTO_PEERLATENCY`). Get only.
    SndLatency,
    /// Connection state (`SRTO_STATE`). Get only; returns [`ConnState`].
    State,
    /// Peer's SRT version from the handshake (`SRTO_PEERVERSION`). Get only.
    PeerVersion,
    /// Negotiated stream id (`SRTO_STREAMID`). Get only; answered at the io edge.
    StreamId,
    /// Negotiated Maximum Segment Size (`SRTO_MSS`). Get only.
    Mss,
    /// Negotiated flow-control window, packets (`SRTO_FC`). Get only.
    Fc,
    /// Estimated input bandwidth, bytes/sec (`SRTO_INPUTBW`). Get/set.
    InputBw,
    /// Local initial sequence number (`SRTO_ISN`). Get only.
    Isn,
    /// Peer's initial sequence number (`SRTO_PEERISN`). Get only.
    PeerIsn,
    /// Send-side key-material state. Get only; returns [`KmState`].
    SndKmState,
    /// Receive-side key-material state. Get only; returns [`KmState`].
    RcvKmState,
    /// Combined key-material state (server→recv, else send). Get only.
    KmState,
    /// Unacknowledged packets in the send buffer (`SRTO_SNDDATA`). Get only.
    SndData,
    /// Available packets in the receive buffer (`SRTO_RCVDATA`). Get only.
    RcvData,
    /// Send buffer capacity, packets (`SRTO_SNDBUF`). Get only.
    SndBuf,
    /// Receive buffer capacity, packets (`SRTO_RCVBUF`). Get only.
    RcvBuf,
    /// In-flight (unacknowledged) packets (`SRTO_FLIGHTSIZE`). Get only.
    FlightSize,
    /// Smoothed round-trip time, microseconds (`SRTO_RTT`). Get only.
    Rtt,
    /// RTT variance, microseconds (`SRTO_RTTVAR`). Get only.
    RttVar,
    /// Local SRT version (`SRTO_VERSION`). Get only.
    Version,
    /// Congestion-control type, "live"/"file" (`SRTO_CONGESTION`). Get only.
    Congestion,
    /// Transfer type (`SRTO_TRANSTYPE`). Get only; returns [`CongestionType`].
    TransType,
    /// Whether the message API is enabled (`SRTO_MESSAGEAPI`). Get only.
    MessageApi,
    /// Whether TSBPD is enabled (`SRTO_TSBPDMODE`). Get only.
    TsbpdMode,
    /// Whether too-late packet drop is enabled (`SRTO_TLPKTDROP`). Get only.
    TlPktDrop,
    /// Whether periodic NAK reports are enabled (`SRTO_NAKREPORT`). Get only.
    NakReport,
    /// Retransmission algorithm: 0 immediate, 1 timing gate (`SRTO_RETRANSMITALGO`).
    RetransmitAlgo,
    /// Encryption key length in bytes (`SRTO_PBKEYLEN`). Get only.
    PbKeyLen,
    /// Cipher mode: 0 none/auto, 1 CTR, 2 GCM (`SRTO_CRYPTOMODE`). Get only.
    CryptoMode,
    /// Peer inactivity timeout (`SRTO_PEERIDLETIMEO`). Get only.
    PeerIdleTimeout,
    /// Max time `close` waits for the send buffer to drain (`SRTO_LINGER`). Get/set.
    Linger,
    /// Poll-like event flags (`SRTO_EVENT`). Get only.
    Event,
    /// Whether TSBPD drift correction is enabled (`SRTO_DRIFTTRACER`). Get only.
    DriftTracer,
    /// Negotiated FEC filter configuration string (`SRTO_PACKETFILTER`). Get only.
    PacketFilter,
    /// Minimum SRT version required of the peer (`SRTO_MINVERSION`). Get only.
    MinVersion,
    /// Whether encryption is enforced (`SRTO_ENFORCEDENCRYPTION`). Get only.
    EnforcedEncryption,
    /// Whether grouped connections are accepted (`SRTO_GROUPCONNECT`). Get only.
    GroupConnect,
    /// Maximum retransmission bandwidth, bytes/sec (`SRTO_MAXREXMITBW`). Get only.
    MaxRexmitBw,
    /// Bandwidth overhead percentage (`SRTO_OHEADBW`). Get/set (5..=100).
    OverheadBw,
    /// Minimum input-bandwidth floor, bytes/sec (`SRTO_MININPUTBW`). Get/set.
    MinInputBw,
    /// Extra sender drop delay, ms; -1 disables (`SRTO_SNDDROPDELAY`). Get/set.
    SndDropDelay,
    /// Maximum reorder tolerance, packets (`SRTO_LOSSMAXTTL`). Get/set.
    LossMaxTtl,
    /// Blocking mode for sends (`SRTO_SNDSYN`). Stored value; no protocol effect.
    SndSyn,
    /// Blocking mode for reads (`SRTO_RCVSYN`). Stored value; no protocol effect.
    RcvSyn,
    /// Send timeout (`SRTO_SNDTIMEO`). Stored value; no protocol effect.
    SndTimeo,
    /// Receive timeout (`SRTO_RCVTIMEO`). Stored value; no protocol effect.
    RcvTimeo,
}

impl SockOpt {
    /// Whether this option is read-only (cannot be passed to
    /// [`set_option`](Connection::set_option)).
    pub fn is_readonly(self) -> bool {
        !matches!(
            self,
            SockOpt::MaxBw
                | SockOpt::InputBw
                | SockOpt::OverheadBw
                | SockOpt::MinInputBw
                | SockOpt::SndDropDelay
                | SockOpt::LossMaxTtl
                | SockOpt::SndSyn
                | SockOpt::RcvSyn
                | SockOpt::Linger
                | SockOpt::SndTimeo
                | SockOpt::RcvTimeo
        )
    }
}

/// A typed socket-option value (the union of every [`SockOpt`]'s value type).
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum SockOptValue {
    /// A signed 64-bit value (bandwidths, RTT).
    I64(i64),
    /// A signed 32-bit size, count, delay, or flag value.
    I32(i32),
    /// An unsigned 32-bit value (versions, sequence numbers).
    U32(u32),
    /// A boolean flag.
    Bool(bool),
    /// A duration (latencies, timeouts, linger).
    Duration(Duration),
    /// A string (stream id, congestion name, packet filter).
    Str(String),
    /// A connection state.
    State(ConnState),
    /// A key-material state.
    KmState(KmState),
    /// A congestion-control / transfer type.
    Congestion(CongestionType),
}

/// The state of an SRT connection. The core is created after the handshake,
/// so `Connecting` is reserved for the I/O layer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ConnState {
    /// Connection in progress (handshake not yet complete).
    Connecting,
    /// Established and live.
    Connected,
    /// Broken by timeout or a protocol violation.
    Broken,
    /// Graceful close in progress (draining).
    Closing,
    /// Cleanly closed (peer SHUTDOWN or local close).
    Closed,
}

impl std::fmt::Display for ConnState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let s = match self {
            ConnState::Connecting => "connecting",
            ConnState::Connected => "connected",
            ConnState::Broken => "broken",
            ConnState::Closing => "closing",
            ConnState::Closed => "closed",
        };
        f.write_str(s)
    }
}

fn dur(m: Microseconds) -> Duration {
    Duration::from_micros(m.0.max(0) as u64)
}

impl Connection {
    /// Returns the connection state: timeout or protocol failure is `Broken`,
    /// local or peer shutdown is `Closed`, and an active connection is `Connected`.
    pub fn conn_state(&self) -> ConnState {
        match &self.error {
            Some(Error::Timeout) | Some(Error::ConnectionBroken(_)) => ConnState::Broken,
            Some(Error::PeerShutdown) => ConnState::Closed,
            Some(_) => ConnState::Closed,
            None if self.shutdown_sent => ConnState::Closed,
            None => ConnState::Connected,
        }
    }

    /// Computes readiness flags ([`EVENT_IN`]/[`EVENT_OUT`]/[`EVENT_ERR`]).
    /// Broken connections report only [`EVENT_ERR`]; otherwise readable messages
    /// set [`EVENT_IN`] and available send capacity sets [`EVENT_OUT`].
    pub fn poll_events(&self) -> u32 {
        if self.error.is_some() {
            return EVENT_ERR;
        }
        let mut flags = 0;
        if self.recv_buf.size() > 0 {
            flags |= EVENT_IN;
        }
        if self.send_buf.available() > 0 {
            flags |= EVENT_OUT;
        }
        flags
    }

    /// Reads a runtime socket option. `StreamId` is an io-edge concern and is
    /// rejected here with [`Error::InvalidOption`].
    pub fn get_option(&self, opt: SockOpt) -> Result<SockOptValue, Error> {
        use SockOptValue as V;
        let v = match opt {
            SockOpt::MaxBw => V::I64(self.send_cc.max_bandwidth()),
            SockOpt::PayloadSize => V::I32(self.payload_size as i32),
            SockOpt::RcvLatency => V::Duration(dur(self.tsbpd_delay)),
            SockOpt::SndLatency => V::Duration(dur(self.peer_tsbpd_delay)),
            SockOpt::State => V::State(self.conn_state()),
            SockOpt::PeerVersion => V::U32(self.peer_srt_version),
            SockOpt::StreamId => return Err(Error::InvalidOption),
            SockOpt::Mss => {
                V::I32((self.payload_size + crate::packet::WIRE_HEADER_SIZE) as i32)
            }
            SockOpt::Fc => V::I32(self.max_flight() as i32),
            SockOpt::InputBw => V::I64(self.input_rate_bps),
            SockOpt::Isn => V::U32(self.send_buf.start_seq().value()),
            SockOpt::PeerIsn => V::U32(self.recv_buf.start_seq().value()),
            SockOpt::SndKmState => V::KmState(self.snd_km_state),
            SockOpt::RcvKmState => V::KmState(self.rcv_km_state),
            SockOpt::KmState => V::KmState(if self.is_server {
                self.rcv_km_state
            } else {
                self.snd_km_state
            }),
            SockOpt::SndData | SockOpt::FlightSize => V::I32(self.send_buf.size() as i32),
            SockOpt::RcvData => V::I32(self.recv_buf.size() as i32),
            SockOpt::SndBuf => V::I32(self.send_buf.capacity() as i32),
            SockOpt::RcvBuf => V::I32(self.recv_buf.capacity() as i32),
            SockOpt::Rtt => V::I64(self.rtt),
            SockOpt::RttVar => V::I64(self.rtt_var),
            SockOpt::Version => V::U32(crate::handshake::SRT_VERSION),
            SockOpt::Congestion => {
                V::Str(congestion_name(self.congestion_type).to_string())
            }
            SockOpt::TransType => V::Congestion(self.congestion_type),
            SockOpt::MessageApi => V::Bool(self.message_api),
            SockOpt::TsbpdMode => V::Bool(self.tsbpd_enabled),
            // No separate TLPKTDROP flag is threaded into the core; in live mode
            // it is enabled with TSBPD (surto never negotiates it off).
            SockOpt::TlPktDrop => V::Bool(self.tsbpd_enabled),
            SockOpt::NakReport => V::Bool(self.periodic_nak),
            SockOpt::RetransmitAlgo => V::I32(self.retransmit_algo),
            SockOpt::PbKeyLen => V::I32(
                self.crypto_ctx
                    .as_ref()
                    .map_or(0, |c| c.key_length() as i32),
            ),
            // Cipher mode values: 0 = automatic/none, 1 = CTR, 2 = GCM.
            SockOpt::CryptoMode => {
                V::I32(self.crypto_ctx.as_ref().map_or(0, |c| match c.mode() {
                    crate::crypto::CipherMode::Ctr => 1,
                    crate::crypto::CipherMode::Gcm => 2,
                }))
            }
            SockOpt::PeerIdleTimeout => V::Duration(dur(self.peer_idle_timeout)),
            SockOpt::Linger => V::Duration(self.linger),
            SockOpt::Event => V::I32(self.poll_events() as i32),
            SockOpt::DriftTracer => V::Bool(self.drift_tracer),
            SockOpt::PacketFilter => V::Str(self.packet_filter.clone()),
            SockOpt::MinVersion => V::U32(self.min_version),
            SockOpt::EnforcedEncryption => V::Bool(self.enforced_encryption),
            SockOpt::GroupConnect => V::Bool(self.group_connect),
            SockOpt::MaxRexmitBw => V::I64(
                self.rexmit_shaper
                    .as_ref()
                    .map_or(0, |s| s.max_bytes_per_sec),
            ),
            SockOpt::OverheadBw => V::I32(self.input_rate_overhead),
            SockOpt::MinInputBw => V::I64(self.input_rate_min_bw),
            SockOpt::SndDropDelay => V::I32(self.snd_drop_delay),
            SockOpt::LossMaxTtl => V::I32(self.max_reorder_tolerance),
            SockOpt::SndSyn => V::Bool(self.snd_syn),
            SockOpt::RcvSyn => V::Bool(self.rcv_syn),
            SockOpt::SndTimeo => V::Duration(self.snd_timeout),
            SockOpt::RcvTimeo => V::Duration(self.rcv_timeout),
        };
        Ok(v)
    }

    /// Changes a runtime socket option. Returns [`Error::ReadOnlyOption`] for a
    /// read-only option and [`Error::InvalidOptionValue`] for a wrong-typed or
    /// out-of-range value.
    pub fn set_option(&mut self, opt: SockOpt, val: SockOptValue) -> Result<(), Error> {
        if opt.is_readonly() {
            return Err(Error::ReadOnlyOption);
        }
        match opt {
            SockOpt::MaxBw => {
                let bw = as_i64(&val)?;
                if bw < 0 {
                    return Err(Error::InvalidOptionValue);
                }
                let bw = if bw == 0 { DEFAULT_MAX_BW } else { bw };
                self.send_cc.set_max_bandwidth(bw);
                // An explicit bandwidth limit permanently disables auto pacing so later
                // ACKs and timer ticks cannot overwrite it.
                self.input_rate_enabled = false;
                self.input_rate_auto_capable = false;
            }
            SockOpt::InputBw => {
                let bw = as_i64(&val)?;
                if bw < 0 {
                    return Err(Error::InvalidOptionValue);
                }
                self.input_rate_bps = bw;
                if bw > 0 {
                    // Stop the sampler so the manual rate sticks, and push it to
                    // the CC immediately (with the min-BW floor and overhead).
                    self.input_rate_enabled = false;
                    let mut eff = bw;
                    if self.input_rate_min_bw > 0 && eff < self.input_rate_min_bw {
                        eff = self.input_rate_min_bw;
                    }
                    eff = eff * (100 + self.input_rate_overhead as i64) / 100;
                    self.send_cc.update_bandwidth(0, eff);
                } else {
                    // Back to auto, if this connection can sample at all.
                    self.input_rate_enabled = self.input_rate_auto_capable;
                }
            }
            SockOpt::OverheadBw => {
                let pct = as_i32(&val)?;
                if !(5..=100).contains(&pct) {
                    return Err(Error::InvalidOptionValue);
                }
                self.input_rate_overhead = pct;
                self.send_cc.set_overhead(pct);
            }
            SockOpt::MinInputBw => {
                let bw = as_i64(&val)?;
                if bw < 0 {
                    return Err(Error::InvalidOptionValue);
                }
                self.input_rate_min_bw = bw;
            }
            SockOpt::SndDropDelay => {
                let mut d = as_i32(&val)?;
                if d < -1 {
                    d = -1;
                }
                self.snd_drop_delay = d;
                self.recompute_send_drop_thresh();
            }
            SockOpt::LossMaxTtl => {
                let ttl = as_i32(&val)?.max(0);
                // Reset both the reorder ceiling and current tolerance. Subsequent packet
                // arrivals adapt the tolerance within this ceiling.
                self.max_reorder_tolerance = ttl;
                self.reorder_tolerance = ttl;
            }
            SockOpt::SndSyn => self.snd_syn = as_bool(&val)?,
            SockOpt::RcvSyn => self.rcv_syn = as_bool(&val)?,
            SockOpt::Linger => {
                let mut d = as_duration(&val)?;
                if d > crate::config::MAX_LINGER {
                    d = crate::config::MAX_LINGER;
                }
                self.linger = d;
            }
            SockOpt::SndTimeo => self.snd_timeout = as_duration(&val)?,
            SockOpt::RcvTimeo => self.rcv_timeout = as_duration(&val)?,
            _ => return Err(Error::InvalidOption),
        }
        Ok(())
    }
}

fn congestion_name(c: CongestionType) -> &'static str {
    match c {
        CongestionType::Live => "live",
        CongestionType::File => "file",
    }
}

fn as_i64(v: &SockOptValue) -> Result<i64, Error> {
    match v {
        SockOptValue::I64(x) => Ok(*x),
        _ => Err(Error::InvalidOptionValue),
    }
}

fn as_i32(v: &SockOptValue) -> Result<i32, Error> {
    match v {
        SockOptValue::I32(x) => Ok(*x),
        _ => Err(Error::InvalidOptionValue),
    }
}

fn as_bool(v: &SockOptValue) -> Result<bool, Error> {
    match v {
        SockOptValue::Bool(x) => Ok(*x),
        _ => Err(Error::InvalidOptionValue),
    }
}

fn as_duration(v: &SockOptValue) -> Result<Duration, Error> {
    match v {
        SockOptValue::Duration(x) => Ok(*x),
        _ => Err(Error::InvalidOptionValue),
    }
}
