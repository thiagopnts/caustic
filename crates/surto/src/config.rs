//! SRT connection configuration, validation, and handshake-derived helpers.

use crate::packet::{WIRE_HEADER_SIZE, flags};
use std::time::Duration;

/// Minimum TSBPD delay.
pub const DEFAULT_LATENCY: Duration = Duration::from_millis(120);
/// Default maximum segment size.
pub const DEFAULT_MSS: i32 = 1500;
/// Default flow-control window (packets).
pub const DEFAULT_FC: i32 = 25600;
/// Default send buffer size (packets).
pub const DEFAULT_SEND_BUF_SIZE: i32 = 8192;
/// Default receive buffer size (packets).
pub const DEFAULT_RECV_BUF_SIZE: i32 = 8192;
/// Default maximum bandwidth (1 Gbps = 125 MB/s), bytes/sec.
pub const DEFAULT_MAX_BW: i64 = 1_000_000_000 / 8;
/// Default bandwidth overhead percentage for retransmissions.
pub const DEFAULT_OVERHEAD_BW: i32 = 25;
/// Default handshake timeout.
pub const DEFAULT_CONN_TIMEOUT: Duration = Duration::from_secs(3);
/// Default peer-inactivity timeout.
pub const DEFAULT_PEER_IDLE_TIMEOUT: Duration = Duration::from_secs(5);
/// Minimum backup-mode link stability timeout. User-supplied values are clamped
/// to this floor before computing the failover threshold.
pub const MIN_GROUP_STAB_TIMEOUT: Duration = Duration::from_millis(60);
/// Maximum linger duration (3 minutes).
pub const MAX_LINGER: Duration = Duration::from_secs(180);
/// Default packets before a key switch (~16.7M).
pub const DEFAULT_KM_REFRESH_RATE: u64 = 1 << 24;
/// Default packets before the refresh point to announce the new key (64K).
pub const DEFAULT_KM_PRE_ANNOUNCE: u64 = 1 << 16;
/// Minimum MSS (IP + UDP + SRT headers).
pub const MIN_MSS: i32 = 76;
/// Maximum MSS.
pub const MAX_MSS: i32 = 1500;
/// Minimum payload size after header overhead.
pub const MIN_PAYLOAD: i32 = 32;
/// Minimum TSBPD latency.
pub const MIN_LATENCY: Duration = Duration::from_millis(20);
/// Minimum send/recv buffer size (packets).
pub const MIN_BUF_SIZE: i32 = 32;
/// Minimum flow-control window (packets).
pub const MIN_FC: i32 = 32;

/// Responder adopts the initiator's cipher mode.
pub const CRYPTO_MODE_AUTO: i32 = 0;
/// AES-CTR (default for initiators).
pub const CRYPTO_MODE_CTR: i32 = 1;
/// AES-GCM (authenticated encryption).
pub const CRYPTO_MODE_GCM: i32 = 2;

/// A bundle of settings optimized for a transfer pattern.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum TransType {
    /// TSBPD + TLPKTDROP on, LiveCC, message API (the default).
    #[default]
    Live,
    /// TSBPD + TLPKTDROP off, FileCC, byte-stream API.
    File,
}

impl TransType {
    /// The human-readable name (`"live"` or `"file"`).
    pub fn as_str(self) -> &'static str {
        match self {
            TransType::Live => "live",
            TransType::File => "file",
        }
    }
}

impl core::fmt::Display for TransType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The congestion-control algorithm.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum CongestionType {
    /// Fixed-rate pacing.
    Live,
    /// CUBIC-like adaptive control.
    File,
}

impl CongestionType {
    /// The handshake congestion string (`"live"` / `"file"`).
    pub fn as_str(self) -> &'static str {
        match self {
            CongestionType::Live => "live",
            CongestionType::File => "file",
        }
    }
}

/// An error from [`Config::validate`].
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ConfigError {
    /// MSS outside `[76, 1500]`.
    #[error("srt: MSS must be between 76 and 1500")]
    InvalidMss,
    /// Latency below the 20 ms minimum.
    #[error("srt: latency must be at least 20ms")]
    LatencyTooSmall,
    /// Receive latency below the 20 ms minimum.
    #[error("srt: RecvLatency must be at least 20ms")]
    RecvLatencyTooSmall,
    /// Peer latency below the 20 ms minimum.
    #[error("srt: PeerLatency must be at least 20ms")]
    PeerLatencyTooSmall,
    /// Flow-control window below 32.
    #[error("srt: FC must be at least 32")]
    FcTooSmall,
    /// Overhead bandwidth outside `[5, 100]` percent.
    #[error("srt: overhead bandwidth must be between 5 and 100 percent")]
    InvalidOverhead,
    /// Send buffer below 32.
    #[error("srt: SendBufSize must be at least 32")]
    SendBufTooSmall,
    /// Receive buffer below 32.
    #[error("srt: RecvBufSize must be at least 32")]
    RecvBufTooSmall,
    /// Payload size below 32.
    #[error("srt: PayloadSize must be at least 32")]
    PayloadTooSmall,
    /// Payload size above `MSS - 44`.
    #[error("srt: PayloadSize must be at most MSS - 44")]
    PayloadTooLarge,
    /// Stream ID longer than 512 bytes.
    #[error("srt: stream ID must be at most 512 bytes")]
    StreamIdTooLong,
    /// Passphrase length outside `[10, 80]` bytes.
    #[error("srt: passphrase must be 10-80 bytes")]
    InvalidPassphrase,
    /// Key length not 16, 24, or 32.
    #[error("srt: key length must be 16, 24, or 32")]
    InvalidKeyLength,
    /// `KMPreAnnounce >= KMRefreshRate / 2`.
    #[error("srt: KMPreAnnounce must be less than KMRefreshRate/2")]
    InvalidKmPreAnnounce,
    /// Peer-idle timeout below 1 s.
    #[error("srt: PeerIdleTimeout must be at least 1s")]
    PeerIdleTooSmall,
    /// IP TTL outside `-1` or `[1, 255]`.
    #[error("srt: IPTTL must be -1 (default) or 1-255")]
    InvalidIpTtl,
    /// IP TOS outside `-1` or `[0, 255]`.
    #[error("srt: IPTOS must be -1 (default) or 0-255")]
    InvalidIpTos,
    /// The packet-filter configuration string is invalid.
    #[error(transparent)]
    Filter(#[from] crate::filter::Error),
}

/// SRT connection configuration.
///
/// Optional settings use [`Option`] to distinguish an explicit value from the
/// protocol default.
#[derive(Clone, Default)]
pub struct Config {
    /// TSBPD latency (receive delay). Actual = max(local, remote).
    pub latency: Duration,
    /// Receive-direction TSBPD latency (`SRTO_RCVLATENCY`); defaults to `latency`.
    pub recv_latency: Duration,
    /// Minimum TSBPD latency requested of the peer (`SRTO_PEERLATENCY`).
    pub peer_latency: Duration,
    /// Maximum Segment Size (negotiated to the smaller side).
    pub mss: i32,
    /// Flow-control window, packets.
    pub fc: i32,
    /// Maximum sending bandwidth, bytes/sec (0 = auto).
    pub max_bw: i64,
    /// Bandwidth overhead percentage for retransmissions `[5, 100]`.
    pub overhead_bw: i32,
    /// Send buffer size, packets.
    pub send_buf_size: i32,
    /// Receive buffer size, packets.
    pub recv_buf_size: i32,
    /// Maximum payload per packet (`SRTO_PAYLOADSIZE`); 0 derives from MSS.
    pub payload_size: i32,
    /// Stream identifier sent during the handshake (≤ 512 bytes).
    pub stream_id: String,
    /// Encryption passphrase (10–80 bytes when set).
    pub passphrase: String,
    /// AES key size in bytes: 16, 24, or 32.
    pub key_length: i32,
    /// Cipher mode: 0 auto, 1 CTR, 2 GCM.
    pub crypto_mode: i32,
    /// Handshake timeout.
    pub conn_timeout: Duration,
    /// Maximum time `close` waits for the send buffer to drain (≤ 3 min).
    pub linger: Duration,
    /// Peer-inactivity timeout before the connection is considered dead.
    pub peer_idle_timeout: Duration,
    /// Packets sent before switching encryption keys (0 disables rotation).
    pub km_refresh_rate: u64,
    /// Packets before the refresh point at which the new key is announced.
    pub km_pre_announce: u64,
    /// Message-oriented delivery (`None` ⇒ true for live, false for file).
    pub message_api: Option<bool>,
    /// Transfer-type bundle.
    pub trans_type: TransType,
    /// Congestion-control algorithm (`None` ⇒ resolved to `Live`).
    pub congestion: Option<CongestionType>,
    /// Minimum SRT version required of the peer.
    pub min_version: u32,
    /// Maximum reorder tolerance in packets (`SRTO_LOSSMAXTTL`).
    pub loss_max_ttl: i32,
    /// Extra sender drop delay, ms (`-1` disables sender-side too-late drop).
    pub snd_drop_delay: i32,
    /// Require matching encryption on both sides (`None` ⇒ true).
    pub enforced_encryption: Option<bool>,
    /// Enable periodic NAK reports (`None` ⇒ true; always false for file mode).
    pub nak_report: Option<bool>,
    /// Retransmission algorithm (`None` ⇒ 1 for live, 0 for file).
    pub retransmit_algo: Option<i32>,
    /// Enable TSBPD drift correction (`None` ⇒ true).
    pub drift_tracer: Option<bool>,
    /// IP Time-To-Live (`-1` = OS default, else `[1, 255]`).
    pub ip_ttl: i32,
    /// IP Type-Of-Service / DiffServ (`-1` = OS default, else `[0, 255]`).
    pub ip_tos: i32,
    /// Estimated input bandwidth, bytes/sec (`SRTO_INPUTBW`).
    pub input_bw: i64,
    /// Minimum input-bandwidth floor, bytes/sec (`SRTO_MININPUTBW`).
    pub min_input_bw: i64,
    /// Maximum retransmission bandwidth, bytes/sec (0 = unlimited).
    pub max_rexmit_bw: i64,
    /// Blocking `write` mode (`None` ⇒ true).
    pub snd_syn: Option<bool>,
    /// Blocking `read` mode (`None` ⇒ true).
    pub rcv_syn: Option<bool>,
    /// FEC filter configuration string (empty disables FEC).
    pub packet_filter: String,
    /// Accept grouped connections on a listener.
    pub group_connect: bool,
    /// Minimum link stability timeout for backup mode (the floor under the
    /// dynamic `2·SRTT + 4·RTTVar` threshold). Defaults to and is clamped up to
    /// [`MIN_GROUP_STAB_TIMEOUT`] (60 ms, libsrt's default).
    pub group_stab_timeout: Duration,
    /// UDP socket send buffer size, bytes (0 = OS default).
    pub udp_send_buf_size: i32,
    /// UDP socket receive buffer size, bytes (0 = OS default).
    pub udp_recv_buf_size: i32,
    /// IPv6-only (disable dual-stack); `None` ⇒ OS default.
    pub ipv6_only: Option<bool>,
    /// Bind the socket to a network interface (Linux only; empty disables).
    pub bind_to_device: String,
    /// Data-direction role for HSv4 (`Some(true)` ⇒ sends HSREQ first).
    pub sender: Option<bool>,
}

/// Returns a [`Config`] populated with default values (the `DefaultConfig`
/// constructor; distinct from the zero-valued [`Default`] impl).
pub fn default_config() -> Config {
    Config {
        latency: DEFAULT_LATENCY,
        mss: DEFAULT_MSS,
        fc: DEFAULT_FC,
        max_bw: DEFAULT_MAX_BW,
        overhead_bw: DEFAULT_OVERHEAD_BW,
        send_buf_size: DEFAULT_SEND_BUF_SIZE,
        recv_buf_size: DEFAULT_RECV_BUF_SIZE,
        conn_timeout: DEFAULT_CONN_TIMEOUT,
        ip_ttl: -1,
        ip_tos: -1,
        group_stab_timeout: MIN_GROUP_STAB_TIMEOUT,
        ..Config::default()
    }
}

impl Config {
    /// Applies defaults and validates constraints, mutating in place.
    pub fn validate(&mut self) -> Result<(), ConfigError> {
        // TransType overrides Congestion.
        if self.trans_type == TransType::File {
            self.congestion = Some(CongestionType::File);
        }
        if self.congestion.is_none() {
            self.congestion = Some(CongestionType::Live);
        }
        // (An invalid congestion value is unrepresentable with the typed enum.)

        if self.mss == 0 {
            self.mss = DEFAULT_MSS;
        }
        if self.mss < MIN_MSS || self.mss > MAX_MSS {
            return Err(ConfigError::InvalidMss);
        }

        if self.latency.is_zero() {
            self.latency = DEFAULT_LATENCY;
        }
        if self.latency < MIN_LATENCY {
            return Err(ConfigError::LatencyTooSmall);
        }

        if self.recv_latency.is_zero() {
            self.recv_latency = self.latency;
        }
        if self.recv_latency < MIN_LATENCY {
            return Err(ConfigError::RecvLatencyTooSmall);
        }

        if self.peer_latency.is_zero() {
            self.peer_latency = self.latency;
        }
        if self.peer_latency < MIN_LATENCY {
            return Err(ConfigError::PeerLatencyTooSmall);
        }

        if self.fc == 0 {
            self.fc = DEFAULT_FC;
        }
        if self.fc < MIN_FC {
            return Err(ConfigError::FcTooSmall);
        }

        // Clamp the backup-mode stability timeout up to libsrt's 60 ms floor
        // (a smaller value, including the zero-valued default, makes failover
        // detection unreliable).
        if self.group_stab_timeout < MIN_GROUP_STAB_TIMEOUT {
            self.group_stab_timeout = MIN_GROUP_STAB_TIMEOUT;
        }

        // max_bw == 0 is valid ("auto"); resolved when the connection is built.

        if self.overhead_bw == 0 {
            self.overhead_bw = DEFAULT_OVERHEAD_BW;
        }
        if self.overhead_bw < 5 || self.overhead_bw > 100 {
            return Err(ConfigError::InvalidOverhead);
        }

        if self.send_buf_size == 0 {
            self.send_buf_size = DEFAULT_SEND_BUF_SIZE;
        }
        if self.send_buf_size < MIN_BUF_SIZE {
            return Err(ConfigError::SendBufTooSmall);
        }
        if self.recv_buf_size == 0 {
            self.recv_buf_size = DEFAULT_RECV_BUF_SIZE;
        }
        if self.recv_buf_size < MIN_BUF_SIZE {
            return Err(ConfigError::RecvBufTooSmall);
        }
        if self.recv_buf_size > self.fc {
            self.recv_buf_size = self.fc; // clamp to FC (matches C++)
        }

        // PayloadSize: if set, must be in [MinPayload, MSS - 44].
        let max_payload = self.mss - WIRE_HEADER_SIZE as i32;
        if self.payload_size > 0 {
            if self.payload_size < MIN_PAYLOAD {
                return Err(ConfigError::PayloadTooSmall);
            }
            if self.payload_size > max_payload {
                return Err(ConfigError::PayloadTooLarge);
            }
        }

        if self.stream_id.len() > 512 {
            return Err(ConfigError::StreamIdTooLong);
        }

        if !self.passphrase.is_empty() {
            if self.passphrase.len() < 10 || self.passphrase.len() > 80 {
                return Err(ConfigError::InvalidPassphrase);
            }
            if self.key_length == 0 {
                self.key_length = 16; // AES-128 default
            }
            if !matches!(self.key_length, 16 | 24 | 32) {
                return Err(ConfigError::InvalidKeyLength);
            }
        }

        if self.conn_timeout.is_zero() {
            self.conn_timeout = DEFAULT_CONN_TIMEOUT;
        }

        // File mode allows buffered packets up to 180s to drain on close.
        if self.linger.is_zero() && self.congestion == Some(CongestionType::File) {
            self.linger = MAX_LINGER;
        }
        if self.linger > MAX_LINGER {
            self.linger = MAX_LINGER;
        }

        if self.peer_idle_timeout.is_zero() {
            self.peer_idle_timeout = DEFAULT_PEER_IDLE_TIMEOUT;
        }
        if self.peer_idle_timeout < Duration::from_secs(1) {
            return Err(ConfigError::PeerIdleTooSmall);
        }

        // MessageAPI defaults to true for live, false for file.
        if self.message_api.is_none() {
            self.message_api = Some(self.congestion != Some(CongestionType::File));
        }

        // Key rotation defaults (only relevant with encryption).
        if self.km_refresh_rate == 0 && !self.passphrase.is_empty() {
            self.km_refresh_rate = DEFAULT_KM_REFRESH_RATE;
        }
        if self.km_pre_announce == 0 && self.km_refresh_rate > 0 {
            self.km_pre_announce = DEFAULT_KM_PRE_ANNOUNCE;
        }
        if self.km_refresh_rate > 0 && self.km_pre_announce >= self.km_refresh_rate / 2 {
            return Err(ConfigError::InvalidKmPreAnnounce);
        }

        if self.min_version == 0 {
            self.min_version = 0x01_0000; // 1.0.0
        }

        if self.loss_max_ttl < 0 {
            self.loss_max_ttl = 0;
        }

        if self.snd_drop_delay < -1 {
            self.snd_drop_delay = -1;
        }

        if self.enforced_encryption.is_none() {
            self.enforced_encryption = Some(true);
        }
        if self.nak_report.is_none() {
            self.nak_report = Some(true);
        }

        // IPTTL: -1 = OS default, 0 treated as unset, otherwise [1, 255].
        if self.ip_ttl != -1 && (self.ip_ttl < 1 || self.ip_ttl > 255) {
            if self.ip_ttl == 0 {
                self.ip_ttl = -1;
            } else {
                return Err(ConfigError::InvalidIpTtl);
            }
        }

        // IPTOS: -1 = OS default, otherwise [0, 255].
        if self.ip_tos < -1 || self.ip_tos > 255 {
            return Err(ConfigError::InvalidIpTos);
        }

        if self.udp_send_buf_size < 0 {
            self.udp_send_buf_size = 0;
        }
        if self.udp_send_buf_size > 0 && self.udp_send_buf_size < self.mss {
            self.udp_send_buf_size = self.mss;
        }
        if self.udp_recv_buf_size < 0 {
            self.udp_recv_buf_size = 0;
        }
        if self.udp_recv_buf_size > 0 && self.udp_recv_buf_size < self.mss {
            self.udp_recv_buf_size = self.mss;
        }

        if self.input_bw < 0 {
            self.input_bw = 0;
        }

        if !self.packet_filter.is_empty() {
            crate::filter::Config::parse(&self.packet_filter)?;
        }

        Ok(())
    }

    /// Latency in milliseconds for the handshake.
    pub fn latency_ms(&self) -> u16 {
        self.latency.as_millis() as u16
    }

    /// Receive latency in milliseconds for the handshake.
    pub fn recv_latency_ms(&self) -> u16 {
        self.recv_latency.as_millis() as u16
    }

    /// Peer latency in milliseconds for the handshake.
    pub fn peer_latency_ms(&self) -> u16 {
        self.peer_latency.as_millis() as u16
    }

    /// Whether the message API is enabled (default true).
    pub fn message_api_enabled(&self) -> bool {
        self.message_api.unwrap_or(true)
    }

    /// The cipher mode an *initiator* uses, derived from `crypto_mode`
    /// ([`CRYPTO_MODE_AUTO`]/[`CRYPTO_MODE_CTR`] ⇒ CTR, [`CRYPTO_MODE_GCM`] ⇒
    /// GCM). A *responder* instead adopts the initiator's mode from its key
    /// material (`unmarshal_km`), so this is only consulted on the caller side.
    pub fn cipher_mode(&self) -> crate::crypto::CipherMode {
        if self.crypto_mode == CRYPTO_MODE_GCM {
            crate::crypto::CipherMode::Gcm
        } else {
            crate::crypto::CipherMode::Ctr
        }
    }

    /// The configured PBKEYLEN in bytes, defaulting to 16 (AES-128) when unset.
    pub fn key_length_bytes(&self) -> usize {
        if self.key_length > 0 {
            self.key_length as usize
        } else {
            16
        }
    }

    /// Whether the congestion mode is file transfer.
    fn is_file_mode(&self) -> bool {
        self.congestion == Some(CongestionType::File)
    }

    /// SRT feature flags for the handshake. File mode omits TSBPD/TLPKTDROP;
    /// `message_api == false` sets the stream bit; `nak_report == false` clears
    /// the periodic-NAK bit. The filter-capability bit is always advertised.
    pub fn srt_flags(&self) -> u32 {
        let mut f = if self.is_file_mode() {
            flags::CRYPT | flags::PERIODIC_NAK | flags::REXMIT
        } else {
            flags::TSBPD_SEND
                | flags::TSBPD_RECV
                | flags::CRYPT
                | flags::TLPKTDROP
                | flags::PERIODIC_NAK
                | flags::REXMIT
        };
        if self.nak_report == Some(false) {
            f &= !flags::PERIODIC_NAK;
        }
        if !self.message_api_enabled() {
            f |= flags::STREAM;
        }
        f |= flags::PACKET_FILTER;
        f
    }

    /// The congestion type string for the handshake (`"live"` / `"file"`).
    pub fn congestion_string(&self) -> &'static str {
        if self.is_file_mode() { "file" } else { "live" }
    }

    /// Whether TSBPD is enabled (disabled in file mode).
    pub fn tsbpd_enabled(&self) -> bool {
        !self.is_file_mode()
    }

    /// Whether too-late packet drop is enabled (disabled in file mode).
    pub fn tlpktdrop_enabled(&self) -> bool {
        !self.is_file_mode()
    }

    /// The retransmission algorithm (default 1 for live, 0 for file).
    pub fn retransmit_algo(&self) -> i32 {
        if let Some(v) = self.retransmit_algo {
            v
        } else if self.is_file_mode() {
            0
        } else {
            1
        }
    }

    /// Whether TSBPD drift correction is enabled (default true).
    pub fn drift_tracer_enabled(&self) -> bool {
        self.drift_tracer.unwrap_or(true)
    }

    /// Whether blocking `write` mode is enabled (default true).
    pub fn snd_syn_enabled(&self) -> bool {
        self.snd_syn.unwrap_or(true)
    }

    /// Whether blocking `read` mode is enabled (default true).
    pub fn rcv_syn_enabled(&self) -> bool {
        self.rcv_syn.unwrap_or(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_values() {
        let cfg = default_config();
        assert_eq!(cfg.latency, DEFAULT_LATENCY);
        assert_eq!(cfg.mss, DEFAULT_MSS);
        assert_eq!(cfg.fc, DEFAULT_FC);
        assert_eq!(cfg.max_bw, DEFAULT_MAX_BW);
        assert_eq!(cfg.overhead_bw, DEFAULT_OVERHEAD_BW);
        assert_eq!(cfg.conn_timeout, DEFAULT_CONN_TIMEOUT);
    }

    #[test]
    fn validate_fills_defaults() {
        let mut cfg = Config::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.mss, DEFAULT_MSS);
        assert_eq!(cfg.latency, DEFAULT_LATENCY);
        assert_eq!(cfg.fc, DEFAULT_FC);
    }

    #[test]
    fn validate_mss() {
        let cases = [
            (1500, true),
            (76, true),
            (1000, true),
            (50, false),
            (9000, false),
            (0, true),
        ];
        for (mss, ok) in cases {
            let mut cfg = Config {
                mss,
                ..Config::default()
            };
            assert_eq!(cfg.validate().is_ok(), ok, "mss={mss}");
        }
    }

    #[test]
    fn validate_latency() {
        let cases = [
            (Duration::from_millis(120), true),
            (Duration::from_millis(20), true),
            (Duration::from_secs(1), true),
            (Duration::from_millis(10), false),
            (Duration::from_millis(1), false),
            (Duration::ZERO, true),
        ];
        for (latency, ok) in cases {
            let mut cfg = Config {
                latency,
                ..Config::default()
            };
            assert_eq!(cfg.validate().is_ok(), ok, "latency={latency:?}");
        }
    }

    #[test]
    fn validate_overhead() {
        let cases = [
            (25, true),
            (5, true),
            (100, true),
            (3, false),
            (150, false),
            (0, true),
        ];
        for (pct, ok) in cases {
            let mut cfg = Config {
                overhead_bw: pct,
                ..Config::default()
            };
            assert_eq!(cfg.validate().is_ok(), ok, "overhead={pct}");
        }
    }

    #[test]
    fn validate_stream_id() {
        let mut cfg = Config {
            stream_id: "live/test".into(),
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());

        let mut cfg = Config {
            stream_id: "a".repeat(513),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn validate_passphrase() {
        let cases: [(String, bool); 5] = [
            (String::new(), true),
            ("1234567890".into(), true),
            ("a".repeat(80), true),
            ("short".into(), false),
            ("a".repeat(81), false),
        ];
        for (passphrase, ok) in cases {
            let len = passphrase.len();
            let mut cfg = Config {
                passphrase,
                ..Config::default()
            };
            assert_eq!(cfg.validate().is_ok(), ok, "passphrase len={len}");
        }
    }

    #[test]
    fn latency_ms() {
        let cfg = Config {
            latency: Duration::from_millis(120),
            ..Config::default()
        };
        assert_eq!(cfg.latency_ms(), 120);
        let cfg = Config {
            latency: Duration::from_millis(500),
            ..Config::default()
        };
        assert_eq!(cfg.latency_ms(), 500);
    }

    #[test]
    fn validate_linger() {
        // Above max → clamped to MAX_LINGER.
        let mut cfg = Config {
            linger: Duration::from_secs(200),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.linger, MAX_LINGER);

        // Valid linger preserved.
        let mut cfg = Config {
            linger: Duration::from_secs(1),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.linger, Duration::from_secs(1));
    }

    #[test]
    fn validate_peer_idle_timeout() {
        let mut cfg = Config::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.peer_idle_timeout, DEFAULT_PEER_IDLE_TIMEOUT);

        let mut cfg = Config {
            peer_idle_timeout: Duration::from_secs(10),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.peer_idle_timeout, Duration::from_secs(10));

        let mut cfg = Config {
            peer_idle_timeout: Duration::from_millis(500),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn validate_km_refresh() {
        let mut cfg = Config {
            passphrase: "1234567890".into(),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.km_refresh_rate, DEFAULT_KM_REFRESH_RATE);
        assert_eq!(cfg.km_pre_announce, DEFAULT_KM_PRE_ANNOUNCE);

        let mut cfg = Config::default();
        cfg.validate().unwrap();
        assert_eq!(cfg.km_refresh_rate, 0);

        let mut cfg = Config {
            passphrase: "1234567890".into(),
            km_refresh_rate: 100,
            km_pre_announce: 60,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            passphrase: "1234567890".into(),
            km_refresh_rate: 100,
            km_pre_announce: 10,
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_buffer_sizing() {
        let mut cfg = Config {
            fc: 16,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            fc: MIN_FC,
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());

        let mut cfg = Config {
            send_buf_size: 16,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            recv_buf_size: 16,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        // RecvBufSize > FC clamped to FC.
        let mut cfg = Config {
            fc: 64,
            recv_buf_size: 128,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.recv_buf_size, 64);
    }

    #[test]
    fn latency_split() {
        let mut cfg = Config {
            latency: Duration::from_millis(200),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.recv_latency, Duration::from_millis(200));
        assert_eq!(cfg.peer_latency, Duration::from_millis(200));
        assert_eq!(cfg.recv_latency_ms(), 200);
        assert_eq!(cfg.peer_latency_ms(), 200);

        let mut cfg = Config {
            latency: Duration::from_millis(120),
            recv_latency: Duration::from_millis(300),
            peer_latency: Duration::from_millis(50),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.recv_latency_ms(), 300);
        assert_eq!(cfg.peer_latency_ms(), 50);

        let mut cfg = Config {
            recv_latency: Duration::from_millis(5),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            peer_latency: Duration::from_millis(5),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn tsbpd_and_tlpktdrop_enabled() {
        let cfg = Config {
            congestion: Some(CongestionType::Live),
            ..Config::default()
        };
        assert!(cfg.tsbpd_enabled() && cfg.tlpktdrop_enabled());
        let cfg = Config {
            congestion: Some(CongestionType::File),
            ..Config::default()
        };
        assert!(!cfg.tsbpd_enabled() && !cfg.tlpktdrop_enabled());
        let cfg = Config::default(); // None → live
        assert!(cfg.tsbpd_enabled());
    }

    #[test]
    fn retransmit_algo_defaults() {
        let cfg = Config {
            congestion: Some(CongestionType::Live),
            ..Config::default()
        };
        assert_eq!(cfg.retransmit_algo(), 1);
        let cfg = Config {
            congestion: Some(CongestionType::File),
            ..Config::default()
        };
        assert_eq!(cfg.retransmit_algo(), 0);
        let cfg = Config {
            congestion: Some(CongestionType::Live),
            retransmit_algo: Some(0),
            ..Config::default()
        };
        assert_eq!(cfg.retransmit_algo(), 0);
        let cfg = Config {
            congestion: Some(CongestionType::File),
            retransmit_algo: Some(1),
            ..Config::default()
        };
        assert_eq!(cfg.retransmit_algo(), 1);
    }

    #[test]
    fn syn_and_drift_defaults() {
        let cfg = Config::default();
        assert!(cfg.drift_tracer_enabled());
        assert!(cfg.snd_syn_enabled());
        assert!(cfg.rcv_syn_enabled());
        assert!(cfg.message_api_enabled());

        let cfg = Config {
            drift_tracer: Some(false),
            ..Config::default()
        };
        assert!(!cfg.drift_tracer_enabled());
        let cfg = Config {
            snd_syn: Some(false),
            ..Config::default()
        };
        assert!(!cfg.snd_syn_enabled());
        let cfg = Config {
            rcv_syn: Some(false),
            ..Config::default()
        };
        assert!(!cfg.rcv_syn_enabled());
        let cfg = Config {
            message_api: Some(false),
            ..Config::default()
        };
        assert!(!cfg.message_api_enabled());
    }

    #[test]
    fn congestion_string() {
        assert_eq!(
            Config {
                congestion: Some(CongestionType::Live),
                ..Config::default()
            }
            .congestion_string(),
            "live"
        );
        assert_eq!(
            Config {
                congestion: Some(CongestionType::File),
                ..Config::default()
            }
            .congestion_string(),
            "file"
        );
        assert_eq!(Config::default().congestion_string(), "live");
    }

    #[test]
    fn srt_flags_modes() {
        // File mode: no TSBPD bits.
        let mut cfg = Config {
            congestion: Some(CongestionType::File),
            ..Config::default()
        };
        cfg.validate().unwrap();
        let f = cfg.srt_flags();
        assert_eq!(f & flags::TSBPD_SEND, 0);
        assert_eq!(f & flags::TSBPD_RECV, 0);

        // Live mode: TSBPD set.
        let mut cfg = Config {
            congestion: Some(CongestionType::Live),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_ne!(cfg.srt_flags() & flags::TSBPD_SEND, 0);

        // Stream mode: STREAM bit set.
        let mut cfg = Config {
            message_api: Some(false),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_ne!(cfg.srt_flags() & flags::STREAM, 0);

        // NAKReport=false: periodic-NAK bit cleared.
        let mut cfg = Config {
            nak_report: Some(false),
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.srt_flags() & flags::PERIODIC_NAK, 0);
    }

    #[test]
    fn validate_trans_type() {
        let mut cfg = Config {
            trans_type: TransType::File,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.congestion, Some(CongestionType::File));
        assert_eq!(cfg.linger, MAX_LINGER); // file defaults linger to 180s
        assert!(!cfg.message_api_enabled());
    }

    #[test]
    fn trans_type_display() {
        assert_eq!(TransType::Live.to_string(), "live");
        assert_eq!(TransType::File.to_string(), "file");
        assert_eq!(TransType::Live.as_str(), "live");
        assert_eq!(TransType::File.as_str(), "file");
    }

    #[test]
    fn validate_payload_size() {
        let mut cfg = Config {
            payload_size: 100,
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());

        let mut cfg = Config {
            payload_size: 10,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            mss: 100,
            payload_size: 100,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn validate_key_length() {
        let mut cfg = Config {
            passphrase: "1234567890".into(),
            key_length: 20,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
        for kl in [16, 24, 32] {
            let mut cfg = Config {
                passphrase: "1234567890".into(),
                key_length: kl,
                ..Config::default()
            };
            assert!(cfg.validate().is_ok(), "kl={kl}");
        }
    }

    #[test]
    fn validate_ip_ttl() {
        let mut cfg = Config {
            ip_ttl: 0,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.ip_ttl, -1);

        let mut cfg = Config {
            ip_ttl: 300,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());

        let mut cfg = Config {
            ip_ttl: 64,
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_ip_tos() {
        let mut cfg = Config {
            ip_tos: 300,
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
        let mut cfg = Config {
            ip_tos: 128,
            ..Config::default()
        };
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn validate_udp_buf_sizes() {
        let mut cfg = Config {
            udp_send_buf_size: -1,
            udp_recv_buf_size: -1,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.udp_send_buf_size, 0);
        assert_eq!(cfg.udp_recv_buf_size, 0);

        let mut cfg = Config {
            udp_send_buf_size: 100,
            udp_recv_buf_size: 100,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert!(cfg.udp_send_buf_size >= cfg.mss);
        assert!(cfg.udp_recv_buf_size >= cfg.mss);
    }

    #[test]
    fn validate_input_bw_loss_ttl_snddrop() {
        let mut cfg = Config {
            input_bw: -10,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.input_bw, 0);

        let mut cfg = Config {
            loss_max_ttl: -5,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.loss_max_ttl, 0);

        let mut cfg = Config {
            snd_drop_delay: -5,
            ..Config::default()
        };
        cfg.validate().unwrap();
        assert_eq!(cfg.snd_drop_delay, -1);
    }

    #[test]
    fn validate_packet_filter() {
        let mut cfg = Config {
            packet_filter: "invalid-filter-string".into(),
            ..Config::default()
        };
        assert!(cfg.validate().is_err());
    }
}
