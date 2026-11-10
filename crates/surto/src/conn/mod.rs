//! The sans-I/O SRT connection state machine.
//!
//! [`Connection`] owns buffering, congestion control, RTT estimation, and pacing.
//! It performs no I/O and receives time explicitly as [`Timestamp`] values.
//!
//! - Feed packets through [`handle_packet`](Connection::handle_packet) and timer
//!   ticks through [`handle_timeout`](Connection::handle_timeout).
//! - Submit application data through [`write`](Connection::write).
//! - Drain packets with [`poll_transmit`](Connection::poll_transmit) and
//!   application signals with [`poll_event`](Connection::poll_event).
//! - Schedule the next wakeup with [`poll_timeout`](Connection::poll_timeout).

use std::collections::VecDeque;
use std::net::SocketAddr;
use std::time::Duration;

use bytes::Bytes;

use crate::clock::{Microseconds, Timestamp};
use crate::config::{CongestionType, MAX_LINGER};
use crate::congestion::{Controller, FileCC, LiveCC};
use crate::crypto::{CipherMode, Context};
use crate::filter::RecoveredPacket;
use crate::packet::{
    Cif, CifAck, CifDropReq, CifKeyMaterial, CifNak, CtrlType, Header, HeaderBody,
    Packet, PacketEncryption, PacketPosition, SubType, flags,
};
use crate::seq::Number;
use crate::tsbpd::Timer;

mod sndrate;
mod sockopt;
use sndrate::SndRateEstimator;
pub use sockopt::{ConnState, EVENT_ERR, EVENT_IN, EVENT_OUT, SockOpt, SockOptValue};

/// Maximum 26-bit message number (`0x03FFFFFF`); the counter wraps to 1.
const MAX_MESSAGE_NUMBER: u32 = 0x03FF_FFFF;

/// SRT SYN interval (10 ms): the full-ACK period and timer tick.
const SYN_INTERVAL: Microseconds = Microseconds(10_000);
/// Maximum the pacing schedule may lag real time (5 ms). Catch-up pacing
/// advances the next-send time from the previously scheduled time so one driver
/// wakeup releases the accrued backlog; this floor bounds how large that
/// catch-up burst can grow after a stall (e.g. a closed flow window).
const MAX_PACING_LAG: Microseconds = Microseconds(5_000);
/// Keepalive interval (1 s) of sender inactivity.
const KEEPALIVE_PERIOD: Microseconds = Microseconds(1_000_000);
/// Minimum EXP (expiry) interval (300 ms) per the SRT spec.
const MIN_EXP_INTERVAL: Microseconds = Microseconds(300_000);
/// Maximum EXP count before a connection may be declared dead.
const MAX_EXP_COUNT: i64 = 16;
/// `SELF_CLOCK_INTERVAL`: packets between escalating lite ACKs.
const LITE_ACK_PERIOD: i64 = 64;
/// Slots in the ACK-send-time ring (power of two for masking).
const ACK_TIME_SLOTS: u32 = 64;
/// Maximum KMREQ retransmissions during a mid-stream rekey.
const SRT_MAX_KM_RETRY: i32 = 10;
/// Minimum KMREQ retry interval before the 1.5 RTT multiplier, giving a
/// 150 ms effective floor.
const KM_RETRY_MIN_RTT_US: i64 = 100_000;

/// Per-packet wire-header overhead included in the input-rate estimate.
const INPUT_RATE_HEADER: i64 = 44;
/// Input-rate fast-start window before switching to steady-state sampling.
const INPUT_RATE_FAST_US: i64 = 500_000;
/// Input-rate steady-state sampling window.
const INPUT_RATE_RUNNING_US: i64 = 1_000_000;
/// Packet count that triggers an early fast-start rate update.
const INPUT_RATE_MAX_PACKETS: i64 = 50;
/// Soft per-NAK cap on expanded deferred-loss ranges. Multiple expired ranges
/// can exceed this cap by one sequence number per additional range.
const FRESH_LOSS_NAK_CAP: usize = 10_000;

/// A deferred-loss range awaiting NAK after its TTL expires. Reorder tolerance
/// allows delayed packets to fill a gap before it is reported.
#[derive(Clone, Copy)]
struct FreshLossEntry {
    /// First lost sequence number (inclusive).
    seq_lo: u32,
    /// Last lost sequence number (inclusive).
    seq_hi: u32,
    /// Time-to-live, decremented once per received in-buffer packet; the range
    /// is NAK'd when it reaches 0.
    ttl: i32,
}

/// A token bucket limiting retransmission bandwidth (`SRTO_MAXREXMITBW`).
///
/// It refills at `max_bytes_per_sec`, permits a one-second burst, and uses
/// injected timestamps. The first call seeds its refill epoch.
struct RexmitTokenBucket {
    /// The retransmit-bandwidth cap, bytes/sec.
    max_bytes_per_sec: i64,
    /// Available tokens (bytes).
    tokens: i64,
    /// When tokens were last refilled (`None` until the first [`allow`] call).
    ///
    /// [`allow`]: RexmitTokenBucket::allow
    last_refill: Option<Timestamp>,
}

impl RexmitTokenBucket {
    /// Creates a rate-limited bucket pre-filled with a 100 ms burst.
    fn new(max_bytes_per_sec: i64) -> RexmitTokenBucket {
        RexmitTokenBucket {
            max_bytes_per_sec,
            tokens: max_bytes_per_sec / 10,
            last_refill: None,
        }
    }

    /// Refills based on elapsed time (capped at one second's worth) and, if at
    /// least `bytes` tokens are available, deducts them and returns `true`.
    /// Otherwise leaves the bucket untouched and returns `false` (skip this
    /// retransmit; the peer will re-NAK).
    fn allow(&mut self, now: Timestamp, bytes: usize) -> bool {
        match self.last_refill {
            None => self.last_refill = Some(now),
            Some(last) => {
                let elapsed_us = now.sub(last).0; // microseconds
                if elapsed_us > 0 {
                    // refill = bytes/sec · (elapsed_us / 1e6); cap at one second.
                    let refill =
                        self.max_bytes_per_sec.saturating_mul(elapsed_us) / 1_000_000;
                    self.tokens = (self.tokens + refill).min(self.max_bytes_per_sec);
                    self.last_refill = Some(now);
                }
            }
        }
        if self.tokens >= bytes as i64 {
            self.tokens -= bytes as i64;
            true
        } else {
            false
        }
    }
}

/// An error from an application-facing connection operation.
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The operation cannot complete now without blocking (the send buffer or
    /// flow window is full); retry after a [`Event::Writable`].
    #[error("srt: operation would block")]
    WouldBlock,

    /// A payload exceeded the per-packet maximum in live/TSBPD mode.
    #[error("srt: payload size {size} exceeds maximum {max}")]
    PayloadTooLarge {
        /// The attempted payload size.
        size: usize,
        /// The maximum allowed payload size.
        max: usize,
    },

    /// The congestion controller rejected the transfer arguments.
    #[error(transparent)]
    Congestion(#[from] crate::congestion::Error),

    /// The peer violated the protocol; the connection is broken.
    #[error("srt: {0}")]
    ConnectionBroken(&'static str),

    /// The connection timed out due to peer inactivity.
    #[error("srt: connection timeout")]
    Timeout,

    /// The peer sent a SHUTDOWN control packet; the connection is closed.
    #[error("srt: peer shutdown")]
    PeerShutdown,

    /// The peer reported an unrecoverable processing error via UMSG_PEERERROR
    /// (e.g. a filesystem write failure during file transfer). Reported once per
    /// occurrence to the next [`write`](Connection::write); the connection stays
    /// up, so the application may retry or close. The peer's error code is in
    /// [`Stats::peer_error_code`].
    #[error("srt: peer error")]
    PeerError,

    /// `set_option` was called on a read-only socket option.
    #[error("srt: socket option is read-only")]
    ReadOnlyOption,

    /// `get_option` or `set_option` received an unsupported socket option.
    #[error("srt: invalid socket option")]
    InvalidOption,

    /// `set_option` received a value of the wrong type or out of the option's
    /// valid range.
    #[error("srt: invalid value for socket option")]
    InvalidOptionValue,

    /// The selected backend does not implement the requested operation.
    #[error("srt: unsupported operation: {0}")]
    UnsupportedOperation(&'static str),

    /// A transport backend operation failed.
    #[error("{0}")]
    Backend(#[from] crate::errors::BackendError),
}

/// An application-level signal emitted by the connection.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Event {
    /// Send-buffer space has been freed; a previously blocked
    /// [`write`](Connection::write) may now proceed.
    Writable,

    /// New application data is available to read.
    Readable,

    /// The connection has failed and is shutting down; the reason is available
    /// from [`take_error`](Connection::take_error).
    Closed,
}

/// Key-material negotiation state for one direction of a connection.
/// An HSv5 handshake exchanges keys before construction, so the initial state
/// is [`Secured`](KmState::Secured) or [`Unsecured`](KmState::Unsecured).
/// Mid-stream key rotation and errors can transition to the other states.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(i32)]
#[non_exhaustive]
pub enum KmState {
    /// No encryption is configured on this direction.
    #[default]
    Unsecured = 0,
    /// Encryption was requested but key material is not yet installed.
    Securing = 1,
    /// Key material is installed; payloads are encrypted.
    Secured = 2,
    /// A passphrase was required but the peer supplied none.
    NoSecret = 3,
    /// The supplied passphrase did not unwrap the peer's key material.
    BadSecret = 4,
    /// The peer's cipher mode is incompatible with ours.
    BadCryptoMode = 5,
}

/// Internal event counters accumulated over the connection's lifetime.
#[derive(Default)]
struct Counters {
    /// Key-material requests sent after the handshake; inline handshake material
    /// and KMRSP echoes are excluded.
    sent_km: u64,
    /// Key-material control packets received (KMREQ/KMRSP).
    recv_km: u64,
    sent_packets: u64,
    sent_bytes: u64,
    retrans_packets: u64,
    retrans_bytes: u64,
    recv_packets: u64,
    recv_bytes: u64,
    recv_retrans: u64,
    recv_loss: u64,
    lost_packets: u64,
    sent_dropped: u64,
    recv_dropped: u64,
    recv_undecrypt: u64,
    sent_acks: u64,
    sent_naks: u64,
    sent_ackacks: u64,
    recv_acks: u64,
    recv_naks: u64,
    recv_ackacks: u64,
    /// Payload bytes of retransmitted packets received.
    recv_retrans_bytes: u64,
    /// Payload bytes of packets that failed decryption.
    recv_undecrypt_bytes: u64,
    /// Packets that arrived after already being dropped/ACK'd (belated).
    recv_belated: u64,
    /// Payload bytes of belated packets.
    recv_belated_bytes: u64,
    /// EWMA (factor 0.2) of belated arrival lateness, microseconds.
    recv_belated_time_avg: i64,
    /// Payload bytes of receiver-dropped (too-late) packets.
    recv_dropped_bytes: u64,
    /// Payload bytes of sender-dropped (too-late / TTL) packets.
    sent_dropped_bytes: u64,
    /// FEC control packets sent.
    snd_filter_extra: u64,
    /// FEC control packets received.
    rcv_filter_extra: u64,
    /// Packets recovered by the FEC receiver.
    rcv_filter_supply: u64,
    /// Irrecoverable losses the FEC receiver reported to ARQ (NAK'd).
    rcv_filter_loss: u64,
}

/// Smoothed buffer-occupancy state.
#[derive(Default)]
struct BufferStatsState {
    avg_snd_buf_pkts: f64,
    avg_snd_buf_bytes: f64,
    avg_rcv_buf_pkts: f64,
    avg_rcv_buf_bytes: f64,
    /// Time of the last accepted buffer-occupancy sample.
    /// Used both for the 25 ms sampling gate and the time-proportional IIR weight.
    last_sample: Timestamp,
    initialized: bool,
}

/// Connection statistics: counters plus current buffer, RTT, and bandwidth state.
///
/// Fields suffixed `total_bytes` include IP/UDP/SRT overhead
/// ([`WIRE_HEADER_SIZE`](crate::packet::WIRE_HEADER_SIZE)); payload byte fields
/// exclude it. [`Connection::stats`] returns lifetime totals with `clear = false`
/// and interval deltas with `clear = true`. Bitrates are computed only for
/// interval snapshots.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    /// Microseconds since the first observed clock reading. This remains a
    /// lifetime value in interval snapshots.
    pub duration_us: i64,

    // --- Sent packet/byte counters ---
    /// Total data packets sent (including retransmissions).
    pub sent_packets: u64,
    /// Payload bytes sent.
    pub sent_bytes: u64,
    /// Unique data packets sent (`sent_packets − retrans_packets`).
    pub sent_unique_packets: u64,
    /// Payload bytes for unique sends (`sent_bytes − retrans_bytes`).
    pub sent_unique_bytes: u64,
    /// Retransmitted packets sent.
    pub retrans_packets: u64,
    /// Payload bytes retransmitted.
    pub retrans_bytes: u64,

    // --- Received packet/byte counters ---
    /// Total data packets received (including retransmissions).
    pub recv_packets: u64,
    /// Payload bytes received.
    pub recv_bytes: u64,
    /// Unique data packets received (`recv_packets − recv_retrans`).
    pub recv_unique_packets: u64,
    /// Payload bytes for unique receives (`recv_bytes − recv_retrans_bytes`).
    pub recv_unique_bytes: u64,
    /// Retransmitted packets received.
    pub recv_retrans: u64,
    /// Payload bytes of retransmitted packets received.
    pub recv_retrans_bytes: u64,

    // --- Loss ---
    /// Packets reported lost at the sender (from NAKs).
    pub lost_packets: u64,
    /// Packets detected missing at the receiver (gap detection).
    pub recv_loss: u64,
    /// `lost_packets / sent_packets × 100` (instantaneous).
    pub send_loss_rate: f64,
    /// `recv_dropped / (recv_packets + recv_dropped) × 100` (instantaneous).
    pub recv_loss_rate: f64,

    // --- Total bytes (payload + 44-byte header per packet) ---
    /// Payload + headers for all sent packets.
    pub sent_total_bytes: u64,
    /// Payload + headers for all received packets.
    pub recv_total_bytes: u64,
    /// Payload + headers for unique sent packets.
    pub sent_unique_total_bytes: u64,
    /// Payload + headers for unique received packets.
    pub recv_unique_total_bytes: u64,
    /// Estimated bytes for receiver-detected losses (`recv_loss × (payload+44)`).
    pub recv_loss_bytes: u64,
    /// Payload + headers for retransmitted packets sent.
    pub retrans_total_bytes: u64,
    /// Payload + headers for retransmitted packets received.
    pub recv_retrans_total_bytes: u64,
    /// Payload + headers for sender-dropped packets.
    pub sent_drop_total_bytes: u64,
    /// Payload + headers for receiver-dropped packets.
    pub recv_drop_total_bytes: u64,
    /// Payload + headers for belated packets.
    pub recv_belated_total_bytes: u64,
    /// Payload + headers for undecryptable packets.
    pub recv_undecrypt_total_bytes: u64,

    // --- Bitrates (interval/`clear` mode only; zero in cumulative mode) ---
    /// Send bitrate over the interval, Mbps.
    pub mbps_send_rate: f64,
    /// Receive bitrate over the interval, Mbps.
    pub mbps_recv_rate: f64,

    // --- RTT (instantaneous) ---
    /// Smoothed RTT, microseconds.
    pub rtt_us: i64,
    /// RTT variance, microseconds.
    pub rtt_var_us: i64,
    /// `rtt / negotiated_latency` (0 if no latency).
    pub rtt_factor: f64,

    // --- Flight and buffer state (instantaneous) ---
    /// Unacknowledged packets in flight.
    pub flight_size: usize,
    /// Current flow window (packets).
    pub flow_window: usize,
    /// Packets currently in the send buffer.
    pub send_buf_packets: usize,
    /// Free slots in the send buffer.
    pub send_buf_available: usize,
    /// Estimated payload bytes in the send buffer.
    pub send_buf_bytes: usize,
    /// Packets currently in the receive buffer.
    pub recv_buf_packets: usize,
    /// Free slots in the receive buffer.
    pub recv_buf_available: usize,
    /// Estimated payload bytes in the receive buffer.
    pub recv_buf_bytes: usize,

    // --- Instantaneous measurements ---
    /// Microseconds since the last inbound packet of any kind (data, ACK,
    /// keepalive); 0 before the first packet. The group backup-mode stability
    /// The group state machine uses this to detect unresponsive links.
    pub us_since_last_recv: i64,
    /// Negotiated TSBPD receive delay, microseconds.
    pub negotiated_latency_us: i64,
    /// Receiver packet rate (packets/sec).
    pub packet_receive_rate: u32,
    /// Probe-pair link-capacity estimate (packets/sec).
    pub estimated_bandwidth: u32,
    /// Inter-packet send period (microseconds).
    pub pkt_send_period_us: i64,
    /// Configured maximum bandwidth, Mbps.
    pub mbps_max_bw: f64,
    /// Age of the oldest unacked packet in the send buffer, milliseconds.
    pub ms_snd_buf: i64,
    /// Estimated timespan of data in the receive buffer, milliseconds.
    pub ms_rcv_buf: i64,
    /// IIR-8 smoothed link-capacity the peer advertised in ACKs (packets/sec) —
    /// the value the sender's congestion controller acts on. (surto extra.)
    pub smooth_bw: u32,
    /// IIR-8 smoothed packet-receiving-rate the peer advertised in ACKs
    /// (packets/sec) — drives the file-mode congestion window. (surto extra.)
    pub smooth_delivery: u32,

    // --- Control packet counters ---
    /// ACK control packets sent.
    pub sent_acks: u64,
    /// NAK control packets sent.
    pub sent_naks: u64,
    /// ACKACK control packets sent.
    pub sent_ackacks: u64,
    /// ACK control packets received.
    pub recv_acks: u64,
    /// NAK control packets received.
    pub recv_naks: u64,
    /// ACKACK control packets received.
    pub recv_ackacks: u64,

    // --- Receiver-side counters ---
    /// Packets dropped at the receiver (too late).
    pub recv_dropped: u64,
    /// Payload bytes of receiver-dropped packets.
    pub recv_dropped_bytes: u64,
    /// Packets that arrived after already being dropped/ACK'd (belated).
    pub recv_belated: u64,
    /// Payload bytes of belated packets.
    pub recv_belated_bytes: u64,
    /// Packets that failed decryption.
    pub recv_undecrypt: u64,
    /// Payload bytes of undecryptable packets.
    pub recv_undecrypt_bytes: u64,

    // --- Sender-side counters ---
    /// Packets dropped from the send buffer (too late / TTL).
    pub sent_dropped: u64,
    /// Payload bytes of sender-dropped packets.
    pub sent_dropped_bytes: u64,

    // --- Key management ---
    /// Key-material control packets sent (KMREQ).
    pub sent_km: u64,
    /// Key-material control packets received (KMREQ/KMRSP).
    pub recv_km: u64,
    /// Send-direction key-material state.
    pub snd_km_state: KmState,
    /// Receive-direction key-material state.
    pub rcv_km_state: KmState,
    /// Error code from the most recent UMSG_PEERERROR (0 if none). (surto extra.)
    pub peer_error_code: u32,

    // --- Sender duration and congestion ---
    /// Accumulated microseconds the sender had data to transmit.
    pub snd_duration_us: i64,
    /// Congestion window in packets.
    pub congestion_window: usize,

    // --- Reorder tracking ---
    /// Current (dynamic) reorder tolerance, packets.
    pub reorder_tolerance: i32,
    /// Maximum observed reorder distance, packets.
    pub reorder_distance: i32,

    // --- Belated arrival timing ---
    /// EWMA of belated-packet lateness, microseconds.
    pub rcv_avg_belated_time_us: i64,

    // --- FEC statistics ---
    /// FEC control packets sent.
    pub snd_filter_extra: u64,
    /// FEC control packets received.
    pub rcv_filter_extra: u64,
    /// Packets recovered by FEC.
    pub rcv_filter_supply: u64,
    /// Irrecoverable losses reported by FEC to ARQ.
    pub rcv_filter_loss: u64,

    // --- Negotiated parameters ---
    /// Negotiated maximum segment size (`payload + 44`).
    pub negotiated_mss: i32,
    /// Negotiated flow-control window.
    pub negotiated_fc: i32,
    /// Peer's TSBPD delay (sender side), microseconds.
    pub ms_snd_tsbpd_delay_us: i64,
    /// Local TSBPD delay (receiver side), microseconds.
    pub ms_rcv_tsbpd_delay_us: i64,
}

/// [`Stats`] with smoothed buffer occupancy and send rate, returned by
/// [`Connection::extended_stats`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExtendedStats {
    /// The base statistics snapshot.
    pub base: Stats,
    /// IIR-8 smoothed send-buffer occupancy, packets.
    pub avg_snd_buf_pkts: f64,
    /// IIR-8 smoothed send-buffer occupancy, bytes.
    pub avg_snd_buf_bytes: f64,
    /// IIR-8 smoothed receive-buffer occupancy, packets.
    pub avg_rcv_buf_pkts: f64,
    /// IIR-8 smoothed receive-buffer occupancy, bytes.
    pub avg_rcv_buf_bytes: f64,
    /// Smoothed send rate, packets/sec.
    pub send_rate_pps: i64,
    /// Smoothed send rate, bytes/sec.
    pub send_rate_bps: i64,
}

/// Parameters for creating a [`Connection`].
///
/// It is intentionally not `Clone`/`Debug`: it may carry a move-only encryption
/// [`Context`]. A `Default` impl is provided below.
pub struct ConnConfig {
    /// Our own socket ID (the destination stamped on recovered FEC packets).
    pub socket_id: u32,
    /// The peer's address (stamped on outbound packets).
    pub remote_addr: Option<SocketAddr>,
    /// The peer's socket ID (the destination on outbound packets).
    pub peer_socket_id: u32,
    /// First sequence number to send.
    pub send_isn: Number,
    /// First sequence number to receive.
    pub recv_isn: Number,
    /// Send buffer capacity, packets.
    pub send_buf_size: usize,
    /// Receive buffer capacity, packets.
    pub recv_buf_size: usize,
    /// Negotiated TSBPD receive delay (live mode only; 0 ⇒ disabled).
    pub tsbpd_delay: Microseconds,
    /// Whether the peer sends periodic NAK reports (enables the rexmit timing gate).
    pub peer_nak_report: bool,
    /// Whether to send periodic NAK reports (disabled in file mode).
    pub nak_report: bool,
    /// Retransmission algorithm: 0 = always immediate, 1 = timing gate.
    pub retransmit_algo: i32,
    /// Peer inactivity timeout before the connection is declared dead.
    pub peer_idle_timeout: Microseconds,
    /// Flow-control window, packets.
    pub fc: i32,
    /// Maximum payload per packet (MSS minus header overhead).
    pub payload_size: usize,
    /// Maximum sending bandwidth, bytes/sec (0 = controller default).
    pub max_bw: i64,
    /// Congestion-control algorithm.
    pub congestion: CongestionType,
    /// Whether the message API preserves message boundaries.
    pub message_api: bool,
    /// SRT timestamp at connection creation, subtracted from outbound stamps.
    pub snd_ts_base: u32,
    /// Encryption context (`None` ⇒ unencrypted).
    pub crypto: Option<crate::crypto::Context>,
    /// Which key slot encrypts outbound data.
    pub active_key: crate::packet::PacketEncryption,
    /// FEC filter configuration string (empty ⇒ FEC disabled).
    pub packet_filter: String,
    /// The peer's handshake timestamp, used to align the TSBPD time base with the
    /// peer's `timestamp == 0` epoch.
    pub peer_start_time: u32,
    /// The peer's negotiated SRT version (0 if unknown). Selects the ACK CIF
    /// wire layout for old peers (v1.0.2 / pre-1.0.3).
    pub peer_srt_version: u32,
    /// The peer's TSBPD receive delay, used to size the sender too-late-drop
    /// threshold (0 ⇒ fall back to the local `tsbpd_delay`).
    pub peer_tsbpd_delay: Microseconds,
    /// Extra sender-drop delay in milliseconds (`SRTO_SNDDROPDELAY`); `-1`
    /// disables sender-side too-late drop entirely.
    pub snd_drop_delay: i32,
    /// Whether TSBPD drift correction is enabled (`SRTO_DRIFTTRACER`).
    pub drift_tracer: bool,
    /// The encryption passphrase, needed to wrap fresh key material when sending
    /// a mid-stream KMREQ during key rotation (empty ⇒ no rekey).
    pub passphrase: String,
    /// Packets sent before the active key is rotated (`SRTO_KMREFRESHRATE`); 0
    /// disables mid-stream rekey.
    pub km_refresh_rate: u64,
    /// Packets before the refresh point at which the new key is pre-announced via
    /// KMREQ (`SRTO_KMPREANNOUNCE`); also the post-switch grace before the old key
    /// is decommissioned.
    pub km_pre_announce: u64,
    /// Maximum reorder tolerance in packets (`SRTO_LOSSMAXTTL`); 0 disables the
    /// fresh-loss NAK deferral (gaps are NAK'd immediately).
    pub loss_max_ttl: i32,
    /// Maximum retransmission bandwidth, bytes/sec (`SRTO_MAXREXMITBW`); 0 ⇒
    /// retransmits are unlimited.
    pub max_rexmit_bw: i64,
    /// Estimated input bandwidth, bytes/sec (`SRTO_INPUTBW`); when `max_bw == 0`
    /// and this is set, the pacing rate is `input_bw·(100+overhead)/100`.
    pub input_bw: i64,
    /// Minimum input-bandwidth floor for auto-rate sampling, bytes/sec
    /// (`SRTO_MININPUTBW`).
    pub min_input_bw: i64,
    /// Bandwidth overhead percentage applied to the input/auto-sampled rate
    /// (`SRTO_OHEADBW`); not applied to an explicit `max_bw`.
    pub overhead_bw: i32,
    /// Whether this is the listener side. Selects the key-material state
    /// reported by `SockOpt::KmState`.
    pub is_server: bool,
    /// Whether encryption was enforced during the handshake
    /// (`SRTO_ENFORCEDENCRYPTION`). Read-only telemetry surfaced via `GetOption`.
    pub enforced_encryption: bool,
    /// Whether the listener accepts grouped (bonded) connections
    /// (`SRTO_GROUPCONNECT`). Read-only telemetry surfaced via `GetOption`.
    pub group_connect: bool,
    /// This connection's group id when it is a member of a bonded group
    /// (0 = not grouped). Negotiated via the handshake group extension.
    pub group_id: u32,
    /// The peer's group id (0 = peer not group-aware). When non-zero the peer
    /// negotiated the group handshake extension and shares one sequence space,
    /// so the group manager may override this link's send sequence.
    pub peer_group_id: u32,
    /// Group type when grouped: 1 = broadcast, 2 = backup (0 = none).
    pub group_type: u8,
    /// This member's group activation weight (backup mode priority).
    pub group_weight: u16,
    /// Negotiated handshake version: `4` for legacy HSv4 with post-handshake
    /// feature negotiation, or `0`/`5` for HSv5.
    pub hs_version: u8,
    /// Whether this side initiates the HSv4 feature exchange. The sender sends
    /// HSREQ first; the listener responds with HSRSP.
    pub is_initiator: bool,
    /// Minimum SRT version required of the peer (`SRTO_MINVERSION`). Read-only
    /// telemetry surfaced via `GetOption`.
    pub min_version: u32,
    /// Maximum time a graceful close waits for the send buffer to drain
    /// (`SRTO_LINGER`). Stored for `GetOption`/`SetOption` round-trips; the io
    /// edge owns the actual drain deadline.
    pub linger: Duration,
}

impl Default for ConnConfig {
    fn default() -> ConnConfig {
        ConnConfig {
            socket_id: 0,
            remote_addr: None,
            peer_socket_id: 0,
            send_isn: Number::new(0),
            recv_isn: Number::new(0),
            send_buf_size: 8192,
            recv_buf_size: 8192,
            tsbpd_delay: Microseconds(0),
            peer_nak_report: true,
            nak_report: true,
            retransmit_algo: 1,
            peer_idle_timeout: Microseconds(5_000_000),
            fc: 8192,
            payload_size: crate::packet::MAX_PAYLOAD_SIZE,
            max_bw: 0,
            congestion: CongestionType::Live,
            message_api: true,
            snd_ts_base: 0,
            crypto: None,
            active_key: crate::packet::PacketEncryption::None,
            packet_filter: String::new(),
            peer_start_time: 0,
            peer_srt_version: 0,
            peer_tsbpd_delay: Microseconds(0),
            snd_drop_delay: 0,
            drift_tracer: true,
            passphrase: String::new(),
            km_refresh_rate: 0,
            km_pre_announce: 0,
            loss_max_ttl: 0,
            max_rexmit_bw: 0,
            input_bw: 0,
            min_input_bw: 0,
            overhead_bw: 25,
            is_server: false,
            enforced_encryption: false,
            group_connect: false,
            group_id: 0,
            peer_group_id: 0,
            group_type: 0,
            group_weight: 0,
            hs_version: 0,
            is_initiator: false,
            min_version: 0,
            linger: MAX_LINGER,
        }
    }
}

/// Immutable group-bonding fields negotiated for a connection, read once by the
/// group manager when a member is added (so per-field round-trips are avoided).
#[derive(Clone, Copy, Debug)]
pub struct GroupConnInfo {
    /// This connection's group id (0 = not grouped).
    pub group_id: u32,
    /// The peer's group id (0 = peer not group-aware).
    pub peer_group_id: u32,
    /// Group type (1 = broadcast, 2 = backup; 0 = none).
    pub group_type: u8,
    /// This member's group activation weight.
    pub group_weight: u16,
    /// The peer's initial sequence number (for seeding the group's dedup base).
    pub peer_isn: Number,
}

/// The sans-io SRT connection state machine (see the [module docs](self)).
pub struct Connection {
    // Identity / framing.
    socket_id: u32,
    remote_addr: Option<SocketAddr>,
    peer_socket_id: u32,
    payload_size: usize,
    snd_ts_base: u32,
    message_api: bool,
    tsbpd_enabled: bool,
    /// The peer's negotiated SRT version (selects the ACK CIF wire layout).
    peer_srt_version: u32,
    /// The peer's handshake clock epoch, used to seed the TSBPD time base.
    peer_start_time: u32,
    /// Whether the TSBPD time base has been seeded from the first observed clock
    /// reading (the sans-io core has no clock at construction).
    tsbpd_base_seeded: bool,

    // Send state.
    send_buf: crate::buffer::SendBuffer,
    send_cc: Box<dyn Controller + Send>,
    fc: i32,
    /// Dynamic flow window from the receiver's available buffer (0 = use `fc`).
    flow_window_size: i32,
    message_number: u32,
    msg_in_order: bool,

    // Pacing: the earliest time the next data packet may be transmitted
    // (`None` ⇒ immediately).
    next_send_time: Option<Timestamp>,

    // RTT in microseconds, measured through ACKACK.
    rtt: i64,
    rtt_var: i64,

    // IIR-8 smoothed estimates from full ACKs.
    smooth_bw: u32,
    smooth_delivery: u32,

    // Receive state.
    recv_buf: crate::buffer::RecvBuffer,
    tsbpd_timer: Option<Timer>,

    // Encryption.
    crypto_ctx: Option<crate::crypto::Context>,
    active_key: crate::packet::PacketEncryption,
    /// True once keys are installed (a secured connection drops cleartext data).
    /// Distinct from the rekey-confirmation flag [`km_pending_confirmed`]: this
    /// is the static cleartext-drop gate, set at construction and never cleared.
    ///
    /// [`km_pending_confirmed`]: Self::km_pending_confirmed
    km_confirmed: bool,
    /// Send and receive key-material states.
    snd_km_state: KmState,
    rcv_km_state: KmState,

    /// Passphrase for wrapping fresh key material during key rotation.
    passphrase: String,
    /// Fresh-data packets between active-key rotations (0 ⇒ rekey disabled).
    km_refresh_rate: u64,
    /// Packets before the refresh point to pre-announce the new key, and the
    /// post-switch grace before the old key is decommissioned.
    km_pre_announce: u64,
    /// Fresh-data packets sent since the last key switch.
    km_packet_count: u64,
    /// True once the next key has been generated and announced via KMREQ.
    km_announced: bool,
    /// True once the peer has confirmed the announced key via KMRSP (stops the
    /// KMREQ retry loop). Reset to false at each new pre-announce. NOT the same as
    /// [`km_confirmed`](Self::km_confirmed), the static cleartext-drop gate.
    km_pending_confirmed: bool,
    /// Remaining KMREQ retransmission attempts (counts down from `SRT_MAX_KMRETRY`).
    km_retry_count: i32,
    /// When the last KMREQ was sent, for RTT-based retry pacing.
    km_last_send_time: Option<Timestamp>,
    /// True while the just-switched-from key awaits decommission.
    km_decommission: bool,
    /// Fresh-data packets sent since the last key switch (decommission countdown).
    km_switch_count: u64,
    /// First sequence number stamped with the NEW key after a switch; the old key
    /// must not be cleared until every packet below it is acknowledged, else its
    /// retransmit (re-encrypted from plaintext) would be unencryptable and dropped.
    km_old_key_boundary: Option<Number>,

    // Forward error correction.
    fec_sender: Option<crate::filter::FecSender>,
    fec_receiver: Option<crate::filter::FecReceiver>,
    /// FEC/ARQ cooperation level controlling loss-report NAK suppression.
    #[allow(dead_code)]
    fec_arq_level: crate::filter::ArqLevel,
    /// Outbound FEC control packets (not paced, not encrypted).
    fec_queue: VecDeque<Packet>,

    // Loss / retransmission.
    peer_nak_report: bool,
    periodic_nak: bool,
    retransmit_algo: i32,
    /// Approximate outstanding sender loss-list length (FileCC 2% gate).
    snd_loss_count: i64,
    /// Sender too-late drop threshold (0 ⇒ disabled).
    send_drop_thresh: Microseconds,
    /// CC-derived minimum NAK report interval.
    min_nak_interval: Microseconds,
    peer_idle_timeout: Microseconds,
    /// Retransmit-bandwidth limiter (`SRTO_MAXREXMITBW`); `None` ⇒ unlimited.
    rexmit_shaper: Option<RexmitTokenBucket>,

    /// Configured maximum reorder tolerance (`SRTO_LOSSMAXTTL`); zero disables it.
    max_reorder_tolerance: i32,
    /// Current dynamic reorder tolerance (packets); seeds the TTL of new
    /// fresh-loss entries and grows/shrinks with observed reorder distance.
    reorder_tolerance: i32,
    /// Pending deferred-loss ranges awaiting NAK as their TTLs expire.
    fresh_loss: VecDeque<FreshLossEntry>,
    /// Consecutive in-order/retransmitted deliveries (shrinks tolerance at 50).
    consec_ordered_delivery: i32,
    /// Consecutive early (well-before-TTL) reordered deliveries (shrinks
    /// tolerance at 10).
    consec_early_delivery: i32,
    /// Highest non-retransmitted received sequence number (for reorder distance).
    max_recv_seq: Number,
    /// Whether [`max_recv_seq`](Self::max_recv_seq) has been initialized.
    max_recv_seq_init: bool,
    /// Maximum observed reorder distance.
    #[allow(dead_code)]
    reorder_distance: i32,

    // Periodic-event timing (driven by `handle_timeout`).
    last_full_ack: Option<Timestamp>,
    last_nak_time: Option<Timestamp>,
    last_sent_time: Option<Timestamp>,
    last_recv_time: Option<Timestamp>,
    exp_count: i64,
    rexmit_count: i64,
    next_tick: Option<Timestamp>,

    // ACK bookkeeping (receiver side).
    ack_seq_no: u32,
    rcv_last_ack_ack: u32,
    rcv_pkt_count: i64,
    light_ack_count: i32,
    buffer_was_full: bool,
    /// Ring of `(ack_seq_no, send_time, data_seq)` for RTT measurement via ACKACK.
    ack_send_slots: [(u32, Timestamp, u32); ACK_TIME_SLOTS as usize],
    /// When the last ACKACK was sent, for the per-SYN-interval throttle. Distinct
    /// from [`rcv_last_ack_ack`](Self::rcv_last_ack_ack) (a data seq).
    last_ackack_time: Option<Timestamp>,
    /// The ACK control sequence number of the last ACKACK sent; a repeat means
    /// our ACKACK was lost, so we resend even within the throttle window.
    last_ackack_seq: u32,

    // Auto input-rate sampling (`SRTO_INPUTBW == 0 && SRTO_MAXBW == 0`, live):
    // measures the application's write rate to drive LiveCC pacing.
    /// Whether auto input-rate sampling is active.
    input_rate_enabled: bool,
    /// Whether automatic sampling is eligible. Setting `InputBW` to zero can
    /// re-enable sampling; an explicit `MaxBW` disables it permanently.
    input_rate_auto_capable: bool,
    /// Current sampling window length, μs (500 ms fast-start → 1 s running).
    input_rate_period: i64,
    /// Overhead percentage applied to the sampled rate.
    input_rate_overhead: i32,
    /// Minimum input-bandwidth floor, bytes/sec (0 ⇒ no floor).
    input_rate_min_bw: i64,
    /// Start of the current sampling window (`None` ⇒ not yet seeded).
    input_rate_start: Option<Timestamp>,
    /// Packets accumulated in the current window.
    input_rate_pkts: i64,
    /// Payload bytes accumulated in the current window.
    input_rate_bytes: i64,
    /// Most recent computed input rate, bytes/sec (wire-header-inclusive).
    input_rate_bps: i64,

    // Outbound queues: control packets and retransmissions are sent
    // immediately; fresh data packets are paced.
    ctrl_queue: VecDeque<Packet>,
    rexmit_queue: VecDeque<Packet>,
    data_queue: VecDeque<Packet>,

    // Statistics counters.
    stats: Counters,

    // Application-level signals and terminal error.
    events: VecDeque<Event>,
    error: Option<Error>,
    /// True once a SHUTDOWN has been queued, so graceful close is idempotent.
    shutdown_sent: bool,

    // Last ACK progress, used to detect retransmission timeout.
    last_ack_recv: Option<Timestamp>,

    /// Cleared when a peer error arrives. The next [`write`](Self::write)
    /// returns [`Error::PeerError`] once and resets this flag.
    peer_health: bool,
    /// The error code from the most recent UMSG_PEERERROR (0 if none).
    peer_error_code: u32,

    /// Congestion-control algorithm retained for option queries.
    congestion_type: CongestionType,
    /// Negotiated TSBPD receive delay (retained for `GetOption(RcvLatency)` and
    /// the sender-drop-threshold recompute).
    tsbpd_delay: Microseconds,
    /// The peer's TSBPD delay (retained for `GetOption(SndLatency)` and recompute).
    peer_tsbpd_delay: Microseconds,
    /// Extra sender-drop delay, ms (`SRTO_SNDDROPDELAY`; `-1` disables). Retained
    /// so `SetOption(SndDropDelay)` can recompute [`send_drop_thresh`](Self::send_drop_thresh).
    snd_drop_delay: i32,
    /// Whether TSBPD drift correction is enabled (`GetOption(DriftTracer)`).
    drift_tracer: bool,
    /// Negotiated FEC filter config string (`GetOption(PacketFilter)`).
    packet_filter: String,
    /// Whether this is the listener (server) side (`GetOption(KmState)` selection).
    is_server: bool,
    /// Whether encryption was enforced (`GetOption(EnforcedEncryption)`).
    enforced_encryption: bool,
    /// Whether grouped connections are accepted (`GetOption(GroupConnect)`).
    group_connect: bool,
    /// This connection's group ID; zero when ungrouped.
    group_id: u32,
    /// The peer's group id (0 = peer not group-aware). When non-zero the peer
    /// negotiated the group handshake extension and shares one sequence space.
    peer_group_id: u32,
    /// Group type when grouped (1 = broadcast, 2 = backup; 0 = none).
    group_type: u8,
    /// This member's group activation weight (backup mode priority).
    group_weight: u16,
    /// The peer's initial sequence number (its send ISN = our receive ISN), kept
    /// so the group manager can seed its receive-dedup baseline to `dec(peer_isn)`.
    peer_isn: Number,
    /// Negotiated handshake version: `4` for HSv4 post-handshake feature
    /// exchange, or `0`/`5` for HSv5.
    hs_version: u8,
    /// Whether this side sends HSREQ first during HSv4 feature exchange.
    is_initiator: bool,
    /// Whether the HSv4 feature exchange completed. Diagnostic state only;
    /// not used to control packet processing.
    hs_ext_done: bool,
    /// Minimum required peer SRT version (`GetOption(MinVersion)`).
    min_version: u32,
    /// Graceful-close linger (`SRTO_LINGER`); get/set round-trips here, the io
    /// edge owns the actual drain deadline.
    linger: Duration,
    /// Whether any send-buffer entry carries a per-message TTL; gates the
    /// per-tick TTL-expiry scan so plain transfers skip it entirely.
    has_msg_ttl: bool,
    /// Stored send-blocking option (`SRTO_SNDSYN`). Blocking is handled by the
    /// I/O layer; this value has no protocol effect.
    snd_syn: bool,
    /// Stored read-blocking option (`SRTO_RCVSYN`); see
    /// [`snd_syn`](Self::snd_syn).
    rcv_syn: bool,
    /// Stored send-timeout option (`SRTO_SNDTIMEO`); no protocol effect.
    snd_timeout: Duration,
    /// Stored receive-timeout option (`SRTO_RCVTIMEO`); see
    /// [`snd_timeout`](Self::snd_timeout).
    rcv_timeout: Duration,

    /// Circular-buffer send-rate estimator.
    snd_rate: SndRateEstimator,
    /// Smoothed buffer-occupancy values.
    buf_stats: BufferStatsState,
    /// When the send buffer became nonempty; `None` while idle.
    snd_busy_since: Option<Timestamp>,
    /// Accumulated time spent sending, in microseconds.
    snd_duration_us: i64,
    /// First observed clock reading, the origin for `duration_us` (sans-io has
    /// no construction-time clock; seeded by `seed_tsbpd_base`).
    start_time: Timestamp,
    /// Baseline for explicit interval statistics.
    last_snapshot: Stats,
    /// Separate baseline for the periodic `poll_stats` callback, so on-demand
    /// `stats(clear)` and the callback do not fight over one snapshot.
    last_stats_snapshot: Stats,
    /// Periodic statistics cadence; `None` disables it. The callback itself
    /// lives in the I/O layer.
    stats_interval: Option<Microseconds>,
    /// Last time `poll_stats` fired (lazily seeded on the first poll).
    last_stats_fire: Option<Timestamp>,
}

impl Connection {
    /// Creates a connection from `cfg`.
    pub fn new(cfg: ConnConfig) -> Connection {
        ::log::debug!(
            "creating connection: socket_id={} peer_socket_id={} encrypted={} fec={}",
            cfg.socket_id,
            cfg.peer_socket_id,
            cfg.crypto.is_some(),
            !cfg.packet_filter.is_empty(),
        );
        // An explicit maximum bandwidth takes priority over input-rate estimation.
        // Otherwise account for configured overhead or let automatic sampling pace.
        let effective_bw = if cfg.max_bw > 0 {
            cfg.max_bw
        } else if cfg.input_bw > 0 {
            cfg.input_bw * (100 + cfg.overhead_bw as i64) / 100
        } else {
            0
        };
        let send_cc: Box<dyn Controller + Send> = match cfg.congestion {
            CongestionType::Live => Box::new(LiveCC::new(effective_bw, cfg.payload_size)),
            CongestionType::File => Box::new(FileCC::new(
                effective_bw,
                cfg.payload_size,
                cfg.fc,
                cfg.send_isn.value(),
            )),
        };

        let tsbpd_enabled = cfg.congestion != CongestionType::File;
        // A zero live-mode delay defaults to 120 ms to preserve a jitter buffer.
        let tsbpd_delay = if tsbpd_enabled && cfg.tsbpd_delay.0 <= 0 {
            Microseconds(120 * Microseconds::MILLISECOND.0)
        } else {
            cfg.tsbpd_delay
        };
        let tsbpd_timer = if tsbpd_enabled {
            // The wrap-aware time base is seeded from the peer's handshake clock
            // on the first observed `now` (see `seed_tsbpd_base`); a zero base
            // suffices until then for relative delivery scheduling.
            let mut t = Timer::new(tsbpd_delay, Timestamp(0));
            if !cfg.drift_tracer {
                t.set_drift_enabled(false);
            }
            Some(t)
        } else {
            None
        };

        // The receive buffer must hold a full flow-control window: live-mode
        // packets wait there until their delivery time. Smaller capacity throttles
        // the sender before the negotiated window is filled.
        let recv_capacity = cfg.recv_buf_size.max(cfg.fc.max(0) as usize);
        let mut recv_buf = crate::buffer::RecvBuffer::new(recv_capacity, cfg.recv_isn);
        recv_buf.set_message_api(cfg.message_api);

        // Build the FEC sender/receiver pair from the negotiated filter config.
        let (fec_sender, fec_receiver, fec_arq_level) =
            match crate::filter::Config::parse(&cfg.packet_filter) {
                Ok(fcfg) if !cfg.packet_filter.is_empty() => (
                    Some(crate::filter::FecSender::new(
                        fcfg,
                        cfg.payload_size,
                        cfg.send_isn.value(),
                    )),
                    Some(crate::filter::FecReceiver::new(
                        fcfg,
                        cfg.payload_size,
                        cfg.recv_isn.value(),
                    )),
                    fcfg.arq,
                ),
                _ => (None, None, crate::filter::ArqLevel::OnReq),
            };

        // Enable the legacy GCM nonce format for peers through SRT v1.5.3.
        // A version of zero denotes an HSv4 peer with no negotiated version.
        let mut crypto_ctx = cfg.crypto;
        if let Some(ctx) = &mut crypto_ctx
            && ctx.mode() == CipherMode::Gcm
            && cfg.peer_srt_version > 0
            && cfg.peer_srt_version <= 0x01_05_03
        {
            ctx.set_gcm_153(true);
        }
        // Installed keys are secured after an HSv5 handshake. HSv4 initiators
        // announce their keys afterward and remain SECURING until KMRSP arrives.
        let hsv4_initiator_crypto =
            cfg.hs_version == 4 && cfg.is_initiator && crypto_ctx.is_some();
        let km_confirmed = crypto_ctx.is_some() && !hsv4_initiator_crypto;
        let (snd_km_state, rcv_km_state) = if hsv4_initiator_crypto {
            (KmState::Securing, KmState::Unsecured)
        } else if crypto_ctx.is_some() {
            (KmState::Secured, KmState::Secured)
        } else {
            (KmState::Unsecured, KmState::Unsecured)
        };

        // Live-mode late-drop threshold: max(peerDelay + sndDropDelay, 1s) + 20ms.
        // Use the peer's buffering delay, not ours. A delay of -1 disables drops.
        let send_drop_thresh = if tsbpd_enabled && cfg.snd_drop_delay >= 0 {
            let peer_delay = if cfg.peer_tsbpd_delay.0 > 0 {
                cfg.peer_tsbpd_delay.0
            } else {
                tsbpd_delay.0
            };
            let extra = cfg.snd_drop_delay as i64 * Microseconds::MILLISECOND.0;
            let base = (peer_delay + extra).max(Microseconds::SECOND.0);
            Microseconds(base + 20 * Microseconds::MILLISECOND.0)
        } else {
            Microseconds(0)
        };
        let min_nak_interval = send_cc.min_nak_interval();
        let periodic_nak = tsbpd_enabled && cfg.nak_report;

        let rexmit_shaper =
            (cfg.max_rexmit_bw > 0).then(|| RexmitTokenBucket::new(cfg.max_rexmit_bw));

        // Automatic pacing samples application writes only in live mode with
        // neither an explicit bandwidth limit nor input rate.
        let input_rate_auto_capable = tsbpd_enabled && cfg.max_bw <= 0;
        let input_rate_enabled = input_rate_auto_capable && cfg.input_bw <= 0;
        // Start the adaptive reorder tolerance at its configured ceiling so the
        // first observed gap can also be deferred.
        let max_reorder_tolerance = cfg.loss_max_ttl.max(0);

        Connection {
            socket_id: cfg.socket_id,
            remote_addr: cfg.remote_addr,
            peer_socket_id: cfg.peer_socket_id,
            payload_size: cfg.payload_size.max(1),
            snd_ts_base: cfg.snd_ts_base,
            message_api: cfg.message_api,
            tsbpd_enabled,
            peer_srt_version: cfg.peer_srt_version,
            peer_start_time: cfg.peer_start_time,
            tsbpd_base_seeded: false,
            send_buf: crate::buffer::SendBuffer::new(cfg.send_buf_size, cfg.send_isn),
            send_cc,
            fc: cfg.fc,
            flow_window_size: 0,
            message_number: 0,

            msg_in_order: tsbpd_enabled,
            next_send_time: None,
            rtt: 0,
            rtt_var: 0,
            smooth_bw: 0,
            smooth_delivery: 0,
            recv_buf,
            tsbpd_timer,
            crypto_ctx,
            active_key: cfg.active_key,
            km_confirmed,
            snd_km_state,
            rcv_km_state,
            passphrase: cfg.passphrase,
            km_refresh_rate: cfg.km_refresh_rate,
            km_pre_announce: cfg.km_pre_announce,
            km_packet_count: 0,
            km_announced: false,
            km_pending_confirmed: false,
            km_retry_count: 0,
            km_last_send_time: None,
            km_decommission: false,
            km_switch_count: 0,
            km_old_key_boundary: None,
            fec_sender,
            fec_receiver,
            fec_arq_level,
            fec_queue: VecDeque::new(),
            peer_nak_report: cfg.peer_nak_report,
            periodic_nak,
            retransmit_algo: cfg.retransmit_algo,
            snd_loss_count: 0,
            send_drop_thresh,
            min_nak_interval,
            peer_idle_timeout: cfg.peer_idle_timeout,
            rexmit_shaper,
            max_reorder_tolerance,
            reorder_tolerance: max_reorder_tolerance,
            fresh_loss: VecDeque::new(),
            consec_ordered_delivery: 0,
            consec_early_delivery: 0,
            max_recv_seq: Number::new(0),
            max_recv_seq_init: false,
            reorder_distance: 0,
            last_full_ack: None,
            last_nak_time: None,
            last_sent_time: None,
            last_recv_time: None,
            exp_count: 1,
            rexmit_count: 1,
            next_tick: None,
            ack_seq_no: 0,
            // Seed ACK suppression at the receive ISN to avoid sending a redundant
            // startup ACK when the ISN is nonzero.
            rcv_last_ack_ack: cfg.recv_isn.value(),
            rcv_pkt_count: 0,
            light_ack_count: 1,
            buffer_was_full: false,
            ack_send_slots: [(0, Timestamp(0), 0); ACK_TIME_SLOTS as usize],
            last_ackack_time: None,
            last_ackack_seq: 0,
            input_rate_enabled,
            input_rate_auto_capable,
            input_rate_period: INPUT_RATE_FAST_US,
            input_rate_overhead: cfg.overhead_bw,
            input_rate_min_bw: cfg.min_input_bw,
            input_rate_start: None,
            input_rate_pkts: 0,
            input_rate_bytes: 0,
            input_rate_bps: 0,
            stats: Counters::default(),
            ctrl_queue: VecDeque::new(),
            rexmit_queue: VecDeque::new(),
            data_queue: VecDeque::new(),
            events: VecDeque::new(),
            error: None,
            shutdown_sent: false,
            last_ack_recv: None,
            peer_health: true,
            peer_error_code: 0,
            congestion_type: cfg.congestion,
            tsbpd_delay,
            peer_tsbpd_delay: cfg.peer_tsbpd_delay,
            snd_drop_delay: cfg.snd_drop_delay,
            drift_tracer: cfg.drift_tracer,
            packet_filter: cfg.packet_filter,
            is_server: cfg.is_server,
            enforced_encryption: cfg.enforced_encryption,
            group_connect: cfg.group_connect,
            group_id: cfg.group_id,
            peer_group_id: cfg.peer_group_id,
            group_type: cfg.group_type,
            group_weight: cfg.group_weight,
            peer_isn: cfg.recv_isn,
            hs_version: cfg.hs_version,
            is_initiator: cfg.is_initiator,
            hs_ext_done: false,
            min_version: cfg.min_version,
            linger: cfg.linger,
            has_msg_ttl: false,
            snd_syn: true,
            rcv_syn: true,
            snd_timeout: Duration::ZERO,
            rcv_timeout: Duration::ZERO,
            snd_rate: SndRateEstimator::default(),
            buf_stats: BufferStatsState::default(),
            snd_busy_since: None,
            snd_duration_us: 0,
            start_time: Timestamp(0),
            last_snapshot: Stats::default(),
            last_stats_snapshot: Stats::default(),
            stats_interval: None,
            last_stats_fire: None,
        }
    }

    /// Submits application data for sending. Fragments it across packets,
    /// reserves flow-control space, and queues the packets for transmission.
    ///
    /// Returns the number of bytes accepted, or [`Error::WouldBlock`] when there
    /// is not enough flow-control / buffer space for the whole message (the
    /// caller should retry after a [`Event::Writable`]).
    pub fn write(&mut self, now: Timestamp, data: &[u8]) -> Result<usize, Error> {
        let order = self.msg_in_order;
        self.write_inner(now, data, None, 0, order)
    }

    /// Submits application data with a source timestamp, send-buffer TTL, and
    /// ordering flag from [`MsgCtrl`](crate::msgctrl::MsgCtrl).
    ///
    /// Overrides apply only to this write. For live streams, use
    /// [`MsgCtrl::live`](crate::msgctrl::MsgCtrl::live) to retain the usual
    /// in-order delivery requirement.
    pub fn write_msg_ctrl(
        &mut self,
        now: Timestamp,
        data: &[u8],
        mc: &crate::msgctrl::MsgCtrl,
    ) -> Result<usize, Error> {
        // Explicit source times wrap to 32 bits without subtracting `snd_ts_base`.
        // A wrapped value of zero is treated as unset.
        let src_ts = mc.src_time.map(|t| (t.0 as u64 & 0xFFFF_FFFF) as u32);
        let ttl_ns = mc.msg_ttl.as_nanos() as i64;
        self.write_inner(now, data, src_ts, ttl_ns, mc.in_order)
    }

    /// The shared send path. `src_ts` overrides the wire timestamp (raw, no
    /// `snd_ts_base` subtraction; `None` or `Some(0)` ⇒ the default
    /// `now - snd_ts_base`). `ttl_ns > 0` tags the buffered entries with a
    /// per-message TTL. `order` sets each packet's in-order flag.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(socket_id = self.socket_id, bytes = data.len(), timestamp_us = now.0)
        )
    )]
    fn write_inner(
        &mut self,
        now: Timestamp,
        data: &[u8],
        src_ts: Option<u32>,
        ttl_ns: i64,
        order: bool,
    ) -> Result<usize, Error> {
        // Report a peer processing error to exactly one write, then let the
        // application retry or close the connection.
        if !self.peer_health {
            self.peer_health = true;
            return Err(Error::PeerError);
        }

        // Validate API compatibility per the CC algorithm.
        self.send_cc
            .check_trans_args(self.message_api, data.len(), true)?;

        // Live/TSBPD mode rejects multi-packet messages.
        if self.tsbpd_enabled && data.len() > self.payload_size {
            return Err(Error::PayloadTooLarge {
                size: data.len(),
                max: self.payload_size,
            });
        }

        let num_pkts = data.len().div_ceil(self.payload_size).max(1);

        // Reserve flow-control and buffer space for the entire message.
        if self.flight_size() + num_pkts > self.max_flight() {
            return Err(Error::WouldBlock);
        }
        if self.send_buf.available() < num_pkts {
            return Err(Error::WouldBlock);
        }

        let msg_no = self.next_message_number();
        // A wrapped source time of zero falls back to the connection timestamp.
        let ts = match src_ts {
            Some(t) if t != 0 => t,
            _ => now.srt_timestamp().wrapping_sub(self.snd_ts_base),
        };

        for i in 0..num_pkts {
            let start = i * self.payload_size;
            let end = (start + self.payload_size).min(data.len());
            let chunk = Bytes::copy_from_slice(&data[start..end]);

            let position = if num_pkts == 1 {
                PacketPosition::Single
            } else if i == 0 {
                PacketPosition::First
            } else if i == num_pkts - 1 {
                PacketPosition::Last
            } else {
                PacketPosition::Middle
            };

            let seq_no = self.send_buf.next_seq();
            let mut pkt = Packet::new_data(
                self.remote_addr,
                seq_no.value(),
                ts,
                self.peer_socket_id,
                chunk,
            );
            if let HeaderBody::Data(d) = &mut pkt.header.body {
                d.message_number = msg_no;
                d.position = position;
                d.order = order;
                // Stamp the key slot before buffering so retransmit clones carry
                // the right slot; payloads are encrypted at transmit time.
                if self.crypto_ctx.is_some() {
                    d.encryption = self.active_key;
                }
            }

            // Store for retransmission, then queue a clone for first transmit.
            self.send_buf.push(pkt.clone(), now);
            self.data_queue.push_back(pkt);

            // Sample input at application-write cadence. Sampling paced output would
            // feed the controller's own rate back into its input estimate.
            self.update_input_rate(now, 1, (end - start) as i64);
        }

        // Tag every fragment so the periodic expiry scan can remove the whole message.
        if ttl_ns > 0 {
            if num_pkts == 1 {
                self.send_buf.set_msg_ttl(ttl_ns);
            } else {
                self.send_buf.set_msg_ttl_batch(ttl_ns, num_pkts);
            }
            self.has_msg_ttl = true;
        }

        // Start a busy interval; full ACKs accrue its duration until the buffer drains.
        if self.snd_busy_since.is_none() {
            self.snd_busy_since = Some(now);
        }

        ::log::trace!(
            "queued message: socket_id={} bytes={} packets={}",
            self.socket_id,
            data.len(),
            num_pkts,
        );
        Ok(data.len())
    }

    /// Samples submitted bytes and updates automatic pacing when the sampling
    /// window elapses. Inactive when an explicit input rate is configured.
    fn update_input_rate(&mut self, now: Timestamp, pkts: i64, bytes: i64) {
        if !self.input_rate_enabled {
            return;
        }
        // The first call only seeds the window start (no accumulation).
        let Some(start) = self.input_rate_start else {
            self.input_rate_start = Some(now);
            return;
        };

        self.input_rate_pkts += pkts;
        self.input_rate_bytes += bytes;

        // During fast-start, update early once enough packets have accrued.
        let early_update = self.input_rate_period < INPUT_RATE_RUNNING_US
            && self.input_rate_pkts > INPUT_RATE_MAX_PACKETS;
        let period_us = now.sub(start).0;
        if !early_update && period_us <= self.input_rate_period {
            return;
        }

        // Rate is wire-inclusive (payload + per-packet header overhead).
        let total_bytes =
            self.input_rate_bytes + self.input_rate_pkts * INPUT_RATE_HEADER;
        if period_us > 0 {
            self.input_rate_bps = total_bytes * 1_000_000 / period_us;
        }

        self.input_rate_pkts = 0;
        self.input_rate_bytes = 0;
        self.input_rate_start = Some(now);
        // Switch from the 500 ms fast-start window to the 1 s running window.
        self.input_rate_period = INPUT_RATE_RUNNING_US;
    }

    /// Applies the sampled input rate, minimum bandwidth, and overhead to live
    /// pacing when no explicit maximum bandwidth is set.
    fn update_auto_input_bw(&mut self) {
        if !self.input_rate_enabled {
            return;
        }
        let mut input_bw = self.input_rate_bps;
        if input_bw <= 0 {
            return; // keep the previously set maximum when the rate falls to 0
        }
        if self.input_rate_min_bw > 0 && input_bw < self.input_rate_min_bw {
            input_bw = self.input_rate_min_bw;
        }
        input_bw = input_bw * (100 + self.input_rate_overhead as i64) / 100;
        self.send_cc.update_bandwidth(0, input_bw);
    }

    /// Returns the next packet to transmit, or `None` if nothing is ready.
    ///
    /// Control packets (ACKACK, …) are returned immediately; data packets are
    /// paced by the congestion controller — when the next data packet is not yet
    /// due, this returns `None` and [`poll_timeout`](Self::poll_timeout) reports
    /// when to try again.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(socket_id = self.socket_id, timestamp_us = now.0)
        )
    )]
    pub fn poll_transmit(&mut self, now: Timestamp) -> Option<Packet> {
        if let Some(p) = self.ctrl_queue.pop_front() {
            return Some(p);
        }
        // Retransmissions bypass pacing (sent as soon as the NAK is processed).
        // Skip any whose buffer entry was cleared (TTL/too-late drop or ACK)
        // after the NAK enqueued the clone — a DROPREQ already told the receiver
        // to skip them, so re-sending would resurrect dropped data.
        while let Some(seq) = self.rexmit_queue.front().map(crate::buffer::pkt_seq) {
            if self.send_buf.contains(seq) {
                let p = self.rexmit_queue.pop_front().expect("front present");
                self.stats.retrans_packets += 1;
                self.stats.retrans_bytes += p.data.len() as u64;
                ::log::trace!(
                    "retransmitting packet: socket_id={} sequence={} bytes={}",
                    self.socket_id,
                    seq.value(),
                    p.data.len(),
                );
                return Some(p);
            }
            self.rexmit_queue.pop_front();
        }
        // FEC control packets follow the data that generated them.
        if let Some(p) = self.fec_queue.pop_front() {
            return Some(p);
        }

        // Discard any leading first-transmit clones whose buffer entry was
        // cleared while they waited behind the pacing gate (same DROPREQ
        // contract as the retransmit path above). Done before the pacing gate so
        // a dropped packet does not consume a pacing slot.
        while let Some(seq) = self.data_queue.front().map(crate::buffer::pkt_seq) {
            if self.send_buf.contains(seq) {
                break;
            }
            self.data_queue.pop_front();
        }

        if self.data_queue.is_empty() {
            return None;
        }
        // Pacing gate.
        if let Some(t) = self.next_send_time
            && now.before(t)
        {
            return None;
        }

        let mut pkt = self.data_queue.pop_front()?;
        let seq_no = crate::buffer::pkt_seq(&pkt);
        // Count plaintext bytes for pacing; GCM adds an authentication tag on the wire.
        let data_len = pkt.data.len();
        // Encryption failure must discard the packet without exposing its plaintext.
        if !self.encrypt_outgoing(&mut pkt) {
            return None;
        }
        self.send_cc.on_packet_sent(seq_no.value(), data_len);
        self.stats.sent_packets += 1;
        self.stats.sent_bytes += data_len as u64;
        ::log::trace!(
            "transmitting packet: socket_id={} sequence={} bytes={}",
            self.socket_id,
            seq_no.value(),
            data_len,
        );
        // Estimate source rate from fresh packets, excluding retransmissions.
        self.snd_rate.record(1, data_len as i64);

        self.last_sent_time = Some(now);

        // Feed the (encrypted) packet into the FEC groups and emit any FEC
        // control packets it completes.
        if self.fec_sender.is_some() {
            self.feed_fec(&pkt);
        }

        // Advance key rotation only for fresh data. Retransmissions and control
        // packets must not advance its packet counter.
        if self.crypto_ctx.is_some() && self.km_refresh_rate > 0 {
            self.check_key_rotation(now);
        }

        // Schedule the next data packet. A probe packet is sent back-to-back
        // with its pair (next is immediately due); otherwise advance by one
        // pacing interval.
        if self.send_cc.is_probe_packet() {
            self.next_send_time = Some(now);
        } else {
            let interval = self.send_cc.packet_interval();
            // Catch-up pacing: advance from the previously *scheduled* time, not
            // from `now`. Because a single driver wakeup re-reads `now` only
            // once, scheduling relative to `now` would release at most one
            // packet per wakeup — capping throughput at the wakeup frequency
            // rather than the configured rate. Advancing from the prior schedule
            // lets one wakeup drain the whole backlog the pacer accrued while it
            // was asleep. The floor bounds how far behind real time the schedule
            // may fall, so a stall cannot unleash an unbounded burst on release.
            let prev = self.next_send_time.unwrap_or(now);
            let scheduled = prev.add(interval);
            let floor = Timestamp(now.0 - MAX_PACING_LAG.0);
            self.next_send_time = Some(if scheduled.before(floor) {
                floor
            } else {
                scheduled
            });
        }

        Some(pkt)
    }

    /// Returns the next application-level [`Event`], or `None`.
    pub fn poll_event(&mut self) -> Option<Event> {
        self.events.pop_front()
    }

    /// Returns the next time [`handle_timeout`](Self::handle_timeout) should be
    /// called — currently the pacing deadline for a queued-but-not-yet-due data
    /// packet.
    pub fn poll_timeout(&self) -> Option<Timestamp> {
        let pacing = if self.data_queue.is_empty() {
            None
        } else {
            self.next_send_time
        };
        match (pacing, self.next_tick) {
            (Some(a), Some(b)) => Some(if a.before(b) { a } else { b }),
            (a, b) => a.or(b),
        }
    }

    /// Drives all periodic events: full/lite ACK, periodic NAK, keepalive, the
    /// EXP (peer-inactivity) and RTO timers, and sender/receiver too-late drop.
    /// The runtime calls this on each SYN-interval (10 ms) tick.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(socket_id = self.socket_id, timestamp_us = now.0)
        )
    )]
    pub fn handle_timeout(&mut self, now: Timestamp) {
        self.next_tick = Some(now.add(SYN_INTERVAL));
        self.seed_tsbpd_base(now);

        self.send_full_ack(now);

        // Periodic NAK (live mode; suppressed when FEC handles recovery).
        if self.periodic_nak
            && self
                .last_nak_time
                .is_none_or(|t| now.sub(t) >= self.nak_interval())
            && (self.fec_receiver.is_none()
                || self.fec_arq_level == crate::filter::ArqLevel::Always)
        {
            self.send_periodic_nak(now);
            self.last_nak_time = Some(now);
        }

        // Keepalive after a period of send inactivity.
        if self
            .last_sent_time
            .is_none_or(|t| now.sub(t) >= KEEPALIVE_PERIOD)
        {
            self.send_keep_alive(now);
            self.last_sent_time = Some(now);
        }

        self.check_exp_timeout(now);
        self.check_rto(now);

        // Update pacing even when ACK/NAK feedback is sparse.
        self.update_auto_input_bw();

        // Use periodic time for telemetry, not the transmit pacing schedule.
        self.update_buffer_iir(now);
        self.snd_rate.rotate_lazy(now);

        // Expire message TTLs on periodic time in both live and file modes.
        // Transmit polling advances on a pacing schedule, not elapsed time.
        if self.has_msg_ttl {
            self.drop_expired_msg_ttl(now);
        }

        if self.tsbpd_enabled {
            self.check_send_drop(now);
            if let Some(timer) = self.tsbpd_timer.clone() {
                let df = move |t: u32| timer.delivery_time(t);
                let dropped = self.recv_buf.drop_too_late(now, &df);
                self.account_recv_drop(dropped);
            }
        }
    }

    /// Processes one inbound packet.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(
                socket_id = self.socket_id,
                timestamp_us = now.0,
                bytes = pkt.data.len(),
                control = pkt.header.control().is_some()
            )
        )
    )]
    pub fn handle_packet(&mut self, now: Timestamp, pkt: Packet) {
        // Any inbound packet counts as peer activity (resets the EXP timer).
        self.last_recv_time = Some(now);
        self.exp_count = 1;
        self.seed_tsbpd_base(now);

        match pkt.header.control() {
            Some(ctrl) => match ctrl.control_type {
                CtrlType::ACK => self.handle_ack(now, &pkt),
                CtrlType::NAK => self.handle_nak(now, &pkt),
                CtrlType::ACKACK => self.handle_ackack(now, &pkt),
                CtrlType::DROPREQ => self.handle_drop_req(&pkt),
                CtrlType::SHUTDOWN => self.handle_shutdown(),
                CtrlType::KEEPALIVE => {
                    // Keepalive timestamps advance wrap and drift estimation while
                    // application data is paused.
                    if let Some(t) = &mut self.tsbpd_timer {
                        t.update_wrap(pkt.header.timestamp);
                        t.on_ack(pkt.header.timestamp, now, None);
                    }
                }

                CtrlType::USER => match ctrl.sub_type {
                    SubType::HSREQ => self.handle_hsreq(now, &pkt),
                    SubType::HSRSP => self.handle_hsrsp(&pkt),
                    SubType::KMREQ => self.handle_km_request(now, &pkt),
                    SubType::KMRSP => self.handle_km_response(&pkt),
                    _ => {}
                },
                // Surface the peer error once, on the next application write.
                CtrlType::PEER_ERROR => {
                    self.peer_error_code = ctrl.type_specific;
                    self.peer_health = false;
                }

                _ => {}
            },
            None => self.handle_data_packet(now, pkt),
        }
    }

    /// Reads the next ready application message, or `None` if nothing is
    /// available yet. In live (TSBPD) mode this honours delivery timing and
    /// drops too-late packets; in message mode it returns a full reassembled
    /// message; in stream mode it returns the next packet's payload.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(socket_id = self.socket_id, timestamp_us = now.0)
        )
    )]
    pub fn read(&mut self, now: Timestamp) -> Option<Vec<u8>> {
        if let Some(timer) = self.tsbpd_timer.clone() {
            let df = move |ts: u32| timer.delivery_time(ts);
            // Skip packets whose delivery deadline has already passed.
            let dropped = self.recv_buf.drop_too_late(now, &df);
            self.account_recv_drop(dropped);
            return self.recv_buf.read_tsbpd(now, &df).map(|p| p.data.to_vec());
        }
        if self.message_api {
            self.recv_buf.read_message().map(|pkts| {
                let mut out = Vec::new();
                for p in pkts {
                    out.extend_from_slice(&p.data);
                }
                out
            })
        } else {
            self.recv_buf.read_next().map(|p| p.data.to_vec())
        }
    }

    /// Reads a ready message with its [`MsgCtrlRead`] metadata.
    /// For a reassembled message, `pkt_seq` is the last fragment's sequence;
    /// boundary and message number come from the first fragment.
    ///
    /// [`MsgCtrlRead`]: crate::msgctrl::MsgCtrlRead
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(socket_id = self.socket_id, timestamp_us = now.0)
        )
    )]
    pub fn read_ctrl(
        &mut self,
        now: Timestamp,
    ) -> Option<(Vec<u8>, crate::msgctrl::MsgCtrlRead)> {
        use crate::buffer::{pkt_message_number, pkt_position, pkt_seq};
        use crate::msgctrl::{MsgCtrlRead, boundary_from_position};

        let meta = |p: &Packet| MsgCtrlRead {
            boundary: boundary_from_position(pkt_position(p)),
            pkt_seq: pkt_seq(p).value(),
            msg_no: pkt_message_number(p),
        };

        if let Some(timer) = self.tsbpd_timer.clone() {
            let df = move |ts: u32| timer.delivery_time(ts);
            let dropped = self.recv_buf.drop_too_late(now, &df);
            self.account_recv_drop(dropped);
            return self
                .recv_buf
                .read_tsbpd(now, &df)
                .map(|p| (p.data.to_vec(), meta(&p)));
        }
        if self.message_api {
            self.recv_buf.read_message().map(|pkts| {
                // Use the last fragment's sequence for group deduplication, but take the
                // message number and boundary from the first fragment.
                let first = pkts.first();
                let ctrl = MsgCtrlRead {
                    boundary: first
                        .map(|p| boundary_from_position(pkt_position(p)))
                        .unwrap_or_default(),
                    pkt_seq: pkts.last().map(|p| pkt_seq(p).value()).unwrap_or_default(),
                    msg_no: first.map(pkt_message_number).unwrap_or_default(),
                };
                let mut out = Vec::new();
                for p in &pkts {
                    out.extend_from_slice(&p.data);
                }
                (out, ctrl)
            })
        } else {
            self.recv_buf
                .read_next()
                .map(|p| (p.data.to_vec(), meta(&p)))
        }
    }

    /// The next expected receive sequence number (the ACK number).
    pub fn recv_ack_seq(&self) -> Number {
        self.recv_buf.ack_sequence()
    }

    /// Takes the terminal error, if the connection has failed.
    pub fn take_error(&mut self) -> Option<Error> {
        self.error.take()
    }

    /// The next sequence number that would be sent (for group synchronization).
    pub fn sched_seq_no(&self) -> Number {
        self.send_buf.next_seq()
    }

    /// Aligns the next send sequence with the group's shared sequence space.
    /// Returns `false` if that would move a nonempty send window backward.
    pub fn override_snd_seq(&mut self, seq: Number) -> bool {
        self.send_buf.override_next_seq(seq)
    }

    /// The oldest unacknowledged send sequence. Group replay buffers prune below
    /// the furthest acknowledged boundary across their members.
    pub fn send_acked_seq(&self) -> Number {
        self.send_buf.start_seq()
    }

    /// Resets the receive sequence and clears buffered data, ACKs, and loss state.
    /// Used to align an idle backup receiver with the active link.
    pub fn reset_recv_state(&mut self, new_seq: Number) {
        // Drops all buffered packets and sets start == max == new_seq, so
        // `recv_ack_seq()` reports new_seq and the loss list computes empty.
        self.recv_buf.set_initial_rcv_seq(new_seq);
        // Suppress a redundant ACK at the new receive base.
        self.rcv_last_ack_ack = new_seq.value();
        // Clear persistent reorder state the buffer reset does not touch, so a
        // stale fresh-loss gap from the old sequence space cannot expire into a
        // NAK for a nonsensical sequence (defensive; the caller guards on an
        // empty, idle receive buffer, but this keeps the reset self-consistent).
        self.fresh_loss.clear();
        self.max_recv_seq_init = false;
        self.reorder_distance = 0;
        self.consec_ordered_delivery = 0;
    }

    /// The sampled input rate in bytes/sec, used to seed a newly active backup
    /// link. This is the measured rate, not the congestion-control bandwidth cap.
    pub fn rate_estimate(&self) -> i64 {
        self.input_rate_bps
    }

    /// Seeds the input-rate estimate (bytes/sec) and immediately feeds it through
    /// the auto-input pacing path, so a freshly activated standby paces from the
    /// transferred rate instead of cold. Routed through the input-rate sampler
    /// (NOT `set_max_bandwidth`, which the next auto-sample tick would clobber);
    /// the sampler stays enabled and continues tracking.
    pub fn set_rate_estimate(&mut self, rate_bps: i64) {
        if rate_bps <= 0 {
            return;
        }
        self.input_rate_bps = rate_bps;
        self.update_auto_input_bw();
    }

    /// The peer's initial sequence number (its send ISN). The group seeds its
    /// receive-dedup baseline to `dec(peer_isn)` on the first connected member.
    pub fn peer_isn(&self) -> Number {
        self.peer_isn
    }

    /// This connection's group id (0 = not a member of a bonded group).
    pub fn group_id(&self) -> u32 {
        self.group_id
    }

    /// The peer's group id (0 = peer not group-aware). Non-zero means the peer
    /// negotiated the group handshake extension and shares the group's sequence
    /// space, so overriding this link's send sequence is safe.
    pub fn peer_group_id(&self) -> u32 {
        self.peer_group_id
    }

    /// The group type (1 = broadcast, 2 = backup; 0 = none).
    pub fn group_type(&self) -> u8 {
        self.group_type
    }

    /// This member's group activation weight.
    pub fn group_weight(&self) -> u16 {
        self.group_weight
    }

    /// The bundled immutable group-bonding fields, read once when the group
    /// manager registers this connection as a member.
    pub fn group_conn_info(&self) -> GroupConnInfo {
        GroupConnInfo {
            group_id: self.group_id,
            peer_group_id: self.peer_group_id,
            group_type: self.group_type,
            group_weight: self.group_weight,
            peer_isn: self.peer_isn,
        }
    }

    /// The number of unacknowledged packets in flight.
    pub fn flight_size(&self) -> usize {
        self.send_buf.size()
    }

    /// The smoothed round-trip time, in microseconds (0 until first measured).
    pub fn rtt(&self) -> i64 {
        self.rtt
    }

    /// Returns connection statistics at `now`.
    ///
    /// With `clear = false`, counters are lifetime totals and bitrates are zero.
    /// With `clear = true`, counters and bitrates cover the interval since the
    /// previous clear, then reset that interval's baseline.
    pub fn stats(&mut self, now: Timestamp, clear: bool) -> Stats {
        let current = self.build_total_stats(now);
        if clear {
            let interval = self.compute_interval_against(&current, &self.last_snapshot);
            self.last_snapshot = current;
            return interval;
        }
        current
    }

    /// Returns [`stats`](Self::stats) with updated buffer-occupancy and send-rate
    /// averages.
    pub fn extended_stats(&mut self, now: Timestamp, clear: bool) -> ExtendedStats {
        self.update_buffer_iir(now);
        self.snd_rate.rotate_lazy(now);
        let base = self.stats(now, clear);
        let (pps, bps) = self.snd_rate.get_rate();
        ExtendedStats {
            base,
            avg_snd_buf_pkts: self.avg_snd_buf_size(),
            avg_snd_buf_bytes: self.avg_snd_buf_bytes(),
            avg_rcv_buf_pkts: self.avg_rcv_buf_size(),
            avg_rcv_buf_bytes: self.avg_rcv_buf_bytes(),
            send_rate_pps: pps,
            send_rate_bps: bps,
        }
    }

    /// Sets the periodic statistics cadence. `None` disables it; a nonpositive
    /// interval defaults to one second. The I/O layer owns the callback.
    pub fn set_stats_interval(&mut self, interval: Option<Microseconds>) {
        match interval {
            None => {
                self.stats_interval = None;
                self.last_stats_fire = None;
            }
            Some(d) => {
                self.stats_interval = Some(if d.get() <= 0 {
                    Microseconds::SECOND
                } else {
                    d
                });
            }
        }
    }

    /// Returns interval statistics when their configured cadence elapses.
    /// The first call seeds the baseline. A separate snapshot preserves the
    /// on-demand [`stats`](Self::stats) interval.
    pub fn poll_stats(&mut self, now: Timestamp) -> Option<Stats> {
        let interval = self.stats_interval?;
        match self.last_stats_fire {
            None => {
                self.last_stats_fire = Some(now);
                None
            }
            Some(last) if now.sub(last).get() >= interval.get() => {
                let current = self.build_total_stats(now);
                let out =
                    self.compute_interval_against(&current, &self.last_stats_snapshot);
                self.last_stats_snapshot = current;
                self.last_stats_fire = Some(now);
                Some(out)
            }
            _ => None,
        }
    }

    /// Builds lifetime counters and instantaneous connection state.
    fn build_total_stats(&self, now: Timestamp) -> Stats {
        let s = &self.stats;
        const H: u64 = crate::packet::WIRE_HEADER_SIZE as u64;

        let (pkt_rate, _byte_rate) = self.send_cc.delivery_rate();

        // Unique vs retransmit breakdown.
        let sent_unique_packets = s.sent_packets.saturating_sub(s.retrans_packets);
        let sent_unique_bytes = s.sent_bytes.saturating_sub(s.retrans_bytes);
        let recv_unique_packets = s.recv_packets.saturating_sub(s.recv_retrans);
        let recv_unique_bytes = s.recv_bytes.saturating_sub(s.recv_retrans_bytes);

        // Loss rates (percent).
        let send_loss_rate = if s.sent_packets > 0 {
            s.lost_packets as f64 / s.sent_packets as f64 * 100.0
        } else {
            0.0
        };
        let recv_loss_total = s.recv_packets + s.recv_dropped;
        let recv_loss_rate = if recv_loss_total > 0 {
            s.recv_dropped as f64 / recv_loss_total as f64 * 100.0
        } else {
            0.0
        };

        // RTT factor against the negotiated latency.
        let latency_us = self.tsbpd_delay.get();
        let rtt_factor = if latency_us > 0 {
            self.rtt as f64 / latency_us as f64
        } else {
            0.0
        };

        let send_buf_size = self.send_buf.size();
        let recv_buf_size = self.recv_buf.size();

        // Age of the oldest unacked packet (ms).
        let oldest = self.send_buf.oldest_send_time();
        let ms_snd_buf = if !oldest.is_zero() {
            now.sub(oldest).get() / 1000
        } else {
            0
        };

        // Receive-buffer timespan estimate: packets at the negotiated pkt rate (ms).
        let ms_rcv_buf = if pkt_rate > 0 && recv_buf_size > 0 {
            recv_buf_size as i64 * 1000 / pkt_rate as i64
        } else {
            0
        };

        // Sender-busy duration: accumulated plus the currently pending span.
        let mut snd_duration_us = self.snd_duration_us;
        if let Some(busy_since) = self.snd_busy_since {
            snd_duration_us += now.sub(busy_since).get();
        }

        Stats {
            // Lifetime since the first observed clock reading; 0 until the start
            // time has been seeded (a stats query before any tick/packet).
            duration_us: if self.tsbpd_base_seeded {
                now.sub(self.start_time).get()
            } else {
                0
            },

            sent_packets: s.sent_packets,
            sent_bytes: s.sent_bytes,
            sent_unique_packets,
            sent_unique_bytes,
            retrans_packets: s.retrans_packets,
            retrans_bytes: s.retrans_bytes,

            recv_packets: s.recv_packets,
            recv_bytes: s.recv_bytes,
            recv_unique_packets,
            recv_unique_bytes,
            recv_retrans: s.recv_retrans,
            recv_retrans_bytes: s.recv_retrans_bytes,

            lost_packets: s.lost_packets,
            recv_loss: s.recv_loss,
            send_loss_rate,
            recv_loss_rate,

            sent_total_bytes: s.sent_bytes + s.sent_packets * H,
            recv_total_bytes: s.recv_bytes + s.recv_packets * H,
            sent_unique_total_bytes: sent_unique_bytes + sent_unique_packets * H,
            recv_unique_total_bytes: recv_unique_bytes + recv_unique_packets * H,
            recv_loss_bytes: s.recv_loss * (self.payload_size as u64 + H),
            retrans_total_bytes: s.retrans_bytes + s.retrans_packets * H,
            recv_retrans_total_bytes: s.recv_retrans_bytes + s.recv_retrans * H,
            sent_drop_total_bytes: s.sent_dropped_bytes + s.sent_dropped * H,
            recv_drop_total_bytes: s.recv_dropped_bytes + s.recv_dropped * H,
            recv_belated_total_bytes: s.recv_belated_bytes + s.recv_belated * H,
            recv_undecrypt_total_bytes: s.recv_undecrypt_bytes + s.recv_undecrypt * H,

            mbps_send_rate: 0.0,
            mbps_recv_rate: 0.0,

            rtt_us: self.rtt,
            rtt_var_us: self.rtt_var,
            rtt_factor,

            flight_size: send_buf_size,
            flow_window: self.max_flight(),
            send_buf_packets: send_buf_size,
            send_buf_available: self.send_buf.available(),
            send_buf_bytes: send_buf_size * self.payload_size,
            recv_buf_packets: recv_buf_size,
            recv_buf_available: self.recv_buf.capacity().saturating_sub(recv_buf_size),
            recv_buf_bytes: recv_buf_size * self.payload_size,

            negotiated_latency_us: latency_us,
            packet_receive_rate: pkt_rate,
            estimated_bandwidth: self.send_cc.estimated_bandwidth(),
            pkt_send_period_us: self.send_cc.packet_interval().0,
            mbps_max_bw: self.send_cc.max_bandwidth() as f64 * 8.0 / 1_000_000.0,
            ms_snd_buf,
            ms_rcv_buf,
            smooth_bw: self.smooth_bw,
            smooth_delivery: self.smooth_delivery,

            sent_acks: s.sent_acks,
            sent_naks: s.sent_naks,
            sent_ackacks: s.sent_ackacks,
            recv_acks: s.recv_acks,
            recv_naks: s.recv_naks,
            recv_ackacks: s.recv_ackacks,

            recv_dropped: s.recv_dropped,
            recv_dropped_bytes: s.recv_dropped_bytes,
            recv_belated: s.recv_belated,
            recv_belated_bytes: s.recv_belated_bytes,
            recv_undecrypt: s.recv_undecrypt,
            recv_undecrypt_bytes: s.recv_undecrypt_bytes,

            sent_dropped: s.sent_dropped,
            sent_dropped_bytes: s.sent_dropped_bytes,

            sent_km: s.sent_km,
            recv_km: s.recv_km,
            snd_km_state: self.snd_km_state,
            rcv_km_state: self.rcv_km_state,
            peer_error_code: self.peer_error_code,

            snd_duration_us,
            congestion_window: self.send_cc.congestion_window(),

            reorder_tolerance: self.reorder_tolerance,
            reorder_distance: self.reorder_distance,

            rcv_avg_belated_time_us: s.recv_belated_time_avg,

            snd_filter_extra: s.snd_filter_extra,
            rcv_filter_extra: s.rcv_filter_extra,
            rcv_filter_supply: s.rcv_filter_supply,
            rcv_filter_loss: s.rcv_filter_loss,

            negotiated_mss: self.payload_size as i32
                + crate::packet::WIRE_HEADER_SIZE as i32,
            negotiated_fc: self.fc,
            ms_snd_tsbpd_delay_us: self.peer_tsbpd_delay.get(),
            ms_rcv_tsbpd_delay_us: latency_us,

            // Any inbound packet demonstrates link responsiveness. Counting only
            // application data would mark one-way senders unstable despite their
            // ACKs and keepalives.
            us_since_last_recv: self
                .last_recv_time
                .map(|t| now.sub(t).get())
                .unwrap_or(0),
        }
    }

    /// Subtracts cumulative counters and derives bitrates from elapsed time.
    /// Instantaneous fields are copied from `current`.
    fn compute_interval_against(&self, current: &Stats, last: &Stats) -> Stats {
        // Start from current (carries every instantaneous field verbatim), then
        // overwrite the cumulative counters with their deltas.
        let mut s = current.clone();

        macro_rules! delta {
            ($($f:ident),+ $(,)?) => {
                $( s.$f = current.$f.saturating_sub(last.$f); )+
            };
        }
        delta!(
            sent_packets,
            sent_bytes,
            sent_unique_packets,
            sent_unique_bytes,
            retrans_packets,
            retrans_bytes,
            recv_packets,
            recv_bytes,
            recv_unique_packets,
            recv_unique_bytes,
            recv_retrans,
            recv_retrans_bytes,
            lost_packets,
            recv_loss,
            sent_total_bytes,
            recv_total_bytes,
            sent_unique_total_bytes,
            recv_unique_total_bytes,
            recv_loss_bytes,
            retrans_total_bytes,
            recv_retrans_total_bytes,
            sent_drop_total_bytes,
            recv_drop_total_bytes,
            recv_belated_total_bytes,
            recv_undecrypt_total_bytes,
            sent_acks,
            sent_naks,
            sent_ackacks,
            recv_acks,
            recv_naks,
            recv_ackacks,
            recv_dropped,
            recv_dropped_bytes,
            recv_belated,
            recv_belated_bytes,
            recv_undecrypt,
            recv_undecrypt_bytes,
            sent_dropped,
            sent_dropped_bytes,
            sent_km,
            recv_km,
            snd_filter_extra,
            rcv_filter_extra,
            rcv_filter_supply,
            rcv_filter_loss,
        );
        // i64 sender duration (plain delta).
        s.snd_duration_us = current.snd_duration_us - last.snd_duration_us;

        // Interval bitrates (Mbps) from the total-byte deltas over elapsed time.
        let elapsed_us = current.duration_us - last.duration_us;
        if elapsed_us > 0 {
            let sec = elapsed_us as f64 / 1_000_000.0;
            s.mbps_send_rate = current
                .sent_total_bytes
                .saturating_sub(last.sent_total_bytes)
                as f64
                * 8.0
                / 1_000_000.0
                / sec;
            s.mbps_recv_rate = current
                .recv_total_bytes
                .saturating_sub(last.recv_total_bytes)
                as f64
                * 8.0
                / 1_000_000.0
                / sec;
        }
        s
    }

    /// Updates buffer-occupancy averages at most once per 25 ms.
    ///
    /// Gaps above one second reset the average. Otherwise the sample weight is
    /// its elapsed share of a one-second window:
    /// `new = (old * (1000 - elapsed_ms) + current * elapsed_ms) / 1000`.
    fn update_buffer_iir(&mut self, now: Timestamp) {
        let snd_pkts = self.send_buf.size() as f64;
        let snd_bytes = snd_pkts * self.payload_size as f64;
        let rcv_pkts = self.recv_buf.size() as f64;
        let rcv_bytes = rcv_pkts * self.payload_size as f64;

        let bs = &mut self.buf_stats;

        // Initialize the average directly from its first sample.
        if !bs.initialized {
            bs.avg_snd_buf_pkts = snd_pkts;
            bs.avg_snd_buf_bytes = snd_bytes;
            bs.avg_rcv_buf_pkts = rcv_pkts;
            bs.avg_rcv_buf_bytes = rcv_bytes;
            bs.last_sample = now;
            bs.initialized = true;
            return;
        }

        // Accept at most one sample per 25 ms.
        // The gate does NOT advance `last_sample` (only `update` does), so the
        // elapsed time keeps accumulating until it crosses the threshold.
        let elapsed_ms = now.sub(bs.last_sample).get() / 1000;
        if elapsed_ms < 25 {
            return;
        }
        bs.last_sample = now;

        // No sampling in the last second → re-initialize the average.
        if elapsed_ms > 1000 {
            bs.avg_snd_buf_pkts = snd_pkts;
            bs.avg_snd_buf_bytes = snd_bytes;
            bs.avg_rcv_buf_pkts = rcv_pkts;
            bs.avg_rcv_buf_bytes = rcv_bytes;
            return;
        }

        // avg_iir_w<1000>: (old·(1000 − Δms) + cur·Δms) / 1000.
        let w = elapsed_ms as f64;
        let aged = 1000.0 - w;
        bs.avg_snd_buf_pkts = (bs.avg_snd_buf_pkts * aged + snd_pkts * w) / 1000.0;
        bs.avg_snd_buf_bytes = (bs.avg_snd_buf_bytes * aged + snd_bytes * w) / 1000.0;
        bs.avg_rcv_buf_pkts = (bs.avg_rcv_buf_pkts * aged + rcv_pkts * w) / 1000.0;
        bs.avg_rcv_buf_bytes = (bs.avg_rcv_buf_bytes * aged + rcv_bytes * w) / 1000.0;
    }

    fn avg_snd_buf_size(&self) -> f64 {
        if self.buf_stats.initialized {
            (self.buf_stats.avg_snd_buf_pkts * 100.0).round() / 100.0
        } else {
            self.send_buf.size() as f64
        }
    }

    fn avg_snd_buf_bytes(&self) -> f64 {
        if self.buf_stats.initialized {
            (self.buf_stats.avg_snd_buf_bytes * 100.0).round() / 100.0
        } else {
            (self.send_buf.size() * self.payload_size) as f64
        }
    }

    fn avg_rcv_buf_size(&self) -> f64 {
        if self.buf_stats.initialized {
            (self.buf_stats.avg_rcv_buf_pkts * 100.0).round() / 100.0
        } else {
            self.recv_buf.size() as f64
        }
    }

    fn avg_rcv_buf_bytes(&self) -> f64 {
        if self.buf_stats.initialized {
            (self.buf_stats.avg_rcv_buf_bytes * 100.0).round() / 100.0
        } else {
            (self.recv_buf.size() * self.payload_size) as f64
        }
    }

    /// Counts late receive drops. Dropped bytes are estimated from packet count
    /// and configured payload size, not individual packet lengths.
    fn account_recv_drop(&mut self, dropped: usize) {
        if dropped > 0 {
            ::log::trace!(
                "dropped late receive packets: socket_id={} packets={dropped}",
                self.socket_id,
            );
        }
        self.stats.recv_dropped += dropped as u64;
        self.stats.recv_dropped_bytes += dropped as u64 * self.payload_size as u64;
    }

    /// Reports irrecoverable FEC losses through ARQ and `rcv_filter_loss`.
    /// Both data and control packets can reveal losses; the FEC receiver has
    /// already applied the configured ARQ policy to this list.
    fn report_fec_loss(&mut self, now: Timestamp, loss_report: Vec<u32>) {
        if !loss_report.is_empty() {
            self.stats.rcv_filter_loss += loss_report.len() as u64;
            self.queue_nak(now, loss_report);
        }
    }

    /// Sets the in-order flag applied to subsequently written messages.
    pub fn set_msg_in_order(&mut self, in_order: bool) {
        self.msg_in_order = in_order;
    }

    // --- internals ---------------------------------------------------------

    /// Seeds time-relative state from the first injected timestamp.
    ///
    /// Align the TSBPD epoch with the peer's handshake timestamp, which may use a
    /// process-wide clock predating this connection. Seed the retransmit bucket
    /// here too so its first refill includes time elapsed before the first loss.
    /// Repeated calls have no effect.
    fn seed_tsbpd_base(&mut self, now: Timestamp) {
        if self.tsbpd_base_seeded {
            return;
        }
        self.tsbpd_base_seeded = true;
        // The first observed timestamp starts the statistics lifetime.
        self.start_time = now;
        if let Some(t) = &mut self.tsbpd_timer {
            t.set_time_base(Timestamp(now.0 - self.peer_start_time as i64));
        }
        if let Some(s) = &mut self.rexmit_shaper
            && s.last_refill.is_none()
        {
            s.last_refill = Some(now);
        }
    }

    /// The maximum number of packets allowed in flight: the minimum of the
    /// configured FC window, the receiver-advertised flow window, and the CC
    /// congestion window.
    fn max_flight(&self) -> usize {
        let mut m = self.fc.max(0) as usize;
        if self.flow_window_size > 0 {
            m = m.min(self.flow_window_size as usize);
        }
        m.min(self.send_cc.congestion_window())
    }

    /// Returns the next 26-bit message number (1..=`MAX_MESSAGE_NUMBER`, skipping 0).
    fn next_message_number(&mut self) -> u32 {
        self.message_number += 1;
        if self.message_number > MAX_MESSAGE_NUMBER {
            self.message_number = 1;
        }
        self.message_number
    }

    /// Processes an ACK: advances the send buffer, updates flow/CC state, and
    /// (for a full ACK) replies with an ACKACK.
    fn handle_ack(&mut self, now: Timestamp, pkt: &Packet) {
        self.stats.recv_acks += 1;
        let Ok(ack) = pkt.unmarshal_cif::<CifAck>() else {
            return;
        };

        // A 4-byte CIF is a Lite ACK (sequence number only).
        let is_lite = pkt.data.len() == 4;

        let ack_seq = Number::new(ack.last_ack_packet_sequence_number);
        if ack_seq.greater_than(self.send_buf.next_seq()) {
            self.fail("ACK sequence beyond send range");
            return;
        }

        let ackd = self.send_buf.ack(ack_seq);
        if ackd > 0 {
            self.last_ack_recv = Some(now);
            self.events.push_back(Event::Writable);
        }

        if is_lite {
            if ackd > 0 && self.flow_window_size > 0 {
                self.flow_window_size -= ackd as i32;
            }
            return;
        }

        // --- Full ACK ---

        // The ACK already advanced the send buffer. A fully drained buffer ends
        // the busy interval; otherwise the next interval begins now.
        if let Some(busy_since) = self.snd_busy_since {
            self.snd_duration_us += now.sub(busy_since).get();
            self.snd_busy_since = if self.send_buf.size() == 0 {
                None
            } else {
                Some(now)
            };
        }

        // Throttle ACKACKs to one per SYN interval, except repeated ACK sequence
        // numbers: those indicate a lost ACKACK and need an immediate response.
        let ack_seq_no = pkt.header.control().map_or(0, |c| c.type_specific);
        let send_ackack = self
            .last_ackack_time
            .is_none_or(|t| now.sub(t) >= SYN_INTERVAL)
            || ack_seq_no == self.last_ackack_seq;
        if send_ackack {
            let mut ackack = Packet::new_control(
                self.remote_addr,
                CtrlType::ACKACK,
                self.peer_socket_id,
                now.srt_timestamp(),
            );
            if let HeaderBody::Control(c) = &mut ackack.header.body {
                c.type_specific = ack_seq_no;
            }
            // A nonempty CIF is required for interoperability.
            ackack.set_data(Bytes::from_static(&[0, 0, 0, 0]));
            self.ctrl_queue.push_back(ackack);
            self.stats.sent_ackacks += 1;
            self.last_ackack_time = Some(now);
            self.last_ackack_seq = ack_seq_no;
        }

        // Dynamic flow window from the receiver's available buffer (0 is valid).
        self.flow_window_size = ack.available_buffer_size as i32;

        // IIR-8 smoothing of bandwidth and delivery rate (only on non-zero
        // reports; a zero report reuses the last estimate).
        let bw = smooth_iir8(&mut self.smooth_bw, ack.estimated_link_capacity);
        let dr = smooth_iir8(&mut self.smooth_delivery, ack.packets_receiving_rate);

        // Update the congestion controller with the sender-side smoothed RTT.
        self.send_cc.on_ack(
            now,
            ack.last_ack_packet_sequence_number,
            Microseconds(self.rtt),
            bw,
            dr,
        );

        self.update_auto_input_bw();
    }

    /// Sends a full or small ACK for the highest contiguous received sequence,
    /// recording its send time for RTT measurement via the matching ACKACK.
    fn send_full_ack(&mut self, now: Timestamp) {
        let mut ack_seq = self.recv_buf.ack_sequence();
        let max_seq = self.recv_buf.max_seq();
        if max_seq.less_than(ack_seq) {
            ack_seq = max_seq;
        }

        let avail = self.recv_buf.available_size(ack_seq) as u32;
        let need_full = self
            .last_full_ack
            .is_none_or(|t| now.sub(t) >= SYN_INTERVAL)
            || (self.buffer_was_full && avail > 0);

        // Suppress a redundant ACK the peer has already confirmed.
        if ack_seq.value() == self.rcv_last_ack_ack && !need_full {
            return;
        }

        self.ack_seq_no = self.ack_seq_no.wrapping_add(1);
        if self.ack_seq_no == 0 {
            self.ack_seq_no = 1; // 0 is reserved
        }
        let ack_no = self.ack_seq_no;

        let mut ack = CifAck {
            last_ack_packet_sequence_number: ack_seq.value(),
            rtt: self.rtt as u32,
            rtt_variance: self.rtt_var as u32,
            available_buffer_size: avail,
            ..CifAck::default()
        };

        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::ACK,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        if let HeaderBody::Control(c) = &mut p.header.body {
            c.type_specific = ack_no;
        }

        if need_full {
            let (delivery_pkt, delivery_bytes) = self.send_cc.delivery_rate();
            ack.packets_receiving_rate = delivery_pkt;
            ack.estimated_link_capacity = self.send_cc.estimated_bandwidth();
            ack.receiving_rate = delivery_bytes;
            // ACK layouts depend on peer version: v1.0.2 includes XMRATE (32 bytes),
            // older or unknown versions use the UDT layout (24), and v1.0.3+ uses 28.
            let data = match self.peer_srt_version {
                0x01_0002 => {
                    let xm_rate = ack
                        .estimated_link_capacity
                        .wrapping_mul(self.payload_size as u32);
                    ack.marshal_v102(xm_rate)
                }
                v if v == 0 || v < 0x01_0003 => ack.marshal_udt_base(),
                _ => ack.marshal_cif().unwrap_or_else(|_| ack.marshal_udt_base()),
            };
            p.set_data(data);
            self.last_full_ack = Some(now);
            self.rcv_pkt_count = 0;
            self.light_ack_count = 1;
        } else {
            p.set_data(ack.marshal_small());
        }

        self.ctrl_queue.push_back(p);
        self.stats.sent_acks += 1;

        let slot = (ack_no & (ACK_TIME_SLOTS - 1)) as usize;
        self.ack_send_slots[slot] = (ack_no, now, ack_seq.value());
        self.buffer_was_full = avail == 0;
    }

    /// Sends a 4-byte lite ACK (sequence number only).
    fn send_lite_ack(&mut self, now: Timestamp) {
        let ack_seq = self.recv_buf.ack_sequence();
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::ACK,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        p.set_data(Bytes::copy_from_slice(&ack_seq.value().to_be_bytes()));
        self.ctrl_queue.push_back(p);
        self.stats.sent_acks += 1;
    }

    /// Sends a NAK for every gap currently in the receive buffer.
    fn send_periodic_nak(&mut self, now: Timestamp) {
        let losses = self.recv_buf.generate_loss_list();
        if !losses.is_empty() {
            self.queue_nak(now, losses);
        }
    }

    /// Queues a single SHUTDOWN for graceful close unless the peer has already
    /// closed, timed out, or has no known socket ID.
    ///
    /// The driver drains its send buffer before calling this. [`poll_transmit`]
    /// returns the shutdown before any remaining data.
    ///
    /// [`poll_transmit`]: Self::poll_transmit
    pub fn queue_shutdown(&mut self, now: Timestamp) {
        if self.shutdown_sent || self.peer_socket_id == 0 {
            return;
        }
        if self.error.is_some() {
            // The peer is already gone (it sent SHUTDOWN, we timed out, or the
            // link broke) — signalling a clean close back is pointless and racy.
            return;
        }
        self.shutdown_sent = true;
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::SHUTDOWN,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        // Include four filler bytes for control-packet interoperability.
        p.set_data(Bytes::from_static(&[0, 0, 0, 0]));
        self.ctrl_queue.push_back(p);
    }

    /// True once every sent data packet has been acknowledged (the send buffer is
    /// empty). The io driver uses this to end a graceful-close linger as soon as
    /// all data is delivered, rather than always waiting the linger deadline.
    pub fn send_buffer_empty(&self) -> bool {
        self.send_buf.size() == 0
    }

    /// Maximum graceful-close drain time (`SRTO_LINGER`). Zero, the live-mode
    /// default, closes immediately without waiting for buffered packets.
    pub fn linger(&self) -> Duration {
        self.linger
    }

    /// Sends a keepalive control packet.
    fn send_keep_alive(&mut self, now: Timestamp) {
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::KEEPALIVE,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        p.set_data(Bytes::from_static(&[0, 0, 0, 0]));
        self.ctrl_queue.push_back(p);
    }

    /// Measures RTT from an ACKACK echoing one of our ACK sequence numbers, and
    /// feeds a drift sample to the TSBPD timer.
    fn handle_ackack(&mut self, now: Timestamp, pkt: &Packet) {
        self.stats.recv_ackacks += 1;
        let ack_no = pkt.header.control().map_or(0, |c| c.type_specific);
        let slot = (ack_no & (ACK_TIME_SLOTS - 1)) as usize;
        let (slot_seq, send_time, data_seq) = self.ack_send_slots[slot];
        if slot_seq != ack_no {
            return; // stale or duplicate
        }
        self.ack_send_slots[slot].0 = 0; // consume

        if Number::new(data_seq).greater_than(Number::new(self.rcv_last_ack_ack)) {
            self.rcv_last_ack_ack = data_seq;
        }

        let rtt = now.sub(send_time).0;
        if rtt > 0 && rtt < 10 * Microseconds::SECOND.0 {
            self.update_rtt(rtt);
        }
        if let Some(t) = &mut self.tsbpd_timer {
            t.on_ack(pkt.header.timestamp, now, Some(rtt));
        }
    }

    /// The NAK report interval: `(RTT + 4·RTTVar)` adjusted by the CC, clamped to
    /// the CC minimum.
    fn nak_interval(&self) -> Microseconds {
        let base = self.rtt + 4 * self.rtt_var;
        let adjusted = self.send_cc.update_nak_interval(base, 0, 0);
        Microseconds(adjusted.max(self.min_nak_interval.0))
    }

    /// Breaks the connection after sustained peer inactivity (the EXP timer).
    fn check_exp_timeout(&mut self, now: Timestamp) {
        let Some(last) = self.last_recv_time else {
            return; // no packet heard yet
        };
        let elapsed = now.sub(last).0;
        let exp_us = self.exp_count * (self.rtt + 4 * self.rtt_var) + SYN_INTERVAL.0;
        let min_exp = self.exp_count * MIN_EXP_INTERVAL.0;
        let exp_timeout = exp_us.max(min_exp);

        if elapsed > exp_timeout {
            if self.exp_count > MAX_EXP_COUNT && elapsed > self.peer_idle_timeout.0 {
                self.set_terminal(Error::Timeout);
                return;
            }
            self.exp_count += 1;
        }
    }

    /// The retransmission timeout: notifies the CC and blind-retransmits when no
    /// ACK has advanced for `rexmit_count · (SRTT + 4·RTTVar + 2·SYN) + SYN`.
    fn check_rto(&mut self, now: Timestamp) {
        let Some(last_ack) = self.last_ack_recv else {
            return;
        };
        let rtt_syn = self.rtt + 4 * self.rtt_var + 2 * SYN_INTERVAL.0;
        let rx = self.rexmit_count.max(1);
        let rto = rx * rtt_syn + SYN_INTERVAL.0;

        if now.sub(last_ack).0 > rto {
            ::log::debug!(
                "retransmission timeout: socket_id={} elapsed_us={} timeout_us={rto}",
                self.socket_id,
                now.sub(last_ack).0,
            );
            self.send_cc.on_timeout();
            self.last_ack_recv = Some(now);
            self.rexmit_count += 1;

            // Blind retransmit: LATEREXMIT (file, loss list empty) or
            // FASTREXMIT (live, peer sends no periodic NAK).
            let blind = if !self.tsbpd_enabled {
                self.flight_size() > 0 && self.snd_loss_count <= 0
            } else {
                !self.peer_nak_report && self.flight_size() > 0
            };
            if blind {
                self.retransmit_all_in_flight(now);
            }
        }
    }

    /// Retransmits every unacknowledged packet (blind RTO retransmit).
    fn retransmit_all_in_flight(&mut self, now: Timestamp) {
        let mut pkts = self.send_buf.get_all_unacked();
        // Drop a packet when the retransmit-bandwidth limiter is dry (it will be
        // re-sent on a later RTO) or when (re-)encryption fails rather than
        // emitting it in the clear under an encrypted header.
        pkts.retain_mut(|rp| {
            if self
                .rexmit_shaper
                .as_mut()
                .is_some_and(|s| !s.allow(now, rp.data.len()))
            {
                return false;
            }
            rp.header.addr = self.remote_addr;
            rp.header.destination_socket_id = self.peer_socket_id;
            self.encrypt_outgoing(rp)
        });
        self.rexmit_queue.extend(pkts);
    }

    /// Drops send-buffer packets that have waited past the TSBPD deadline,
    /// telling the receiver to skip them via DROPREQ.
    fn check_send_drop(&mut self, now: Timestamp) {
        if self.send_drop_thresh.0 <= 0 {
            return;
        }
        let oldest = self.send_buf.oldest_send_time();
        if oldest.is_zero() || now.sub(oldest).0 <= self.send_drop_thresh.0 {
            return;
        }

        let first = self.send_buf.start_seq();
        let mut dropped = 0u32;
        loop {
            let t = self.send_buf.oldest_send_time();
            if t.is_zero() || now.sub(t).0 <= self.send_drop_thresh.0 {
                break;
            }
            let up_to = self.send_buf.start_seq().inc();
            self.send_buf.drop_until(up_to);
            dropped += 1;
        }
        if dropped == 0 {
            return;
        }

        ::log::trace!(
            "dropped late send packets: socket_id={} packets={dropped}",
            self.socket_id,
        );
        let last = first.add(dropped - 1);
        self.stats.sent_dropped += dropped as u64;
        self.stats.sent_dropped_bytes += dropped as u64 * self.payload_size as u64;
        self.snd_loss_count = (self.snd_loss_count - dropped as i64).max(0);
        self.events.push_back(Event::Writable);
        self.send_drop_req(now, first.value(), last.value());
    }

    /// Drops messages whose send-buffer TTL expired and queues DROPREQ for each
    /// contiguous range. Separate reports preserve live packets between gaps.
    fn drop_expired_msg_ttl(&mut self, now: Timestamp) {
        let runs = self.send_buf.drop_expired_ttl(now);
        // Once no TTL-tagged entries remain (all expired, ACKed, or otherwise
        // cleared), stop scanning every tick for the rest of the connection.
        if !self.send_buf.has_ttl() {
            self.has_msg_ttl = false;
        }
        if runs.is_empty() {
            return;
        }
        let total: u32 = runs
            .iter()
            .map(|(a, b)| b.wrapping_sub(*a).wrapping_add(1))
            .sum();
        self.stats.sent_dropped += total as u64;
        self.stats.sent_dropped_bytes += total as u64 * self.payload_size as u64;
        // Subtract dropped packets from estimated loss, clamped at zero. Packets
        // never reported lost can reduce this estimate below the true loss count.
        self.snd_loss_count = (self.snd_loss_count - total as i64).max(0);
        self.events.push_back(Event::Writable);
        for (first, last) in runs {
            self.send_drop_req(now, first, last);
        }
    }

    /// Recomputes the late-drop threshold after a delay option changes:
    /// `max(peerDelay + sndDropDelay, 1s) + 20ms`, or zero when disabled.
    fn recompute_send_drop_thresh(&mut self) {
        self.send_drop_thresh = if self.tsbpd_enabled && self.snd_drop_delay >= 0 {
            let peer_delay = if self.peer_tsbpd_delay.0 > 0 {
                self.peer_tsbpd_delay.0
            } else {
                self.tsbpd_delay.0
            };
            let extra = self.snd_drop_delay as i64 * Microseconds::MILLISECOND.0;
            let base = (peer_delay + extra).max(Microseconds::SECOND.0);
            Microseconds(base + 20 * Microseconds::MILLISECOND.0)
        } else {
            Microseconds(0)
        };
    }

    /// Records a terminal protocol failure and emits [`Event::Closed`].
    fn fail(&mut self, reason: &'static str) {
        self.set_terminal(Error::ConnectionBroken(reason));
    }

    /// Records a terminal error (first-error-wins) and emits a single
    /// [`Event::Closed`]. Shared by [`fail`](Self::fail), the peer-idle timeout,
    /// and the inbound-SHUTDOWN handler.
    fn set_terminal(&mut self, err: Error) {
        if self.error.is_none() {
            match &err {
                Error::PeerShutdown => {
                    ::log::debug!("peer closed connection: socket_id={}", self.socket_id);
                }
                _ => {
                    ::log::warn!(
                        "connection failed: socket_id={} error={err}",
                        self.socket_id,
                    );
                }
            }
            self.error = Some(err);
            self.events.push_back(Event::Closed);
        }
    }

    /// Records [`Error::PeerShutdown`] and emits [`Event::Closed`] once.
    /// The control type is sufficient; no CIF data is needed.
    fn handle_shutdown(&mut self) {
        self.set_terminal(Error::PeerShutdown);
    }

    /// Inserts an inbound data packet into the receive buffer, decrypting it,
    /// routing FEC control packets, emitting an immediate NAK for any revealed
    /// gap, and feeding the rate/FEC estimators.
    fn handle_data_packet(&mut self, now: Timestamp, mut pkt: Packet) {
        let seq_val = crate::buffer::pkt_seq(&pkt).value();
        let ts = pkt.header.timestamp;
        let enc_flag = pkt.header.data().map_or(0, |d| d.encryption as u8);
        let msg_no = pkt.header.data().map_or(0, |d| d.message_number);

        // FEC control packets (message number 0) bypass the receive buffer.
        if self.fec_receiver.is_some() && msg_no == 0 {
            self.stats.rcv_filter_extra += 1;
            let (recovered, loss_report, _) = self
                .fec_receiver
                .as_mut()
                .unwrap()
                .receive(seq_val, ts, enc_flag, msg_no, &pkt.data);
            for rp in recovered {
                self.insert_recovered(now, rp);
                self.stats.rcv_filter_supply += 1;
            }
            self.report_fec_loss(now, loss_report);
            return;
        }

        // Keep the as-received (possibly ciphertext) payload for FEC: the sender
        // XORs ciphertext, so the receiver must accumulate ciphertext too.
        let raw = self.fec_receiver.as_ref().map(|_| pkt.data.clone());

        // Capture wire length before decryption changes the payload, including
        // packets rejected because authentication or encryption policy fails.
        let undecrypt_len = pkt.data.len();
        if !self.decrypt_incoming(&mut pkt) {
            self.stats.recv_undecrypt += 1;
            self.stats.recv_undecrypt_bytes += undecrypt_len as u64;
            return;
        }

        let retransmitted = pkt.header.data().is_some_and(|d| d.retransmitted);
        let data_len = pkt.data.len();

        if let Some(t) = &mut self.tsbpd_timer {
            t.update_wrap(ts);
        }

        let result = self.recv_buf.insert(pkt, now);
        if !result.inserted {
            // Belated or duplicate (already read past or out of buffer range).
            self.stats.recv_belated += 1;
            self.stats.recv_belated_bytes += data_len as u64;

            // A late packet still cancels its pending NAK and updates reorder tolerance.
            if self.max_reorder_tolerance > 0 {
                self.unlose(Number::new(seq_val), retransmitted);
            }

            // EWMA with a one-fifth sample weight for lateness relative to delivery time.
            if let Some(t) = &self.tsbpd_timer {
                let dt = t.delivery_time(ts);
                if !dt.is_zero() && now.after(dt) {
                    let lateness = now.sub(dt).get();
                    let old = self.stats.recv_belated_time_avg;
                    self.stats.recv_belated_time_avg = if old == 0 {
                        lateness
                    } else {
                        old + (lateness - old) / 5
                    };
                }
            }
            return;
        }

        self.stats.recv_packets += 1;
        self.stats.recv_bytes += data_len as u64;
        if retransmitted {
            self.stats.recv_retrans += 1;
            self.stats.recv_retrans_bytes += data_len as u64;
        }

        // Delivery-rate estimation counts all packets; the probe-pair estimate
        // skips retransmissions to avoid corrupting pair timing.
        self.send_cc.on_pkt_arrival(data_len, now);
        if !retransmitted {
            self.send_cc.on_packet_received(seq_val, data_len, now);
        }

        // Compute reorder distance before advancing the highest received sequence.
        // Exclude retransmissions, which are expected to arrive out of order.
        if !retransmitted {
            let s = Number::new(seq_val);
            if self.max_recv_seq_init {
                let dist = self.max_recv_seq.distance(s);
                if dist < 0 {
                    self.reorder_distance = self.reorder_distance.max(-dist);
                }
            }
            if !self.max_recv_seq_init || s.greater_than(self.max_recv_seq) {
                self.max_recv_seq = s;
                self.max_recv_seq_init = true;
            }
        }

        // Defer NAKs while reorder tolerance is active. Without it, report gaps
        // immediately unless FEC recovery owns the loss policy.
        if result.has_gap() {
            let gap = Number::new(result.gap_start).distance(Number::new(result.gap_end));
            self.stats.recv_loss += gap.max(0) as u64 + 1;

            if self.reorder_tolerance > 0 {
                self.fresh_loss.push_back(FreshLossEntry {
                    seq_lo: result.gap_start,
                    seq_hi: result.gap_end,
                    ttl: self.reorder_tolerance,
                });
            } else if self.fec_receiver.is_none()
                || self.fec_arq_level == crate::filter::ArqLevel::Always
            {
                self.send_immediate_nak(now, result.gap_start, result.gap_end);
            }
        }

        // Each received in-buffer packet advances deferred-loss TTLs.
        if self.reorder_tolerance > 0 && !self.fresh_loss.is_empty() {
            self.process_fresh_loss(now);
        }

        // Sustained ordered delivery gradually reduces reorder tolerance.
        if self.max_reorder_tolerance > 0 {
            self.consec_ordered_delivery += 1;
            if self.consec_ordered_delivery >= 50 {
                self.consec_ordered_delivery = 0;
                if self.reorder_tolerance > 0 {
                    self.reorder_tolerance -= 1;
                }
            }
        }

        // Data packets can reveal irrecoverable FEC losses just as control packets can.
        if let Some(raw_data) = raw {
            let (recovered, loss_report, _) = self
                .fec_receiver
                .as_mut()
                .unwrap()
                .receive(seq_val, ts, enc_flag, msg_no, &raw_data);
            for rp in recovered {
                self.insert_recovered(now, rp);
                self.stats.rcv_filter_supply += 1;
            }
            self.report_fec_loss(now, loss_report);
        }

        // Escalating lite ACK: every LITE_ACK_PERIOD × light_ack_count packets.
        self.rcv_pkt_count += 1;
        if self.light_ack_count > 0
            && self.rcv_pkt_count >= LITE_ACK_PERIOD * self.light_ack_count as i64
        {
            self.send_lite_ack(now);
            self.light_ack_count += 1;
        }

        // Quick full ACK in file mode for short (message-final) packets, to
        // speed up CC feedback.
        if !self.tsbpd_enabled && !retransmitted && data_len < self.payload_size {
            self.send_full_ack(now);
        }

        self.events.push_back(Event::Readable);
    }

    /// Reports expired deferred-loss ranges in one NAK, then decrements the
    /// remaining TTLs. Called once per received in-buffer packet.
    fn process_fresh_loss(&mut self, now: Timestamp) {
        // Phase 1: collect the expired (ttl <= 0) entries at the front.
        let mut expired_end = 0;
        while expired_end < self.fresh_loss.len() && self.fresh_loss[expired_end].ttl <= 0
        {
            expired_end += 1;
        }

        if expired_end > 0 {
            // The report cap is soft: each expired range contributes at least one
            // sequence. Drain all expired ranges even if expansion hits the cap, or
            // they would remain queued and generate repeated NAKs.
            let mut losses: Vec<u32> = Vec::new();
            for _ in 0..expired_end {
                let e = self.fresh_loss.pop_front().unwrap();
                let mut s = Number::new(e.seq_lo);
                let end = Number::new(e.seq_hi);
                loop {
                    losses.push(s.value());
                    if s == end {
                        break;
                    }
                    s = s.inc();
                    if losses.len() > FRESH_LOSS_NAK_CAP {
                        break;
                    }
                }
            }
            if !losses.is_empty() {
                self.queue_nak(now, losses);
            }
        }

        // Phase 2: age the remaining entries.
        for e in &mut self.fresh_loss {
            e.ttl -= 1;
        }
    }

    /// Removes a sequence from a deferred-loss range, splitting that range if
    /// needed. Returns its remaining TTL, or zero when no range contains it.
    fn fresh_loss_remove(&mut self, seq: Number) -> i32 {
        for i in 0..self.fresh_loss.len() {
            let lo = Number::new(self.fresh_loss[i].seq_lo);
            let hi = Number::new(self.fresh_loss[i].seq_hi);
            let dist_lo = lo.distance(seq);
            let dist_hi = hi.distance(seq);
            if dist_lo < 0 || dist_hi > 0 {
                continue; // `seq` is not within this range
            }
            let had_ttl = self.fresh_loss[i].ttl;

            if dist_lo == 0 && dist_hi == 0 {
                self.fresh_loss.remove(i); // single-element range
            } else if dist_lo == 0 {
                self.fresh_loss[i].seq_lo = lo.inc().value(); // shrink from front
            } else if dist_hi == 0 {
                self.fresh_loss[i].seq_hi = hi.dec().value(); // shrink from back
            } else {
                // In the middle: split into two ranges around `seq`.
                let new_entry = FreshLossEntry {
                    seq_lo: seq.inc().value(),
                    seq_hi: self.fresh_loss[i].seq_hi,
                    ttl: had_ttl,
                };
                self.fresh_loss[i].seq_hi = seq.dec().value();
                self.fresh_loss.insert(i + 1, new_entry);
            }
            return had_ttl;
        }
        0
    }

    /// Cancels a belated packet's pending NAK and adapts reorder tolerance using
    /// its observed distance and the recent early-delivery streak.
    fn unlose(&mut self, seq: Number, retransmitted: bool) {
        let was_reordered = !retransmitted;
        let mut has_increased_tolerance = false;

        if was_reordered && self.max_recv_seq_init {
            let dist = self.max_recv_seq.distance(seq).abs();
            if dist > self.reorder_tolerance {
                self.reorder_tolerance = dist.min(self.max_reorder_tolerance);
                has_increased_tolerance = true;
            }
        }

        if self.reorder_tolerance == 0 {
            return;
        }

        let had_ttl = self.fresh_loss_remove(seq);

        if was_reordered {
            self.consec_ordered_delivery = 0;
            if has_increased_tolerance {
                self.consec_early_delivery = 0;
            } else if had_ttl > 2 {
                // Arrived well before its TTL would have expired.
                self.consec_early_delivery += 1;
                if self.consec_early_delivery >= 10 {
                    self.consec_early_delivery = 0;
                    if self.reorder_tolerance > 0 {
                        self.reorder_tolerance -= 1;
                    }
                }
            }
            // had_ttl <= 2: arrived just barely in time — no adjustment.
        }
    }

    /// Inserts an FEC-recovered packet, decrypting it when necessary.
    ///
    /// Recovery across a key rotation is best-effort: XORing different key-slot
    /// flags yields `Both`, which cannot select a single key. Discard that recovery
    /// and rely on ARQ retransmission.
    fn insert_recovered(&mut self, now: Timestamp, rp: RecoveredPacket) {
        let enc = encryption_from_u8(rp.enc_flag);
        let mut p = Packet::new(self.remote_addr);
        p.header.timestamp = rp.timestamp;
        p.header.destination_socket_id = self.socket_id;
        if let HeaderBody::Data(d) = &mut p.header.body {
            d.sequence_number = rp.seq_no;
            d.encryption = enc;
            d.message_number = 1;
            d.position = PacketPosition::Single;
            d.retransmitted = true;
        }
        p.set_data(Bytes::from(rp.payload));

        if enc != PacketEncryption::None
            && let Some(ctx) = &self.crypto_ctx
        {
            let header = self.gcm_aad_header(ctx, &p.header);
            match ctx.decrypt_payload(&p.data, &header, enc, rp.seq_no) {
                Ok(pt) => p.set_data(Bytes::from(pt)),
                Err(_) => return,
            }
        }

        if self.recv_buf.insert(p, now).inserted {
            self.events.push_back(Event::Readable);
        }
    }

    /// Builds the GCM additional-authenticated-data header: a marshalled header
    /// with the retransmitted bit cleared (and, when TSBPD is off, the timestamp
    /// zeroed) so encrypt and decrypt agree. Empty for CTR mode.
    fn gcm_aad_header(&self, ctx: &Context, header: &Header) -> Vec<u8> {
        if ctx.mode() != CipherMode::Gcm {
            return Vec::new();
        }
        let mut h = *header;
        if let HeaderBody::Data(d) = &mut h.body {
            d.retransmitted = false;
        }
        if !self.tsbpd_enabled {
            h.timestamp = 0;
        }
        let mut buf = [0u8; crate::packet::HEADER_SIZE];
        h.marshal(&mut buf);
        buf.to_vec()
    }

    /// Encrypts an outbound packet using its stamped key slot.
    /// Returns `false` on encryption failure; callers must then discard the packet
    /// to prevent transmitting plaintext under an encrypted header.
    #[must_use]
    fn encrypt_outgoing(&self, pkt: &mut Packet) -> bool {
        let Some(ctx) = &self.crypto_ctx else {
            return true;
        };
        let enc = pkt
            .header
            .data()
            .map_or(PacketEncryption::None, |d| d.encryption);
        if enc == PacketEncryption::None {
            return true;
        }
        let seq = crate::buffer::pkt_seq(pkt).value();
        let header = self.gcm_aad_header(ctx, &pkt.header);
        match ctx.encrypt_payload(&pkt.data, &header, enc, seq) {
            Ok(ct) => {
                pkt.data = Bytes::from(ct);
                true
            }
            Err(error) => {
                ::log::debug!(
                    "discarding packet after encryption failure: socket_id={} sequence={seq} error={error}",
                    self.socket_id,
                );
                false
            }
        }
    }

    /// Decrypts an inbound packet in place. Returns `false` if it should be
    /// dropped (undecryptable, or cleartext arriving on a secured connection).
    fn decrypt_incoming(&self, pkt: &mut Packet) -> bool {
        let enc = pkt
            .header
            .data()
            .map_or(PacketEncryption::None, |d| d.encryption);
        let Some(ctx) = &self.crypto_ctx else {
            return true; // unencrypted connection: accept as-is
        };
        if enc == PacketEncryption::None {
            // Cleartext on a secured connection is dropped.
            return !self.km_confirmed;
        }
        let header = self.gcm_aad_header(ctx, &pkt.header);
        let seq = crate::buffer::pkt_seq(pkt).value();
        match ctx.decrypt_payload(&pkt.data, &header, enc, seq) {
            Ok(pt) => {
                pkt.data = Bytes::from(pt);
                true
            }
            Err(error) => {
                ::log::debug!(
                    "discarding undecryptable packet: socket_id={} sequence={seq} error={error}",
                    self.socket_id,
                );
                false
            }
        }
    }

    /// Advances key rotation once per fresh data packet: pre-announce, retry,
    /// refresh, then decommission.
    ///
    /// Keep [`km_confirmed`](Self::km_confirmed) set throughout rotation so a
    /// secured connection never accepts plaintext. Track rekey acknowledgement
    /// separately in [`km_pending_confirmed`](Self::km_pending_confirmed).
    fn check_key_rotation(&mut self, now: Timestamp) {
        self.km_packet_count += 1;

        // Phase 1 — pre-announce: generate the next key and announce via KMREQ.
        let pre_announce_at = self.km_refresh_rate.saturating_sub(self.km_pre_announce);
        if self.km_packet_count == pre_announce_at && !self.km_announced {
            let next_key = self.active_key.opposite();
            let generated = self
                .crypto_ctx
                .as_mut()
                .map(|ctx| ctx.generate_sek(next_key).is_ok())
                .unwrap_or(false);
            if !generated {
                return;
            }
            self.send_kmreq(now, PacketEncryption::Both);
            self.km_announced = true;
            self.km_pending_confirmed = false;
            self.snd_km_state = KmState::Securing;
            self.km_retry_count = SRT_MAX_KM_RETRY;
            self.km_last_send_time = Some(now);
        }

        // Phase 2 — RTT-based KMREQ retry (≤ SRT_MAX_KM_RETRY), in this same call.
        // Interval = max(SRTT, 100ms) × 1.5. Pre-announce just set the send time,
        // so a fresh announce never double-sends in the same call.
        if self.km_announced && !self.km_pending_confirmed && self.km_retry_count > 0 {
            let rtt_us = self.rtt.max(KM_RETRY_MIN_RTT_US);
            let retry_interval = rtt_us * 3 / 2;
            if self
                .km_last_send_time
                .is_none_or(|t| now.sub(t).0 >= retry_interval)
            {
                self.km_retry_count -= 1;
                self.send_kmreq(now, PacketEncryption::Both);
                self.km_last_send_time = Some(now);
            }
        }

        // Phase 3 — refresh: switch the active key and schedule decommission.
        if self.km_packet_count >= self.km_refresh_rate {
            self.active_key = self.active_key.opposite();
            self.km_packet_count = 0;
            self.km_announced = false;
            self.km_decommission = true;
            self.km_switch_count = 0;
            // Everything below this sequence was stamped with the old key.
            self.km_old_key_boundary = Some(self.send_buf.next_seq());
        }

        // Phase 4 — decommission: clear the superseded key after km_pre_announce
        // more fresh packets, by when its in-flight packets should be delivered.
        if self.km_decommission {
            self.km_switch_count += 1;
            if self.km_switch_count >= self.km_pre_announce {
                // Retain the old key until its unacknowledged plaintext packets drain;
                // their retransmissions still need encryption. Bound retention so an
                // unresponsive peer cannot pin the key indefinitely.
                let drained = self
                    .km_old_key_boundary
                    .is_none_or(|b| !self.send_buf.start_seq().less_than(b));
                let cap_reached =
                    self.km_switch_count >= self.km_pre_announce.saturating_mul(8);
                if drained || cap_reached {
                    let old_key = self.active_key.opposite();
                    if let Some(ctx) = &mut self.crypto_ctx {
                        ctx.clear_sek(old_key);
                    }
                    self.km_decommission = false;
                    self.km_old_key_boundary = None;
                }
            }
        }
    }

    /// Wraps key material and queues KMREQ, incrementing `sent_km`.
    /// Does nothing without a passphrase.
    fn send_kmreq(&mut self, now: Timestamp, key: PacketEncryption) {
        if self.passphrase.is_empty() {
            return;
        }
        let Some(ctx) = &self.crypto_ctx else {
            return;
        };
        let mut km = CifKeyMaterial::default();
        if ctx.marshal_km(&mut km, &self.passphrase, key).is_err() {
            return;
        }
        let mut p = self.new_km_control(now, SubType::KMREQ);
        if p.marshal_cif(&km).is_ok() {
            self.ctrl_queue.push_back(p);
            self.stats.sent_km += 1;
        }
    }

    /// Queues a KMRSP echo without incrementing the KMREQ counter.
    fn send_kmrsp(&mut self, now: Timestamp, key: PacketEncryption) {
        let Some(ctx) = &self.crypto_ctx else {
            return;
        };
        let mut km = CifKeyMaterial::default();
        if ctx.marshal_km(&mut km, &self.passphrase, key).is_err() {
            return;
        }
        let mut p = self.new_km_control(now, SubType::KMRSP);
        if p.marshal_cif(&km).is_ok() {
            self.ctrl_queue.push_back(p);
        }
    }

    /// Queues a four-byte KMRSP error carrying a `SRT_KM_STATE` code.
    fn send_km_error(&mut self, now: Timestamp, code: u32) {
        let km = CifKeyMaterial {
            error: code,
            ..CifKeyMaterial::default()
        };
        let mut p = self.new_km_control(now, SubType::KMRSP);
        if p.marshal_cif(&km).is_ok() {
            self.ctrl_queue.push_back(p);
        }
    }

    /// Builds an empty USER control packet stamped with the given KM sub-type.
    fn new_km_control(&self, now: Timestamp, sub_type: SubType) -> Packet {
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::USER,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        if let HeaderBody::Control(c) = &mut p.header.body {
            c.sub_type = sub_type;
        }
        p
    }

    /// Installs rotated keys from KMREQ and replies with KMRSP. Only the receiver
    /// should accept this: it replaces the shared salt, cipher mode, and keys.
    fn handle_km_request(&mut self, now: Timestamp, pkt: &Packet) {
        self.stats.recv_km += 1;
        if self.crypto_ctx.is_none() || self.passphrase.is_empty() {
            self.rcv_km_state = KmState::NoSecret;
            return;
        }
        let Ok(km) = pkt.unmarshal_cif::<CifKeyMaterial>() else {
            self.rcv_km_state = KmState::BadSecret;
            return;
        };
        // Cloning the passphrase sidesteps the &mut crypto_ctx / &passphrase
        // split borrow; it is short and this path is rare (one per rekey).
        let pass = self.passphrase.clone();
        let unwrapped = self
            .crypto_ctx
            .as_mut()
            .map(|ctx| ctx.unmarshal_km(&km, &pass).is_ok())
            .unwrap_or(false);
        if !unwrapped {
            self.rcv_km_state = KmState::BadSecret;
            self.snd_km_state = KmState::BadSecret;
            self.send_km_error(now, KmState::BadSecret as u32);
            return;
        }
        // Echo a KMRSP for the same key slot the peer announced.
        self.send_kmrsp(now, km.key_based_encryption);
    }

    /// Handles KMRSP: a four-byte error does not confirm rotation; a complete
    /// key-material echo confirms it and ends retries. The sender already installed
    /// the keys when announcing them, so the echo is not unwrapped.
    fn handle_km_response(&mut self, pkt: &Packet) {
        self.stats.recv_km += 1;
        if pkt.data.len() == 4 {
            let code =
                u32::from_be_bytes([pkt.data[0], pkt.data[1], pkt.data[2], pkt.data[3]]);
            if (3..=5).contains(&code) {
                let st = km_state_from_code(code);
                self.snd_km_state = st;
                self.rcv_km_state = st;
            }
            return;
        }
        self.km_pending_confirmed = true;
        self.snd_km_state = KmState::Secured;
        self.rcv_km_state = KmState::Secured;
    }

    // HSv4 negotiates SRT features after the UDT handshake. The sender transmits
    // HSREQ and optional KMREQ; the receiver adopts parameters and replies HSRSP.

    /// Starts HSv4 feature exchange for the sender, queuing HSREQ and an optional
    /// KMREQ. Keys remain SECURING until KMRSP. The driver calls this once after
    /// the handshake; it does nothing for HSv5 or the responder.
    ///
    /// The HSv4 listener currently supplies no passphrase, so it responds NOSECRET
    /// to encrypted requests. Encrypted HSv4 connections are not supported.
    pub(crate) fn init_hsv4_extensions(&mut self, now: Timestamp) {
        if self.hs_version != 4 || !self.is_initiator {
            return;
        }
        // HSREQ asks the receiver to buffer at the configured peer latency,
        // before any HSRSP can revise the negotiated value.
        let latency_ms = (self.peer_tsbpd_delay.0 / Microseconds::MILLISECOND.0) as u16;
        let mut hsreq = crate::handshake::build_ext_hsreq(
            self.peer_socket_id,
            crate::handshake::SRT_VERSION,
            self.hsv4_srt_flags(),
            latency_ms,
            self.remote_addr,
        );
        hsreq.header.timestamp = now.srt_timestamp();
        self.ctrl_queue.push_back(hsreq);

        if self.crypto_ctx.is_some() && !self.passphrase.is_empty() {
            let key = self.active_key;
            self.send_kmreq(now, key);
            self.snd_km_state = KmState::Securing;
        }
    }

    /// Adopts HSv4 parameters from the initiating sender's HSREQ and replies
    /// with HSRSP.
    fn handle_hsreq(&mut self, now: Timestamp, pkt: &Packet) {
        let Ok((peer_version, peer_flags, peer_latency)) =
            crate::handshake::parse_ext_hsreq(&pkt.data)
        else {
            return;
        };
        self.peer_srt_version = peer_version;

        // Use the greater of local and peer latency, defaulting local latency to 120 ms.
        let local_ms = (self.tsbpd_delay.0 / Microseconds::MILLISECOND.0) as u16;
        let local_ms = if local_ms == 0 { 120 } else { local_ms };
        let negotiated = peer_latency.max(local_ms);

        // A peer advertising TSBPD send enables our receive timer. Preserve an
        // existing timer and its delay; create one only when absent.
        if peer_flags & flags::TSBPD_SEND != 0 {
            self.tsbpd_enabled = true;
            self.tsbpd_delay =
                Microseconds(negotiated as i64 * Microseconds::MILLISECOND.0);
            if self.tsbpd_timer.is_none() {
                let base = Timestamp(now.0 - self.peer_start_time as i64);
                let mut t = Timer::new(self.tsbpd_delay, base);
                if !self.drift_tracer {
                    t.set_drift_enabled(false);
                }
                self.tsbpd_timer = Some(t);
            }
        }

        self.peer_nak_report = peer_flags & flags::PERIODIC_NAK != 0;

        // Advertise TSBPD and late-drop support in live mode, plus periodic NAK
        // support when enabled.
        let mut resp_flags = flags::CRYPT | flags::REXMIT;
        if self.tsbpd_enabled {
            resp_flags |= flags::TSBPD_RECV | flags::TLPKTDROP;
        }
        if self.periodic_nak {
            resp_flags |= flags::PERIODIC_NAK;
        }
        let mut hsrsp = crate::handshake::build_ext_hsrsp(
            self.peer_socket_id,
            crate::handshake::SRT_VERSION,
            resp_flags,
            negotiated,
            self.remote_addr,
        );
        hsrsp.header.timestamp = now.srt_timestamp();
        self.ctrl_queue.push_back(hsrsp);
        self.hs_ext_done = true;
    }

    /// Adopts the HSv4 responder's HSRSP parameters for sender-side drop timing.
    /// HSRSP uses the HSREQ wire layout and parser.
    fn handle_hsrsp(&mut self, pkt: &Packet) {
        let Ok((peer_version, peer_flags, negotiated_latency)) =
            crate::handshake::parse_ext_hsreq(&pkt.data)
        else {
            return;
        };
        self.peer_srt_version = peer_version;

        // FlagTSBPDRecv (the peer will RECEIVE with TSBPD) → record the peer's
        // delay for the sender too-late-drop threshold.
        if peer_flags & flags::TSBPD_RECV != 0 {
            self.peer_tsbpd_delay =
                Microseconds(negotiated_latency as i64 * Microseconds::MILLISECOND.0);
            self.recompute_send_drop_thresh();
        }
        self.peer_nak_report = peer_flags & flags::PERIODIC_NAK != 0;
        self.hs_ext_done = true;
    }

    /// Reconstructs the SRT feature flags for an HSv4 HSREQ from the connection's
    /// negotiated mode, matching `Config::srt_flags`. Only meaningful for the
    /// (always-live) HSv4 initiator: live base, PERIODIC_NAK gated on whether we
    /// emit periodic NAKs, STREAM when not in message mode, filter cap always.
    fn hsv4_srt_flags(&self) -> u32 {
        let mut f = if self.tsbpd_enabled {
            flags::TSBPD_SEND
                | flags::TSBPD_RECV
                | flags::CRYPT
                | flags::TLPKTDROP
                | flags::PERIODIC_NAK
                | flags::REXMIT
        } else {
            flags::CRYPT | flags::PERIODIC_NAK | flags::REXMIT
        };
        if !self.periodic_nak {
            f &= !flags::PERIODIC_NAK;
        }
        if !self.message_api {
            f |= flags::STREAM;
        }
        f |= flags::PACKET_FILTER;
        f
    }

    /// Reports an unrecoverable local processing error through UMSG_PEERERROR.
    /// The peer surfaces [`Error::PeerError`] on its next write.
    /// Use [`PEER_ERROR_FILE_SYSTEM`] for filesystem failures.
    ///
    /// [`PEER_ERROR_FILE_SYSTEM`]: crate::errors::PEER_ERROR_FILE_SYSTEM
    pub fn queue_peer_error(&mut self, now: Timestamp, code: u32) {
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::PEER_ERROR,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        if let HeaderBody::Control(c) = &mut p.header.body {
            c.type_specific = code;
        }
        // Include four filler bytes for interoperability; the error code is carried
        // in the control header.
        p.set_data(Bytes::from_static(&[0, 0, 0, 0]));
        self.ctrl_queue.push_back(p);
    }

    /// Feeds a transmitted (encrypted) data packet into the FEC sender and
    /// queues any FEC control packets it completes (unencrypted, message 0).
    fn feed_fec(&mut self, pkt: &Packet) {
        let seq = crate::buffer::pkt_seq(pkt).value();
        let ts = pkt.header.timestamp;
        let enc = pkt.header.data().map_or(0, |d| d.encryption as u8);

        let mut emitted = Vec::new();
        if let Some(fs) = &mut self.fec_sender {
            fs.feed_source(seq, ts, enc, &pkt.data);
            while let Some(x) = fs.pack_control_packet() {
                emitted.push(x);
            }
        }
        for (data, _, fec_seq, fec_ts) in emitted {
            let mut fp = Packet::new(self.remote_addr);
            fp.header.timestamp = fec_ts;
            fp.header.destination_socket_id = self.peer_socket_id;
            if let HeaderBody::Data(d) = &mut fp.header.body {
                d.sequence_number = fec_seq;
                d.message_number = 0; // FEC marker
                d.position = PacketPosition::Single;
                d.encryption = PacketEncryption::None;
            }
            fp.set_data(Bytes::from(data));
            self.fec_queue.push_back(fp);
            self.stats.snd_filter_extra += 1;
        }
    }

    /// Sends an immediate NAK for the inclusive gap `[gap_start, gap_end]`.
    fn send_immediate_nak(&mut self, now: Timestamp, gap_start: u32, gap_end: u32) {
        let start = Number::new(gap_start);
        let end = Number::new(gap_end);

        let mut losses = Vec::new();
        let mut s = start;
        loop {
            losses.push(s.value());
            if s == end || losses.len() >= 10_000 {
                break;
            }
            s = s.inc();
        }

        self.queue_nak(now, losses);
    }

    /// Builds and queues a NAK control packet for `losses`.
    fn queue_nak(&mut self, now: Timestamp, losses: Vec<u32>) {
        let nak = CifNak { loss_list: losses };
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::NAK,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        if p.marshal_cif(&nak).is_ok() {
            self.ctrl_queue.push_back(p);
            self.stats.sent_naks += 1;
        }
    }

    /// Processes a NAK: validates it, drops below-ACK losses via DROPREQ, and
    /// retransmits the rest (with the RTT timing gate when enabled).
    fn handle_nak(&mut self, now: Timestamp, pkt: &Packet) {
        self.stats.recv_naks += 1;
        let Ok(nak) = pkt.unmarshal_cif::<CifNak>() else {
            return;
        };
        self.stats.lost_packets += nak.loss_list.len() as u64;

        let next_send = self.send_buf.next_seq();
        if nak
            .loss_list
            .iter()
            .any(|&s| Number::new(s).greater_than(next_send))
        {
            self.fail("NAK sequence beyond send range");
            return;
        }

        // Split losses already acknowledged/dropped at the sender (→ DROPREQ)
        // from those still retransmittable.
        let snd_last_ack = self.send_buf.start_seq();
        let mut below: Option<(u32, u32)> = None;
        let mut valid: Vec<u32> = Vec::new();
        for &s in &nak.loss_list {
            if Number::new(s).less_than(snd_last_ack) {
                below = Some(match below {
                    None => (s, s),
                    Some((lo, _)) => (lo, s),
                });
            } else {
                valid.push(s);
            }
        }

        if let Some((lo, hi)) = below {
            self.send_drop_req(now, lo, hi);
        }

        if !valid.is_empty() {
            self.snd_loss_count += valid.len() as i64;
            self.send_cc
                .set_snd_loss_length(self.snd_loss_count.max(0) as i32);
        }
        self.send_cc.on_nak(&nak.loss_list);

        // Retransmit. The timing gate applies only when the peer sends periodic
        // NAK reports and a non-zero RTT is known.
        let retransmit =
            if self.peer_nak_report && self.retransmit_algo != 0 && self.rtt > 0 {
                self.send_buf.nak_timed(
                    &valid,
                    now,
                    Microseconds(self.rtt),
                    Microseconds(self.rtt_var),
                )
            } else {
                self.send_buf.nak(&valid)
            };

        let n = retransmit.len();
        for mut rp in retransmit {
            // Skip retransmission when its bandwidth bucket is empty; another NAK
            // can retry it. Loss accounting below still includes the full batch.
            if self
                .rexmit_shaper
                .as_mut()
                .is_some_and(|s| !s.allow(now, rp.data.len()))
            {
                continue;
            }
            rp.header.addr = self.remote_addr;
            rp.header.destination_socket_id = self.peer_socket_id;
            // GCM AAD clears the retransmitted bit, so the original key/sequence
            // still authenticate the re-encrypted clone. Drop a packet that fails
            // encryption rather than retransmitting it in the clear.
            if self.encrypt_outgoing(&mut rp) {
                self.rexmit_queue.push_back(rp);
            }
        }
        if n > 0 {
            self.snd_loss_count = (self.snd_loss_count - n as i64).max(0);
        }

        self.update_auto_input_bw();
    }

    /// Sends a DROPREQ telling the receiver to skip `[first, last]`.
    fn send_drop_req(&mut self, now: Timestamp, first: u32, last: u32) {
        let dr = CifDropReq {
            msg_id: 0,
            first_seq_no: first,
            last_seq_no: last,
        };
        let mut p = Packet::new_control(
            self.remote_addr,
            CtrlType::DROPREQ,
            self.peer_socket_id,
            now.srt_timestamp(),
        );
        if p.marshal_cif(&dr).is_ok() {
            self.ctrl_queue.push_back(p);
        }
    }

    /// Handles the sender abandoning a packet range through DROPREQ.
    ///
    /// File transfers ignore it because dropping data violates reliable delivery.
    /// Live streams wake the reader but leave buffered packets intact; TSBPD skips
    /// missing packets at their delivery deadlines.
    fn handle_drop_req(&mut self, pkt: &Packet) {
        if !self.tsbpd_enabled {
            return;
        }
        if pkt.unmarshal_cif::<CifDropReq>().is_err() {
            return;
        }
        self.events.push_back(Event::Readable);
    }

    /// Updates smoothed RTT and variance from an ACKACK timing sample.
    #[allow(dead_code)]
    fn update_rtt(&mut self, sample: i64) {
        if self.rtt == 0 {
            self.rtt = sample;
            self.rtt_var = sample / 2;
        } else {
            let delta = (self.rtt - sample).abs();
            self.rtt_var = (3 * self.rtt_var + delta) / 4;
            self.rtt = (7 * self.rtt + sample) / 8;
        }
    }
}

/// Maps a wire `SRT_KM_STATE` code to a [`KmState`].
fn km_state_from_code(code: u32) -> KmState {
    match code {
        1 => KmState::Securing,
        2 => KmState::Secured,
        3 => KmState::NoSecret,
        4 => KmState::BadSecret,
        5 => KmState::BadCryptoMode,
        _ => KmState::Unsecured,
    }
}

/// Maps the 2-bit wire encryption flag to a [`PacketEncryption`].
fn encryption_from_u8(flag: u8) -> PacketEncryption {
    match flag & 0b11 {
        0b01 => PacketEncryption::Even,
        0b10 => PacketEncryption::Odd,
        0b11 => PacketEncryption::Both,
        _ => PacketEncryption::None,
    }
}

/// IIR-8 smoothing: when `new > 0`, updates `slot` to `(old*7 + new)/8` (or
/// `new` when `slot` is zero). Returns the resulting estimate.
fn smooth_iir8(slot: &mut u32, new: u32) -> u32 {
    if new > 0 {
        *slot = if *slot > 0 {
            (*slot * 7 + new) / 8
        } else {
            new
        };
    }
    *slot
}

#[cfg(test)]
mod tests;
