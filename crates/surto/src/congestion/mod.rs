//! Congestion control for SRT.
//!
//! - [`LiveCC`] provides fixed-rate pacing for low-latency live streams.
//! - [`FileCC`] uses UDT AIMD for bulk transfer, with slow start, congestion
//!   avoidance, and loss-reactive rate adjustment.
//!
//! Both estimate link capacity from back-to-back probe pairs every
//! [`PROBE_INTERVAL`] packets and track delivery rate across all arrivals.
//! A connection owns its controller and supplies time explicitly.

mod delivery;
mod file;
mod live;
mod probe;

pub use file::FileCC;
pub use live::LiveCC;

use crate::clock::{Microseconds, Timestamp};

/// Default maximum bandwidth: 1 Gbps = 125 MB/s, in bytes/sec.
pub const DEFAULT_MAX_BW: i64 = 1_000_000_000 / 8;

/// Default bandwidth overhead percentage reserved for retransmissions.
pub const DEFAULT_OVERHEAD: i32 = 25;

/// Default payload size (typical video packet), in bytes.
pub const DEFAULT_PACKET_SIZE: usize = 1316;

/// Send a probe pair every Nth packet (`seqNo % PROBE_INTERVAL == 0`).
pub const PROBE_INTERVAL: u32 = 16;

/// An error returned by [`Controller::check_trans_args`].
#[derive(Clone, PartialEq, Eq, Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A message-API write exceeded the live-mode payload limit.
    #[error("srt: payload size {size} exceeds maximum {max} for live mode")]
    PayloadTooLarge {
        /// The attempted payload size.
        size: usize,
        /// The maximum allowed payload size.
        max: usize,
    },
}

/// Congestion-control queries and state transitions for a single connection.
pub trait Controller {
    /// Returns the inter-packet sending interval; the sender paces at this rate.
    fn packet_interval(&self) -> Microseconds;

    /// Processes an ACK. `now` is the current time (used by [`FileCC`]'s 10 ms
    /// rate-control gate); `bandwidth` is the probe-pair link estimate and
    /// `delivery_rate` the receiver arrival rate, both in packets/sec.
    fn on_ack(
        &mut self,
        now: Timestamp,
        ack_seq_no: u32,
        rtt: Microseconds,
        bandwidth: u32,
        delivery_rate: u32,
    );

    /// Processes a loss report (NAK). `loss_seqs` holds the lost sequence
    /// numbers (used for congestion-epoch detection).
    fn on_nak(&mut self, loss_seqs: &[u32]);

    /// Called when a retransmission timeout fires. [`FileCC`] uses this to exit
    /// slow start; [`LiveCC`] is a no-op.
    fn on_timeout(&mut self);

    /// Called when a data packet is sent.
    fn on_packet_sent(&mut self, seq_no: u32, size: usize);

    /// Called when a non-retransmitted data packet is received. Probe pairs
    /// (every 16th→17th packet) feed the link-capacity estimate.
    fn on_packet_received(&mut self, seq_no: u32, size: usize, arrival_time: Timestamp);

    /// Records the arrival of *any* data packet (including retransmitted) for
    /// overall delivery-rate estimation.
    fn on_pkt_arrival(&mut self, size: usize, arrival_time: Timestamp);

    /// Updates the maximum sending bandwidth (bytes/sec).
    fn set_max_bandwidth(&mut self, bw: i64);

    /// Sets the bandwidth overhead percentage (clamped to 0–100).
    fn set_overhead(&mut self, pct: i32);

    /// Returns true if the last sent packet was the first of a probe pair
    /// (`seqNo % 16 == 0`), so the next packet should be sent back-to-back.
    fn is_probe_packet(&self) -> bool;

    /// Returns the probe-pair link-capacity estimate, in packets/sec.
    fn estimated_bandwidth(&self) -> u32;

    /// Returns the overall delivery rate from all received packets as
    /// `(packets/sec, bytes/sec)` — the latter including header overhead.
    fn delivery_rate(&self) -> (u32, u32);

    /// Updates the sending bandwidth: if `max_bw > 0` use it directly, else if
    /// `input_bw > 0` use that.
    fn update_bandwidth(&mut self, max_bw: i64, input_bw: i64);

    /// Returns the configured max bandwidth (bytes/sec).
    fn max_bandwidth(&self) -> i64;

    /// Returns the congestion window in packets. [`LiveCC`] returns
    /// [`usize::MAX`] (flow control governs instead); [`FileCC`] returns the
    /// adaptive CWND (at least 2).
    fn congestion_window(&self) -> usize;

    /// Returns the CC-specific minimum NAK report interval. [`LiveCC`] returns
    /// 20 ms; [`FileCC`] returns 0 (use the core 300 ms default).
    fn min_nak_interval(&self) -> Microseconds;

    /// Adjusts the NAK report interval. The base interval (RTT + 4·RTTVar, µs)
    /// is `nak_int_us`; `rcv_speed`/`loss_length` are accepted for future
    /// extensibility. [`LiveCC`] halves it (NAK acceleration); [`FileCC`]
    /// returns it unchanged.
    fn update_nak_interval(
        &self,
        nak_int_us: i64,
        rcv_speed: i32,
        loss_length: i32,
    ) -> i64;

    /// Validates API compatibility before a send (`is_write`) or receive.
    /// `msg_api` indicates the message API; `size` is the payload/buffer length.
    fn check_trans_args(
        &self,
        msg_api: bool,
        size: usize,
        is_write: bool,
    ) -> Result<(), Error>;

    /// Returns the max packets to receive before forcing an ACK, or 0 for the
    /// default timer-based logic.
    fn ack_max_packets(&self) -> i32;

    /// Returns the CC-specific ACK interval (µs), or 0 for the default 10 ms.
    fn ack_timeout_us(&self) -> i64;

    /// Records the total sender loss-list length, used by [`FileCC`]'s 2%
    /// loss-threshold gate. Default no-op (e.g. for [`LiveCC`]).
    fn set_snd_loss_length(&mut self, n: i32) {
        let _ = n;
    }
}

/// Number of packets from `seq1` to `seq2` inclusive, with 31-bit wrapping:
/// `(seq2 - seq1 + 0x80000000) & 0x7FFFFFFF`.
pub(crate) fn seq_len(seq1: u32, seq2: u32) -> u32 {
    seq2.wrapping_sub(seq1).wrapping_add(0x8000_0000) & 0x7FFF_FFFF
}

/// Compares two sequence numbers with wrapping: positive if `a > b`, negative
/// if `a < b`, zero if equal.
pub(crate) fn seq_cmp(a: u32, b: u32) -> i32 {
    (a as i32).wrapping_sub(b as i32)
}
