//! Live-mode congestion control: a fixed-rate pacer.

use super::delivery::DeliveryEstimator;
use super::probe::ProbeEstimator;
use super::{
    Controller, DEFAULT_MAX_BW, DEFAULT_OVERHEAD, DEFAULT_PACKET_SIZE, Error,
    PROBE_INTERVAL,
};
use crate::clock::{Microseconds, Timestamp};
use crate::packet::WIRE_HEADER_SIZE;

/// The SRT live-mode congestion controller.
///
/// Packets are paced at a constant interval determined by `max_bw / packet
/// size`. Probe pairs feed the link-capacity estimate; loss does not reduce the
/// rate (the configured fixed rate is maintained).
pub struct LiveCC {
    /// Maximum sending bandwidth, bytes/sec.
    max_bw: i64,
    /// IIR-128 running average of sent payload sizes.
    avg_payload_size: i64,
    /// Last sent sequence number (for probe-pair detection).
    last_sent_seq: u32,

    /// Overhead percentage (0–100).
    overhead: i32,
    /// Expected payload size, immutable after construction.
    packet_size: usize,

    probe: ProbeEstimator,
    delivery: DeliveryEstimator,
}

impl LiveCC {
    /// Creates a live-mode controller. Non-positive `max_bw`/`packet_size` fall
    /// back to [`DEFAULT_MAX_BW`]/[`DEFAULT_PACKET_SIZE`].
    pub fn new(max_bw: i64, packet_size: usize) -> LiveCC {
        let max_bw = if max_bw <= 0 { DEFAULT_MAX_BW } else { max_bw };
        let packet_size = if packet_size == 0 {
            DEFAULT_PACKET_SIZE
        } else {
            packet_size
        };

        LiveCC {
            max_bw,
            avg_payload_size: packet_size as i64,
            last_sent_seq: 0,
            overhead: DEFAULT_OVERHEAD,
            packet_size,
            probe: ProbeEstimator::new(packet_size),
            delivery: DeliveryEstimator::new(packet_size),
        }
    }

    /// Returns the current overhead percentage (test/diagnostic accessor).
    #[cfg(test)]
    pub(crate) fn overhead(&self) -> i32 {
        self.overhead
    }
}

impl Controller for LiveCC {
    /// `interval = 1e6 * (avg_payload + 44) / max_bw`. Overhead is applied
    /// externally (only to InputBW/auto-sampled rates), never here.
    fn packet_interval(&self) -> Microseconds {
        if self.max_bw <= 0 {
            return Microseconds::MILLISECOND; // fallback: 1ms
        }
        let pkt_size = self.avg_payload_size + WIRE_HEADER_SIZE as i64;
        let interval = Microseconds::SECOND.0 * pkt_size / self.max_bw;
        if interval <= 0 {
            return Microseconds(1);
        }
        Microseconds(interval)
    }

    /// Live mode does not adjust its rate based on ACKs.
    fn on_ack(
        &mut self,
        _now: Timestamp,
        _ack: u32,
        _rtt: Microseconds,
        _bw: u32,
        _dr: u32,
    ) {
    }

    /// Live mode does not reduce its rate on loss.
    fn on_nak(&mut self, _loss_seqs: &[u32]) {}

    /// No-op for the fixed-rate pacer.
    fn on_timeout(&mut self) {}

    /// Updates the IIR-128 running average payload size: `(old*127 + new)/128`.
    fn on_packet_sent(&mut self, seq_no: u32, size: usize) {
        self.last_sent_seq = seq_no;
        if size > 0 {
            self.avg_payload_size = (self.avg_payload_size * 127 + size as i64) / 128;
        }
    }

    fn on_packet_received(&mut self, seq_no: u32, size: usize, arrival_time: Timestamp) {
        self.probe.on_packet_received(seq_no, size, arrival_time);
    }

    fn on_pkt_arrival(&mut self, size: usize, arrival_time: Timestamp) {
        self.delivery.on_pkt_arrival(size, arrival_time);
    }

    fn set_max_bandwidth(&mut self, bw: i64) {
        self.max_bw = bw;
    }

    fn set_overhead(&mut self, pct: i32) {
        self.overhead = pct.clamp(0, 100);
    }

    fn is_probe_packet(&self) -> bool {
        self.last_sent_seq.is_multiple_of(PROBE_INTERVAL)
    }

    fn estimated_bandwidth(&self) -> u32 {
        self.probe.estimated_bandwidth()
    }

    fn delivery_rate(&self) -> (u32, u32) {
        self.delivery.get_pkt_rcv_speed()
    }

    /// If `max_bw > 0` use it directly (no overhead); else if `input_bw > 0`
    /// use that (caller applies overhead); else no change.
    fn update_bandwidth(&mut self, max_bw: i64, input_bw: i64) {
        if max_bw > 0 {
            self.max_bw = max_bw;
        } else if input_bw > 0 {
            self.max_bw = input_bw;
        }
    }

    fn max_bandwidth(&self) -> i64 {
        self.max_bw
    }

    /// Live mode uses the flow-control window exclusively, not CWND.
    fn congestion_window(&self) -> usize {
        usize::MAX
    }

    fn min_nak_interval(&self) -> Microseconds {
        Microseconds(20_000) // 20ms
    }

    /// NAK acceleration: halve the base interval.
    fn update_nak_interval(
        &self,
        nak_int_us: i64,
        _rcv_speed: i32,
        _loss_length: i32,
    ) -> i64 {
        nak_int_us / 2
    }

    fn check_trans_args(
        &self,
        msg_api: bool,
        size: usize,
        is_write: bool,
    ) -> Result<(), Error> {
        if is_write && msg_api && size > self.packet_size {
            return Err(Error::PayloadTooLarge {
                size,
                max: self.packet_size,
            });
        }
        Ok(())
    }

    fn ack_max_packets(&self) -> i32 {
        0
    }

    fn ack_timeout_us(&self) -> i64 {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ts(us: i64) -> Timestamp {
        Timestamp(us)
    }

    #[test]
    fn congestion_window_is_max() {
        let cc = LiveCC::new(10_000_000, 1316);
        assert_eq!(cc.congestion_window(), usize::MAX);
    }

    #[test]
    fn delivery_estimator_retransmitted_packets() {
        let mut cc = LiveCC::new(10_000_000, 1316);
        let base = ts(1_000_000);
        for i in 0..20i64 {
            cc.on_pkt_arrival(1316, base.add(Microseconds(i * 175)));
        }
        let (pkt_rate, bytes_rate) = cc.delivery_rate();
        assert!(pkt_rate != 0 && bytes_rate != 0);
    }

    #[test]
    fn delivery_rate_and_probe_independent() {
        let mut cc = LiveCC::new(10_000_000, 1316);
        let base = ts(1_000_000);
        for i in 0..20i64 {
            cc.on_pkt_arrival(1316, base.add(Microseconds(i * 200)));
        }
        for i in 0..256u32 {
            cc.on_packet_received(i, 1316, base.add(Microseconds(i as i64 * 175)));
        }
        let (delivery_pkt, delivery_bytes) = cc.delivery_rate();
        let probe_pkt = cc.estimated_bandwidth();
        assert!(delivery_pkt != 0 && delivery_bytes != 0 && probe_pkt != 0);
    }

    #[test]
    fn probe_packet_detection() {
        let mut cc = LiveCC::new(10_000_000, 1316);
        let mut probe_count = 0;
        for i in 0..100u32 {
            cc.on_packet_sent(i, 1316);
            if cc.is_probe_packet() {
                probe_count += 1;
            }
        }
        // seq 0,16,32,48,64,80,96 = 7 probes.
        assert_eq!(probe_count, 7);
    }

    #[test]
    fn packet_interval_scales_with_bandwidth() {
        let cc_fast = LiveCC::new(100_000_000, 1316);
        let cc_slow = LiveCC::new(10_000_000, 1316);
        assert!(cc_fast.packet_interval().0 < cc_slow.packet_interval().0);
    }

    #[test]
    fn set_overhead_clamps() {
        let mut cc = LiveCC::new(0, 1316);
        cc.set_overhead(-10);
        assert_eq!(cc.overhead(), 0);
        cc.set_overhead(150);
        assert_eq!(cc.overhead(), 100);
        cc.set_overhead(30);
        assert_eq!(cc.overhead(), 30);
    }

    #[test]
    fn update_bandwidth_priority() {
        let mut cc = LiveCC::new(10_000_000, 1316);
        cc.update_bandwidth(50_000_000, 30_000_000);
        assert_eq!(cc.max_bandwidth(), 50_000_000); // max_bw wins
        cc.update_bandwidth(0, 30_000_000);
        assert_eq!(cc.max_bandwidth(), 30_000_000); // falls back to input_bw
        cc.update_bandwidth(0, 0);
        assert_eq!(cc.max_bandwidth(), 30_000_000); // no change
    }

    #[test]
    fn check_trans_args_payload_limit() {
        let cc = LiveCC::new(0, 1316);
        assert!(cc.check_trans_args(true, 2000, true).is_err());
        assert!(cc.check_trans_args(true, 1316, true).is_ok());
        assert!(cc.check_trans_args(false, 99999, true).is_ok()); // stream API
        assert!(cc.check_trans_args(true, 99999, false).is_ok()); // read
    }

    #[test]
    fn nak_interval_and_constants() {
        let cc = LiveCC::new(0, 1316);
        assert_eq!(cc.min_nak_interval(), Microseconds(20_000));
        assert_eq!(cc.update_nak_interval(40_000, 0, 0), 20_000);
        assert_eq!(cc.ack_max_packets(), 0);
        assert_eq!(cc.ack_timeout_us(), 0);
    }

    #[test]
    fn implements_controller() {
        fn assert_controller<C: Controller>() {}
        assert_controller::<LiveCC>();
    }
}
