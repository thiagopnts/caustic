//! File-mode congestion control: a UDT-legacy AIMD controller.

use super::delivery::DeliveryEstimator;
use super::probe::ProbeEstimator;
use super::{Controller, DEFAULT_OVERHEAD, DEFAULT_PACKET_SIZE, Error, seq_cmp, seq_len};
use crate::clock::{Microseconds, Timestamp};
use crate::packet::WIRE_HEADER_SIZE;
use crate::seq::Number;

/// Initial congestion window, in packets.
pub const FILE_CC_INITIAL_CWND: usize = 16;

const FILE_CC_INITIAL_PERIOD: f64 = 1.0; // 1µs — essentially unlimited
const FILE_CC_RC_INTERVAL: i64 = 10_000; // rate-control interval (10ms, µs)
const FILE_CC_LOSS_INCREASE: f64 = 1.03; // sndPeriod multiplicative increase on loss
const FILE_CC_BETA: f64 = 0.0000015; // logarithmic rate-increase factor (1.5e-6)
const FILE_CC_MAX_DEC_COUNT: i32 = 5; // max rate decreases per congestion epoch
const FILE_CC_LOSS_THRESHOLD: f64 = 20.0; // loss%×10 below which decrease is skipped (2.0%)
const FILE_CC_SHARE_FACTOR: f64 = 0.03; // EWMA factor for avgNAKNum

/// A per-controller xorshift64 PRNG, seeded from the OS at construction.
/// Its randomness affects pacing jitter, not protocol correctness.
struct Xorshift64(u64);

impl Xorshift64 {
    fn new() -> Xorshift64 {
        let mut b = [0u8; 8];
        // A failure here is unexpected; fall back to a fixed nonzero seed.
        if getrandom::getrandom(&mut b).is_err() {
            return Xorshift64(0x9E37_79B9_7F4A_7C15);
        }
        let s = u64::from_le_bytes(b);
        Xorshift64(if s == 0 { 0x9E37_79B9_7F4A_7C15 } else { s })
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Returns a value in `[0, n)`, matching `rand.Intn`. `n` must be positive.
    fn intn(&mut self, n: i32) -> i32 {
        if n <= 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as i32
    }
}

/// The SRT file-mode congestion controller (UDT-legacy AIMD with slow start,
/// congestion avoidance, and loss-reactive rate adjustment).
pub struct FileCC {
    // Congestion window and rate control.
    cwnd: f64,
    max_cwnd: f64,
    snd_period: f64, // inter-packet interval, µs
    slow_start: bool,

    // ACK tracking.
    last_ack: u32,
    last_rc_time: Timestamp, // last rate-control time, for the 10ms gate

    // Loss handling.
    loss: bool,
    last_dec_seq: u32,
    last_dec_period: f64,
    nak_count: i32,
    avg_nak_num: i32,
    dec_count: i32,
    dec_random: i32,

    // Bandwidth / delivery tracking.
    delivery_rate: f64, // packets/sec
    bw_estimate: f64,   // probe-pair bandwidth, packets/sec
    rtt: f64,           // smoothed RTT, µs

    // Sender tracking.
    last_sent_seq: u32,

    // Loss list length, set by the conn before on_nak (for the 2% threshold).
    snd_loss_length: i32,

    // Configuration.
    max_bw: i64,
    overhead: i32,
    packet_size: usize,

    probe: ProbeEstimator,
    delivery: DeliveryEstimator,
    rng: Xorshift64,
}

impl FileCC {
    /// Creates a file-mode controller. `isn` is the initial sequence number;
    /// `fc` is the flow-control window (max CWND, packets). Non-positive
    /// `packet_size`/`fc` fall back to [`DEFAULT_PACKET_SIZE`]/8192.
    pub fn new(max_bw: i64, packet_size: usize, fc: i32, isn: u32) -> FileCC {
        let packet_size = if packet_size == 0 {
            DEFAULT_PACKET_SIZE
        } else {
            packet_size
        };
        let fc = if fc <= 0 { 8192 } else { fc };

        FileCC {
            cwnd: FILE_CC_INITIAL_CWND as f64,
            max_cwnd: fc as f64,
            snd_period: FILE_CC_INITIAL_PERIOD,
            slow_start: true,
            last_ack: Number::new(isn).dec().value(), // ISN-1
            last_rc_time: Timestamp(0),
            loss: false,
            last_dec_seq: Number::new(isn).dec().dec().value(), // ISN-2
            last_dec_period: FILE_CC_INITIAL_PERIOD,
            nak_count: 0,
            avg_nak_num: 0,
            dec_count: 0,
            dec_random: 1,
            delivery_rate: 0.0,
            bw_estimate: 0.0,
            rtt: 0.0,
            last_sent_seq: 0,
            snd_loss_length: 0,
            max_bw,
            overhead: DEFAULT_OVERHEAD,
            packet_size,
            probe: ProbeEstimator::new(packet_size),
            delivery: DeliveryEstimator::new(packet_size),
            rng: Xorshift64::new(),
        }
    }

    /// The full wire packet size (payload + IP/UDP/SRT headers), with a fallback
    /// when the configured payload is degenerate.
    fn mss(&self) -> f64 {
        let mss = self.packet_size as f64 + WIRE_HEADER_SIZE as f64;
        if mss <= WIRE_HEADER_SIZE as f64 {
            DEFAULT_PACKET_SIZE as f64 + WIRE_HEADER_SIZE as f64
        } else {
            mss
        }
    }

    /// Sets the initial sending period when leaving slow start.
    fn exit_slow_start(&mut self) {
        if self.delivery_rate > 0.0 {
            self.snd_period = 1_000_000.0 / self.delivery_rate;
        } else if self.rtt > 0.0 {
            self.snd_period = self.cwnd / (self.rtt + FILE_CC_RC_INTERVAL as f64);
        }
    }

    /// Applies the UDT AIAD rate increase (congestion avoidance, no loss).
    fn rate_increase(&mut self) {
        if self.snd_period <= 0.0 {
            return;
        }

        let loss_bw = 2.0 * (1_000_000.0 / self.last_dec_period); // 2× last loss-point rate
        let mut bw_pkt_ps = loss_bw.min(self.bw_estimate);
        if bw_pkt_ps <= 0.0 {
            bw_pkt_ps = loss_bw;
        }

        let mut b = bw_pkt_ps - 1_000_000.0 / self.snd_period;
        if self.snd_period > self.last_dec_period && bw_pkt_ps / 9.0 < b {
            b = bw_pkt_ps / 9.0;
        }

        let mss = self.mss();
        let inc = if b <= 0.0 {
            1.0 / mss
        } else {
            // inc = max(10^ceil(log10(B·MSS·8)) · Beta / MSS, 1/MSS)
            let v = 10f64.powf((b * mss * 8.0).log10().ceil()) * FILE_CC_BETA / mss;
            v.max(1.0 / mss)
        };

        // sndPeriod = (sndPeriod · RCInterval) / (sndPeriod · inc + RCInterval)
        let rc = FILE_CC_RC_INTERVAL as f64;
        self.snd_period = (self.snd_period * rc) / (self.snd_period * inc + rc);
    }

    /// Clamps the sending rate to the configured maximum bandwidth.
    fn enforce_max_bw(&mut self) {
        if self.max_bw <= 0 {
            return;
        }
        let mss = self.mss();
        let min_sp = 1_000_000.0 / (self.max_bw as f64 / mss);
        if self.snd_period < min_sp {
            self.snd_period = min_sp;
        }
    }
}

impl Controller for FileCC {
    fn packet_interval(&self) -> Microseconds {
        let period = if self.snd_period < 1.0 {
            1.0
        } else {
            self.snd_period
        };
        Microseconds(period as i64)
    }

    fn on_ack(
        &mut self,
        now: Timestamp,
        ack_seq_no: u32,
        rtt: Microseconds,
        bandwidth: u32,
        delivery_rate: u32,
    ) {
        // Update RTT/bandwidth estimates regardless of the rate-control gate.
        if rtt.0 > 0 {
            self.rtt = rtt.0 as f64;
        }
        if bandwidth > 0 {
            self.bw_estimate = bandwidth as f64;
        }
        if delivery_rate > 0 {
            self.delivery_rate = delivery_rate as f64;
        }

        // Rate-control gate: only adjust rates every 10ms.
        if now.sub(self.last_rc_time).0 < FILE_CC_RC_INTERVAL {
            return;
        }
        self.last_rc_time = now;

        if self.slow_start {
            let acked = seq_len(self.last_ack, ack_seq_no);
            if acked > 0 {
                self.cwnd += acked as f64;
            }
            self.last_ack = ack_seq_no;

            if self.cwnd > self.max_cwnd {
                self.slow_start = false;
                self.exit_slow_start();
            }
        } else {
            // Congestion avoidance: CWND = deliveryRate·(RTT+RCInterval) + 16.
            if self.delivery_rate > 0.0 {
                self.cwnd = self.delivery_rate / 1_000_000.0
                    * (self.rtt + FILE_CC_RC_INTERVAL as f64)
                    + 16.0;
            }

            if self.loss {
                self.loss = false; // clear — no increase this cycle
            } else {
                self.rate_increase();
            }
        }

        self.enforce_max_bw();
    }

    fn on_nak(&mut self, loss_seqs: &[u32]) {
        if loss_seqs.is_empty() {
            return;
        }

        // Exit slow start on first loss.
        if self.slow_start {
            self.slow_start = false;
            self.exit_slow_start();
        }

        self.loss = true;

        // Loss percentage: pktsInFlight ≈ RTT / sndPeriod.
        if self.snd_period > 0.0 && self.rtt > 0.0 {
            let pkts_in_flight = self.rtt / self.snd_period;
            if pkts_in_flight > 0.0 {
                let num_lost = self.snd_loss_length;
                let lost_pct_x10 = num_lost as f64 * 1000.0 / pkts_in_flight;
                if lost_pct_x10 < FILE_CC_LOSS_THRESHOLD {
                    // Loss below 2%: record but don't decrease.
                    self.last_dec_period = self.snd_period;
                    return;
                }
            }
        }

        let loss_begin = loss_seqs[0];

        if seq_cmp(loss_begin, self.last_dec_seq) > 0 {
            // New congestion epoch.
            self.last_dec_period = self.snd_period;
            self.snd_period = (self.snd_period * FILE_CC_LOSS_INCREASE).ceil();

            self.avg_nak_num = (self.avg_nak_num as f64 * (1.0 - FILE_CC_SHARE_FACTOR)
                + self.nak_count as f64 * FILE_CC_SHARE_FACTOR)
                .ceil() as i32;
            self.nak_count = 1;
            self.dec_count = 1;
            self.last_dec_seq = self.last_sent_seq;

            if self.avg_nak_num > 1 {
                // Random threshold in [1, avgNAKNum].
                self.dec_random = self.rng.intn(self.avg_nak_num) + 1;
            } else {
                self.dec_random = 1;
            }
        } else if self.dec_count < FILE_CC_MAX_DEC_COUNT {
            // Within epoch: increment both counters; periodically slow down.
            self.dec_count += 1;
            self.nak_count += 1;
            if self.dec_random > 0 && self.nak_count % self.dec_random == 0 {
                self.snd_period = (self.snd_period * FILE_CC_LOSS_INCREASE).ceil();
                self.last_dec_seq = self.last_sent_seq;
            }
        }

        self.enforce_max_bw();
    }

    fn on_timeout(&mut self) {
        if self.slow_start {
            self.slow_start = false;
            self.exit_slow_start();
        }
        // In congestion avoidance, nothing happens (aggressive UDT doubling is
        // disabled).
    }

    fn on_packet_sent(&mut self, seq_no: u32, _size: usize) {
        self.last_sent_seq = seq_no;
        self.probe.on_packet_sent(seq_no);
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
        self.probe.is_probe_packet()
    }

    fn estimated_bandwidth(&self) -> u32 {
        self.probe.estimated_bandwidth()
    }

    fn delivery_rate(&self) -> (u32, u32) {
        self.delivery.get_pkt_rcv_speed()
    }

    /// No-op for FileCC — bandwidth is AIMD-controlled.
    fn update_bandwidth(&mut self, _max_bw: i64, _input_bw: i64) {}

    fn max_bandwidth(&self) -> i64 {
        self.max_bw
    }

    fn congestion_window(&self) -> usize {
        (self.cwnd as i64).max(2) as usize
    }

    /// Returns 0 — use the core default 300ms (periodic NAK is disabled in file
    /// mode anyway).
    fn min_nak_interval(&self) -> Microseconds {
        Microseconds(0)
    }

    /// Returns the interval unchanged (periodic NAK disabled in file mode).
    fn update_nak_interval(
        &self,
        nak_int_us: i64,
        _rcv_speed: i32,
        _loss_length: i32,
    ) -> i64 {
        nak_int_us
    }

    /// File mode accepts all API modes.
    fn check_trans_args(
        &self,
        _msg_api: bool,
        _size: usize,
        _is_write: bool,
    ) -> Result<(), Error> {
        Ok(())
    }

    fn ack_max_packets(&self) -> i32 {
        0
    }

    fn ack_timeout_us(&self) -> i64 {
        0
    }

    /// Records the total sender loss-list length for the 2% threshold check. The
    /// connection calls this before [`on_nak`](Controller::on_nak).
    fn set_snd_loss_length(&mut self, n: i32) {
        self.snd_loss_length = n;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `now` past the RC-interval gate relative to the previous one.
    fn rc_tick(prev: Timestamp) -> Timestamp {
        prev.add(Microseconds(FILE_CC_RC_INTERVAL * 2))
    }

    #[test]
    fn slow_start() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        assert!(cc.slow_start);
        assert_eq!(cc.congestion_window(), FILE_CC_INITIAL_CWND);

        cc.on_ack(Timestamp(20_000), 100, Microseconds(50_000), 5000, 5000);
        assert!(cc.congestion_window() > FILE_CC_INITIAL_CWND);
    }

    #[test]
    fn exit_slow_start() {
        let mut cc = FileCC::new(0, 1316, 100, 0); // small FC
        let mut now = rc_tick(Timestamp(0));
        cc.on_ack(now, 50, Microseconds(50_000), 5000, 5000);
        now = rc_tick(now);
        cc.on_ack(now, 120, Microseconds(50_000), 5000, 5000);
        assert!(!cc.slow_start);
    }

    #[test]
    fn loss_response() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 1_000.0; // pktsInFlight = 10
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 200;

        let before = cc.packet_interval();
        cc.set_snd_loss_length(3); // 3/10 = 30% > 2%
        cc.on_nak(&[201, 202, 203]);
        let after = cc.packet_interval();

        assert!(after > before);
        let ratio = after.0 as f64 / before.0 as f64;
        assert!((1.02..=1.05).contains(&ratio), "ratio {ratio}");
    }

    #[test]
    fn max_decreases() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 50_000.0;
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 500;

        cc.set_snd_loss_length(15);
        cc.on_nak(&[501]); // new epoch

        for i in 0..10 {
            cc.set_snd_loss_length(15);
            cc.on_nak(&[400 + i]);
        }
        assert!(cc.dec_count <= FILE_CC_MAX_DEC_COUNT);
    }

    #[test]
    fn congestion_avoidance() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 200.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.bw_estimate = 10000.0;
        cc.last_dec_period = 200.0;
        cc.last_ack = 100;

        let before = cc.packet_interval();
        let mut now = Timestamp(0);
        for i in 0..20u32 {
            now = rc_tick(now);
            cc.on_ack(now, 110 + i * 10, Microseconds(50_000), 10000, 5000);
        }
        let after = cc.packet_interval();
        assert!(after < before, "before {before:?} after {after:?}");
    }

    #[test]
    fn max_bw_enforcement() {
        // 10 Mbps with 1316-byte packets → min period ≈ 131µs.
        let mut cc = FileCC::new(10_000_000, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 10.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 100000.0;
        cc.bw_estimate = 100000.0;
        cc.last_dec_period = 10.0;

        cc.on_ack(Timestamp(20_000), 100, Microseconds(50_000), 100000, 100000);
        assert!(cc.packet_interval().0 >= 120);
    }

    #[test]
    fn congestion_window_grows() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        let cwnd = cc.congestion_window();
        assert_eq!(cwnd, FILE_CC_INITIAL_CWND);
        cc.on_ack(Timestamp(20_000), 100, Microseconds(50_000), 5000, 5000);
        assert!(cc.congestion_window() > cwnd);
    }

    #[test]
    fn cwnd_minimum() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.cwnd = 0.5;
        assert!(cc.congestion_window() >= 2);
    }

    #[test]
    fn loss_exits_slow_start() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        assert!(cc.slow_start);
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.last_sent_seq = 100;
        cc.on_nak(&[50]);
        assert!(!cc.slow_start);
    }

    #[test]
    fn low_loss_no_decrease() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 50_000.0; // in-flight = 500
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 600;

        let before = cc.packet_interval();
        cc.on_nak(&[601]); // 1/500 = 0.2% < 2%
        assert_eq!(cc.packet_interval(), before);
    }

    #[test]
    fn on_timeout_exits_slow_start() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        assert!(cc.slow_start);
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.on_timeout();
        assert!(!cc.slow_start);
    }

    #[test]
    fn on_timeout_in_cong_avoidance_noop() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        let before = cc.packet_interval();
        cc.on_timeout();
        assert_eq!(cc.packet_interval(), before);
    }

    #[test]
    fn rc_interval_gate() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.on_ack(Timestamp(20_000), 50, Microseconds(50_000), 5000, 5000);
        let cwnd1 = cc.congestion_window();

        // Immediate second ACK at the same time — gated.
        cc.on_ack(Timestamp(20_000), 100, Microseconds(50_000), 5000, 5000);
        let cwnd2 = cc.congestion_window();
        assert_eq!(cwnd1, cwnd2);

        // After advancing past the interval, the ACK applies.
        cc.on_ack(Timestamp(40_000), 100, Microseconds(50_000), 5000, 5000);
        assert!(cc.congestion_window() > cwnd2);
    }

    #[test]
    fn initialization() {
        let cc = FileCC::new(0, 1316, 8192, 1000);
        assert_eq!(cc.last_ack, 999); // ISN-1
        assert_eq!(cc.last_dec_seq, 998); // ISN-2
    }

    #[test]
    fn dec_count_behavior() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 1_000.0;
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 200;
        cc.dec_random = 1000;

        cc.set_snd_loss_length(3);
        cc.on_nak(&[201, 202, 203]); // new epoch, decCount=1

        for i in 0..6u32 {
            cc.set_snd_loss_length(1);
            cc.on_nak(&[100 + i]);
        }
        assert_eq!(cc.dec_count, FILE_CC_MAX_DEC_COUNT);
    }

    #[test]
    fn probe_packets() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        let mut probe_count = 0;
        for i in 0..100u32 {
            cc.on_packet_sent(i, 1316);
            if cc.is_probe_packet() {
                probe_count += 1;
            }
        }
        assert_eq!(probe_count, 7);
    }

    #[test]
    fn bandwidth_estimation() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        let base = Timestamp(1_000_000);
        for i in 0..256u32 {
            cc.on_packet_received(i, 1316, base.add(Microseconds(175 * i as i64)));
        }
        assert!(cc.estimated_bandwidth() != 0);
    }

    #[test]
    fn implements_controller() {
        fn assert_controller<C: Controller>() {}
        assert_controller::<FileCC>();
    }

    #[test]
    fn on_pkt_arrival_rate() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        let base = Timestamp(1_000_000);
        for i in 0..20i64 {
            cc.on_pkt_arrival(1316, base.add(Microseconds(i * 175)));
        }
        let (pkt_rate, bytes_rate) = cc.delivery_rate();
        assert!(pkt_rate != 0 && bytes_rate != 0);
    }

    #[test]
    fn delivery_rate_before_init() {
        let cc = FileCC::new(0, 1316, 8192, 0);
        assert_eq!(cc.delivery_rate(), (0, 0));
    }

    #[test]
    fn min_nak_interval_zero() {
        let cc = FileCC::new(0, 1316, 8192, 0);
        assert_eq!(cc.min_nak_interval(), Microseconds(0));
    }

    #[test]
    fn update_nak_interval_unchanged() {
        let cc = FileCC::new(0, 1316, 8192, 0);
        assert_eq!(cc.update_nak_interval(300_000, 5000, 10), 300_000);
        assert_eq!(cc.update_nak_interval(100_000, 0, 0), 100_000);
    }

    #[test]
    fn check_trans_args_accepts_all() {
        let cc = FileCC::new(0, 1316, 8192, 0);
        assert!(cc.check_trans_args(true, 99999, true).is_ok());
        assert!(cc.check_trans_args(false, 0, false).is_ok());
        assert!(cc.check_trans_args(true, 1316, true).is_ok());
    }

    #[test]
    fn ack_constants() {
        let cc = FileCC::new(0, 1316, 8192, 0);
        assert_eq!(cc.ack_max_packets(), 0);
        assert_eq!(cc.ack_timeout_us(), 0);
    }

    #[test]
    fn set_and_get_max_bandwidth() {
        let mut cc = FileCC::new(10_000_000, 1316, 8192, 0);
        assert_eq!(cc.max_bandwidth(), 10_000_000);
        cc.set_max_bandwidth(50_000_000);
        assert_eq!(cc.max_bandwidth(), 50_000_000);
        cc.set_max_bandwidth(0);
        assert_eq!(cc.max_bandwidth(), 0);
    }

    #[test]
    fn set_overhead_clamping() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.set_overhead(-10);
        assert_eq!(cc.overhead, 0);
        cc.set_overhead(150);
        assert_eq!(cc.overhead, 100);
        cc.set_overhead(30);
        assert_eq!(cc.overhead, 30);
    }

    #[test]
    fn update_bandwidth_is_noop() {
        let mut cc = FileCC::new(10_000_000, 1316, 8192, 0);
        let before = cc.max_bandwidth();
        cc.update_bandwidth(99_000_000, 50_000_000);
        assert_eq!(cc.max_bandwidth(), before);
        cc.update_bandwidth(0, 0);
        assert_eq!(cc.max_bandwidth(), before);
        cc.update_bandwidth(50_000_000, 0);
        assert_eq!(cc.max_bandwidth(), before);
    }

    #[test]
    fn packet_interval_minimum() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.snd_period = 0.5;
        assert!(cc.packet_interval().0 >= 1);
    }

    #[test]
    fn exit_slow_start_with_rtt_only() {
        let mut cc = FileCC::new(0, 1316, 100, 0);
        cc.rtt = 50_000.0;
        cc.delivery_rate = 0.0;
        cc.on_ack(Timestamp(20_000), 50, Microseconds(50_000), 0, 0);
        cc.on_ack(Timestamp(40_000), 120, Microseconds(50_000), 0, 0);
        assert!(!cc.slow_start);
        assert!(cc.snd_period > 0.0);
    }

    #[test]
    fn new_with_default_packet_size() {
        let cc = FileCC::new(0, 0, 0, 0);
        assert_eq!(cc.packet_size, DEFAULT_PACKET_SIZE);
    }

    #[test]
    fn new_with_default_fc() {
        let cc = FileCC::new(0, 1316, 0, 0);
        assert_eq!(cc.max_cwnd, 8192.0);
    }

    #[test]
    fn within_epoch_periodic_slowdown() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 1_000.0;
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 200;

        cc.set_snd_loss_length(3);
        cc.on_nak(&[201]); // new epoch

        cc.dec_random = 1; // force every nakCount%1==0
        let before = cc.snd_period;
        cc.set_snd_loss_length(3);
        cc.on_nak(&[100]); // within epoch
        assert!(cc.snd_period > before);
    }

    #[test]
    fn enforce_max_bw_zero() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 1.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 100000.0;
        cc.bw_estimate = 100000.0;
        cc.last_dec_period = 1.0;

        cc.on_ack(Timestamp(20_000), 100, Microseconds(50_000), 100000, 100000);
        assert!(cc.packet_interval().0 <= 100);
    }

    #[test]
    fn empty_nak() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        let before = cc.packet_interval();
        cc.on_nak(&[]);
        assert_eq!(cc.packet_interval(), before);
    }

    #[test]
    fn rate_increase_low_b() {
        // B <= 0 path: inc = 1/MSS. Just ensure no panic / state corruption.
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 10.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.bw_estimate = 100.0;
        cc.last_dec_period = 10.0;
        cc.last_ack = 100;
        cc.on_ack(Timestamp(20_000), 110, Microseconds(50_000), 100, 5000);
        assert!(cc.packet_interval().0 >= 1);
    }

    #[test]
    fn rate_increase_snd_period_zero() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 0.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.bw_estimate = 10000.0;
        cc.last_dec_period = 100.0;
        cc.last_ack = 100;
        cc.on_ack(Timestamp(20_000), 110, Microseconds(50_000), 10000, 5000);
        assert!(cc.packet_interval().0 >= 1);
    }

    #[test]
    fn new_epoch_avg_nak_num_gt1() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 1_000.0;
        cc.last_dec_period = 100.0;
        cc.last_sent_seq = 500;
        cc.avg_nak_num = 10;
        cc.nak_count = 5;

        cc.set_snd_loss_length(3);
        cc.on_nak(&[501]); // new epoch
        assert!(cc.dec_random >= 1 && cc.dec_random <= 10);
    }

    #[test]
    fn cong_avoidance_loss_flag() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 100.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.bw_estimate = 10000.0;
        cc.last_dec_period = 100.0;
        cc.last_ack = 100;
        cc.loss = true;

        cc.on_ack(Timestamp(20_000), 110, Microseconds(50_000), 10000, 5000);
        assert!(!cc.loss); // flag cleared
    }

    #[test]
    fn rate_increase_with_high_bandwidth() {
        let mut cc = FileCC::new(0, 1316, 8192, 0);
        cc.slow_start = false;
        cc.snd_period = 200.0; // slower than last_dec_period
        cc.last_dec_period = 100.0;
        cc.rtt = 50_000.0;
        cc.delivery_rate = 5000.0;
        cc.bw_estimate = 20000.0;
        cc.last_ack = 100;

        let before = cc.packet_interval();
        cc.on_ack(Timestamp(20_000), 110, Microseconds(50_000), 20000, 5000);
        assert!(cc.packet_interval() < before);
    }
}
