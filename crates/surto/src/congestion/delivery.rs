//! Overall delivery-rate estimation.
//!
//! Tracks inter-arrival times of *all* received data packets (including
//! retransmitted), in parallel time/bytes circular windows. This is separate
//! from probe-pair estimation ([`super::probe`]), which only measures every
//! 16th→17th packet pair for link capacity.

use crate::clock::Timestamp;
use crate::packet::WIRE_HEADER_SIZE;

/// Number of inter-arrival samples in the window.
const DELIVERY_WINDOW_SIZE: usize = 16;

/// Overall delivery-rate estimator. No internal synchronization.
pub(crate) struct DeliveryEstimator {
    max_payload_size: usize,

    last_arrival_time: Timestamp,
    has_last_arrival: bool,

    /// Circular window of inter-arrival times (µs). Initialized to 1_000_000 µs
    /// (≈1 pkt/sec baseline).
    pkt_window: [i64; DELIVERY_WINDOW_SIZE],
    /// Parallel window of payload bytes per packet. Initialized to
    /// `max_payload_size`.
    bytes_window: [i64; DELIVERY_WINDOW_SIZE],

    pkt_ptr: usize,
    /// True once at least `DELIVERY_WINDOW_SIZE` entries have been written.
    initialized: bool,
}

impl DeliveryEstimator {
    /// Creates an estimator with the windows pre-filled to baseline values.
    pub(crate) fn new(max_payload_size: usize) -> DeliveryEstimator {
        DeliveryEstimator {
            max_payload_size,
            last_arrival_time: Timestamp(0),
            has_last_arrival: false,
            pkt_window: [1_000_000; DELIVERY_WINDOW_SIZE],
            bytes_window: [max_payload_size as i64; DELIVERY_WINDOW_SIZE],
            pkt_ptr: 0,
            initialized: false,
        }
    }

    /// Records the arrival of a data packet (called for *all* received data
    /// packets, including retransmitted).
    pub(crate) fn on_pkt_arrival(&mut self, size: usize, arrival_time: Timestamp) {
        if !self.has_last_arrival {
            self.last_arrival_time = arrival_time;
            self.has_last_arrival = true;
            return;
        }

        let interval = arrival_time.sub(self.last_arrival_time).0;
        self.last_arrival_time = arrival_time;

        self.pkt_window[self.pkt_ptr] = interval;
        self.bytes_window[self.pkt_ptr] = size as i64;

        self.pkt_ptr += 1;
        if self.pkt_ptr >= DELIVERY_WINDOW_SIZE {
            self.pkt_ptr = 0;
            self.initialized = true;
        }
    }

    /// Returns the overall delivery rate as `(packets/sec, bytes/sec)`, or
    /// `(0, 0)` until the window has filled once.
    pub(crate) fn get_pkt_rcv_speed(&self) -> (u32, u32) {
        if !self.initialized {
            return (0, 0);
        }
        delivery_rate_filter(&self.pkt_window, &self.bytes_window, self.max_payload_size)
    }
}

/// Computes `(packets/sec, bytes/sec)` from the time/bytes windows.
///
/// Unlike the probe [`peak_range_filter`](super::probe::peak_range_filter),
/// this does **not** add the median to the sum/count, requires more than half
/// the window to pass the filter, and computes a parallel bytes/sec with header
/// overhead.
pub(crate) fn delivery_rate_filter(
    time_window: &[i64],
    bytes_window: &[i64],
    _max_payload_size: usize,
) -> (u32, u32) {
    let n = time_window.len();
    if n == 0 {
        return (0, 0);
    }

    // Median via a sorted copy (stack scratch; window is fixed-size 16).
    let mut replica = [0i64; DELIVERY_WINDOW_SIZE];
    replica[..n].copy_from_slice(time_window);
    replica[..n].sort_unstable();
    let median = replica[n / 2];
    if median <= 0 {
        return (0, 0);
    }

    let lower = median >> 3; // median / 8
    let upper = median << 3; // median * 8

    let mut sum: i64 = 0;
    let mut count: u32 = 0;
    let mut total_bytes: u64 = 0;
    for (i, &v) in time_window.iter().enumerate() {
        if v > lower && v < upper {
            sum += v;
            count += 1;
            total_bytes += bytes_window[i] as u64;
        }
    }

    // Return zero unless more than half the window passed.
    if count <= (n / 2) as u32 {
        return (0, 0);
    }

    // Add protocol headers to bytes received.
    total_bytes += WIRE_HEADER_SIZE as u64 * count as u64;

    let avg_interval = sum as f64 / count as f64;
    if avg_interval <= 0.0 {
        return (0, 0);
    }
    let pkts = (1_000_000.0 / avg_interval).ceil() as u32;
    let bytes_ps = (1_000_000.0 * total_bytes as f64 / sum as f64).ceil() as u32;

    (pkts, bytes_ps)
}

#[cfg(test)]
mod tests {
    use super::super::probe::peak_range_filter;
    use super::*;
    use crate::clock::Microseconds;

    fn ts(us: i64) -> Timestamp {
        Timestamp(us)
    }

    #[test]
    fn estimator_basic() {
        let mut de = DeliveryEstimator::new(1316);
        // Zero before the window fills (needs 16 intervals).
        assert_eq!(de.get_pkt_rcv_speed(), (0, 0));

        let base = ts(1_000_000);
        for i in 0..17i64 {
            de.on_pkt_arrival(1316, base.add(Microseconds(i * 175)));
        }

        let (pkt_rate, bytes_rate) = de.get_pkt_rcv_speed();
        assert!(pkt_rate != 0, "expected non-zero pktRate");
        // ~5714 pkts/sec (1e6 / 175).
        assert!((4000..=7000).contains(&pkt_rate), "pktRate {pkt_rate}");
        assert!(bytes_rate != 0, "expected non-zero bytesRate");
    }

    #[test]
    fn estimator_initial_values() {
        let de = DeliveryEstimator::new(1316);
        assert!(de.pkt_window.iter().all(|&v| v == 1_000_000));
        assert!(de.bytes_window.iter().all(|&v| v == 1316));
    }

    #[test]
    fn rate_filter_known_values() {
        let time_window = [200i64; 16];
        let bytes_window = [1316i64; 16];
        let (pkt_rate, bytes_rate) =
            delivery_rate_filter(&time_window, &bytes_window, 1316);

        // ceil(1e6 / 200) = 5000.
        assert_eq!(pkt_rate, 5000);
        // totalBytes = 16*1316 + 16*44 = 21760; sum = 3200; ceil(1e6*21760/3200) = 6_800_000.
        assert_eq!(bytes_rate, 6_800_000);
    }

    #[test]
    fn rate_filter_no_median_added() {
        // 14 at 100µs, 2 at 200µs — all pass the filter (median=100, range 12..800).
        let mut time_window = [100i64; 16];
        time_window[14] = 200;
        time_window[15] = 200;
        let bytes_window = [1316i64; 16];

        let (pkt_rate, _) = delivery_rate_filter(&time_window, &bytes_window, 1316);
        // sum = 14*100 + 2*200 = 1800, count = 16, avg = 112.5, ceil(1e6/112.5) = 8889.
        assert_eq!(pkt_rate, 8889);

        // Probe filter WOULD add the median, giving a different (non-zero) avg.
        let probe_avg = peak_range_filter(&time_window);
        assert!(probe_avg > 0.0);
    }
}
