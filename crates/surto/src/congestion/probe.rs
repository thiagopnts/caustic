//! Probe-pair bandwidth estimation.
//!
//! Every [`PROBE_INTERVAL`](super::PROBE_INTERVAL)-th packet pair is sent
//! back-to-back; the receiver measures inter-arrival time, normalizes by packet
//! size, and stores it in a 16-element circular window. Bandwidth is the
//! reciprocal of a peak-range median filter over that window.

use super::PROBE_INTERVAL;
use crate::clock::Timestamp;

/// Number of probe-pair samples in the window.
const PROBE_WINDOW_SIZE: usize = 16;

/// Probe-pair bandwidth estimator (receiver side).
///
/// No internal synchronization — the embedding controller owns it.
pub(crate) struct ProbeEstimator {
    last_sent_seq: u32,
    /// Reference payload size for normalization.
    max_payload_size: usize,

    // Probe-pair state.
    probe1_time: Timestamp,
    probe1_seq: u32,
    probe1_valid: bool,

    /// Circular window of normalized inter-arrival times (µs), each scaled to a
    /// full-size packet. Initialized to 1000 µs (≈1000 pkts/sec baseline).
    probe_window: [i64; PROBE_WINDOW_SIZE],
    probe_ptr: usize,
    /// True once at least `PROBE_WINDOW_SIZE` entries have been written.
    #[allow(dead_code)]
    initialized: bool,
}

impl ProbeEstimator {
    /// Creates an estimator with the probe window pre-filled to the 1 ms
    /// baseline (so [`estimated_bandwidth`](Self::estimated_bandwidth) yields a
    /// sensible ~1000 pkts/sec immediately).
    pub(crate) fn new(max_payload_size: usize) -> ProbeEstimator {
        ProbeEstimator {
            last_sent_seq: 0,
            max_payload_size,
            probe1_time: Timestamp(0),
            probe1_seq: 0,
            probe1_valid: false,
            probe_window: [1000; PROBE_WINDOW_SIZE],
            probe_ptr: 0,
            initialized: false,
        }
    }

    /// Records the sent sequence number for probe-pair scheduling.
    pub(crate) fn on_packet_sent(&mut self, seq_no: u32) {
        self.last_sent_seq = seq_no;
    }

    /// Returns true if the last sent packet was the first of a probe pair.
    pub(crate) fn is_probe_packet(&self) -> bool {
        self.last_sent_seq.is_multiple_of(PROBE_INTERVAL)
    }

    /// Processes a received (non-retransmitted) data packet. Only probe pairs
    /// (`seq % 16 == 0` then `== 1`, contiguous) contribute to the estimate.
    pub(crate) fn on_packet_received(
        &mut self,
        seq_no: u32,
        size: usize,
        arrival_time: Timestamp,
    ) {
        let inorder16 = seq_no % PROBE_INTERVAL;

        // Probe1: record arrival of seq % 16 == 0.
        if inorder16 == 0 {
            self.probe1_time = arrival_time;
            self.probe1_seq = seq_no;
            self.probe1_valid = true;
        }

        // Probe2: measure seq % 16 == 1.
        if inorder16 == 1 {
            if !self.probe1_valid {
                return;
            }
            // Require probe2.seq == probe1.seq + 1 (with 31-bit wrapping).
            let expected_seq = if self.probe1_seq == 0x7FFF_FFFF {
                0
            } else {
                self.probe1_seq + 1
            };
            if seq_no != expected_seq {
                return;
            }

            self.probe1_valid = false; // consumed

            let timediff = arrival_time.sub(self.probe1_time).0;
            if timediff <= 0 {
                return;
            }

            // Normalize by actual packet size: scale up smaller packets.
            let normalized =
                if self.max_payload_size > 0 && size > 0 && size != self.max_payload_size
                {
                    timediff * self.max_payload_size as i64 / size as i64
                } else {
                    timediff
                };

            self.probe_window[self.probe_ptr] = normalized;
            self.probe_ptr += 1;
            if self.probe_ptr >= PROBE_WINDOW_SIZE {
                self.probe_ptr = 0;
                self.initialized = true;
            }
        }
    }

    /// Returns the link-capacity estimate in packets/sec via the peak-range
    /// median filter. The window is pre-initialized, so this is valid
    /// immediately (no `initialized` gate).
    pub(crate) fn estimated_bandwidth(&self) -> u32 {
        let avg = peak_range_filter(&self.probe_window);
        if avg <= 0.0 {
            return 0;
        }
        // packets/sec = ceil(1_000_000 / avg_inter_arrival_us)
        (1_000_000.0 / avg).ceil() as u32
    }
}

/// Peak-range median filter: find the window median, average the values within
/// `(median/8, median*8)` plus the median itself, and return that average.
pub(crate) fn peak_range_filter(window: &[i64]) -> f64 {
    let n = window.len();
    if n == 0 {
        return 0.0;
    }

    // Median via a sorted copy (stack scratch; the window is fixed-size 16).
    let mut replica = [0i64; PROBE_WINDOW_SIZE];
    replica[..n].copy_from_slice(window);
    replica[..n].sort_unstable();
    let median = replica[n / 2];
    if median <= 0 {
        return 0.0;
    }

    let lower = median >> 3; // median / 8
    let upper = median << 3; // median * 8

    let mut sum: i64 = 0;
    let mut count: i64 = 0;
    for &v in window {
        if v > lower && v < upper {
            sum += v;
            count += 1;
        }
    }

    // Add the median once more (distinguishing this from the delivery filter).
    sum += median;
    count += 1;

    sum as f64 / count as f64
}
