//! Timestamp-Based Packet Delivery (TSBPD) timing for SRT.
//!
//! TSBPD computes when a received packet should be delivered to the
//! application:
//!
//! ```text
//! DeliveryTime = TimeBase + WrapOffset + [Carryover] + PktTimestamp + Delay + Drift
//! ```
//!
//! `TimeBase` is the local time corresponding to sender timestamp 0,
//! `PktTimestamp` is the 32-bit SRT packet timestamp (which wraps every
//! ~71.6 minutes), `Delay` is the configured latency, and `Drift` compensates
//! for sender/receiver clock drift. Wrap-around is handled by a two-phase state
//! machine driven by [`Timer::update_wrap`].
//!
//! This is a sans-io [`Timer`]: all time is passed in explicitly, so it is
//! deterministic and lock-free (single-owner `&mut self`).

use crate::clock::{Microseconds, Timestamp};

/// Maximum value of a 32-bit SRT timestamp, in microseconds.
const MAX_TIMESTAMP: Microseconds = Microseconds(0xFFFF_FFFF);
/// `2^32` microseconds — the full wrap-around period.
const TIMESTAMP_WRAP: Microseconds = Microseconds(1 << 32);
/// 30-second entry/exit threshold for the wrap state machine.
const WRAP_THRESHOLD: Microseconds = Microseconds(30 * Microseconds::SECOND.0);
/// Number of samples before computing a drift correction.
const DRIFT_MAX_SAMPLES: i64 = 1000;
/// Maximum drift before overdrift adjusts the time base (5 ms).
const DRIFT_MAX_VALUE: Microseconds = Microseconds(5000);

/// TSBPD state needed for group synchronisation.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct GroupTimeBase {
    /// Local time base.
    pub time_base: Timestamp,
    /// Whether the timer is mid wrap-transition.
    pub wrap_period: bool,
    /// Current drift correction.
    pub drift: Microseconds,
}

/// Computes TSBPD delivery times for received packets.
#[derive(Clone, Debug)]
pub struct Timer {
    delay: Microseconds,
    time_base: Timestamp,

    drift_enabled: bool,
    drift_sum: Microseconds,
    drift_count: i64,
    drift_offset: Microseconds,
    first_rtt: Option<i64>,

    wrap_period: bool,
    wrap_offset: Microseconds,
}

impl Timer {
    /// Creates a timer with the given delay (latency) and time base. `time_base`
    /// is the local time corresponding to sender timestamp 0.
    pub fn new(delay: Microseconds, time_base: Timestamp) -> Timer {
        Timer {
            delay,
            time_base,
            drift_enabled: true,
            drift_sum: Microseconds(0),
            drift_count: 0,
            drift_offset: Microseconds(0),
            first_rtt: None,
            wrap_period: false,
            wrap_offset: Microseconds(0),
        }
    }

    /// Enables or disables drift correction (`SRTO_DRIFTTRACER`).
    pub fn set_drift_enabled(&mut self, enabled: bool) {
        self.drift_enabled = enabled;
    }

    /// Computes when a packet with the given timestamp should be delivered.
    pub fn delivery_time(&self, pkt_timestamp: u32) -> Timestamp {
        let mut offset = self.wrap_offset;
        // During the wrap period, small timestamps (≤ 60 s) have already wrapped
        // past 0 and need per-packet carryover.
        if self.wrap_period && Microseconds(pkt_timestamp as i64) <= TWO_WRAP_THRESHOLD {
            offset = offset + TIMESTAMP_WRAP;
        }
        let full_ts = offset + Microseconds(pkt_timestamp as i64);
        self.time_base.add(full_ts + self.delay + self.drift_offset)
    }

    /// Returns `true` if a packet with the given timestamp is due by `now`.
    pub fn is_ready(&self, pkt_timestamp: u32, now: Timestamp) -> bool {
        !now.before(self.delivery_time(pkt_timestamp))
    }

    /// Drives the wrap-around state machine; call for every received data
    /// packet.
    pub fn update_wrap(&mut self, pkt_timestamp: u32) {
        let ts = Microseconds(pkt_timestamp as i64);
        if !self.wrap_period {
            if ts > MAX_TIMESTAMP - WRAP_THRESHOLD {
                self.wrap_period = true;
            }
        } else if ts >= WRAP_THRESHOLD && ts <= TWO_WRAP_THRESHOLD {
            self.wrap_period = false;
            self.wrap_offset = self.wrap_offset + TIMESTAMP_WRAP;
        }
    }

    /// Processes a data-packet arrival for drift correction.
    ///
    /// `rtt_sample` is the current RTT estimate in microseconds, or `None` if
    /// unavailable. Drift is `arrival - expected - (rtt - first_rtt)/2`, the RTT
    /// delta compensating for one-way path-delay changes.
    pub fn on_ack(
        &mut self,
        pkt_timestamp: u32,
        local_recv_time: Timestamp,
        rtt_sample: Option<i64>,
    ) {
        if !self.drift_enabled {
            return;
        }

        // Remember the first RTT sample (any value, even from keepalive).
        if self.first_rtt.is_none() {
            self.first_rtt = Some(rtt_sample.unwrap_or(-1));
        }

        let mut offset = self.wrap_offset;
        if self.wrap_period && Microseconds(pkt_timestamp as i64) <= TWO_WRAP_THRESHOLD {
            offset = offset + TIMESTAMP_WRAP;
        }
        let full_ts = offset + Microseconds(pkt_timestamp as i64);
        let expected_arrival = self.time_base.add(full_ts);

        // RTT delta compensation: (rtt - first_rtt) / 2.
        let rtt_delta = match (rtt_sample, self.first_rtt) {
            (Some(rtt), Some(first)) if rtt >= 0 && first >= 0 => {
                Microseconds((rtt - first) / 2)
            }
            _ => Microseconds(0),
        };

        let drift = local_recv_time.sub(expected_arrival) - rtt_delta;
        self.drift_sum = self.drift_sum + drift;
        self.drift_count += 1;

        if self.drift_count >= DRIFT_MAX_SAMPLES {
            let mut avg_drift = Microseconds(self.drift_sum.0 / self.drift_count);
            self.drift_sum = Microseconds(0);
            self.drift_count = 0;

            // Overdrift: absorb ±5 ms into the time base.
            if avg_drift > DRIFT_MAX_VALUE {
                self.time_base = self.time_base.add(DRIFT_MAX_VALUE);
                avg_drift = avg_drift - DRIFT_MAX_VALUE;
            } else if avg_drift < -DRIFT_MAX_VALUE {
                self.time_base = self.time_base.add(-DRIFT_MAX_VALUE);
                avg_drift = avg_drift + DRIFT_MAX_VALUE;
            }
            self.drift_offset = avg_drift;
        }
    }

    /// Updates the time base (called during connection setup to sync clocks).
    pub fn set_time_base(&mut self, time_base: Timestamp) {
        self.time_base = time_base;
    }

    /// Updates the TSBPD delay.
    pub fn set_delay(&mut self, delay: Microseconds) {
        self.delay = delay;
    }

    /// Returns the configured TSBPD delay.
    pub fn delay(&self) -> Microseconds {
        self.delay
    }

    /// Returns the current drift correction.
    pub fn drift_offset(&self) -> Microseconds {
        self.drift_offset
    }

    /// Extracts the timebase, wrap state, and drift for group synchronisation.
    pub fn internal_time_base(&self) -> GroupTimeBase {
        GroupTimeBase {
            time_base: self.time_base,
            wrap_period: self.wrap_period,
            drift: self.drift_offset,
        }
    }

    /// Synchronises this timer's timebase and drift to a group member's values.
    pub fn apply_group_drift(&mut self, tb: GroupTimeBase) {
        self.time_base = tb.time_base;
        self.wrap_period = tb.wrap_period;
        self.drift_offset = tb.drift;
    }

    /// Adopts the group's full TSBPD reference (for a newly joined member),
    /// without resetting the drift accumulator.
    pub fn apply_group_time(&mut self, tb: GroupTimeBase, delay: Microseconds) {
        self.time_base = tb.time_base;
        self.wrap_period = tb.wrap_period;
        self.delay = delay;
        self.drift_offset = tb.drift;
    }
}

/// `60 s` — twice the wrap threshold, the carryover cut-off.
const TWO_WRAP_THRESHOLD: Microseconds = Microseconds(2 * WRAP_THRESHOLD.0);

#[cfg(test)]
mod tests;
