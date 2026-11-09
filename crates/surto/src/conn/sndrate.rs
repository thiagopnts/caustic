//! Send-rate estimation over completed 100 ms windows.
//!
//! Fresh sends accumulate packet and byte counts. Periodic ticks drain those
//! counts and advance the circular window using injected timestamps, so the
//! estimated rate is independent of the tick cadence.

use crate::clock::{Microseconds, Timestamp};

/// Ten 100 ms windows = one second total.
pub(crate) const SND_RATE_NUM_SLOTS: usize = 10;
/// Width of one accumulation window.
pub(crate) const SND_RATE_WINDOW: Microseconds = Microseconds(100_000);

/// Packets and bytes accumulated within a single 100 ms window.
#[derive(Clone, Copy, Default)]
struct SndRateSlot {
    packets: i64,
    bytes: i64,
}

/// A circular-buffer send-rate estimator.
#[derive(Default)]
pub(crate) struct SndRateEstimator {
    slots: [SndRateSlot; SND_RATE_NUM_SLOTS],
    /// Index of the current accumulation slot (not counted in `get_rate`).
    cur_slot: usize,
    /// Number of slots filled so far (caps at `SND_RATE_NUM_SLOTS`).
    filled: usize,
    /// Start time of the current slot; zero until initialization.
    slot_time: Timestamp,
    /// Samples waiting to be drained into the current slot.
    accum_pkts: i64,
    accum_bytes: i64,
    /// Whether the initial window has been seeded.
    rate_est_init: bool,
}

impl SndRateEstimator {
    /// Adds fresh-send packet and payload-byte counts to the pending window.
    pub(crate) fn record(&mut self, pkts: i64, bytes: i64) {
        self.accum_pkts += pkts;
        self.accum_bytes += bytes;
    }

    /// Resets the estimator with `now` as the first slot's start time.
    pub(crate) fn init(&mut self, now: Timestamp) {
        self.cur_slot = 0;
        self.filled = 0;
        self.slot_time = now;
        self.slots = [SndRateSlot::default(); SND_RATE_NUM_SLOTS];
        self.accum_pkts = 0;
        self.accum_bytes = 0;
    }

    /// Advances to the next cleared slot and updates the slot count and clock.
    fn advance(&mut self) {
        self.cur_slot = (self.cur_slot + 1) % SND_RATE_NUM_SLOTS;
        self.slots[self.cur_slot] = SndRateSlot::default();
        if self.filled < SND_RATE_NUM_SLOTS {
            self.filled += 1;
        }
        self.slot_time = self.slot_time.add(SND_RATE_WINDOW);
    }

    /// Drains pending samples into the current slot, then advances elapsed windows.
    /// Samples belong to the slot that was current when they were recorded.
    pub(crate) fn rotate(&mut self, now: Timestamp) {
        // Drain accumulators into the CURRENT (old) slot, before any advance.
        self.slots[self.cur_slot].packets += self.accum_pkts;
        self.slots[self.cur_slot].bytes += self.accum_bytes;
        self.accum_pkts = 0;
        self.accum_bytes = 0;

        if self.slot_time.is_zero() {
            self.slot_time = now;
            return;
        }
        while now.sub(self.slot_time).get() >= SND_RATE_WINDOW.get() {
            self.advance();
        }
    }

    /// Lazily initializes the estimator, then rotates its windows.
    pub(crate) fn rotate_lazy(&mut self, now: Timestamp) {
        if !self.rate_est_init {
            self.init(now);
            self.rate_est_init = true;
        }
        self.rotate(now);
    }

    /// Returns `(packets/sec, bytes/sec)` averaged over up to nine completed slots.
    ///
    /// Returns `(0, 0)` before any slot completes. The current accumulating slot is
    /// excluded; a single filled slot is scaled by ten.
    pub(crate) fn get_rate(&self) -> (i64, i64) {
        if self.filled == 0 {
            return (0, 0);
        }

        let count = self.filled.min(SND_RATE_NUM_SLOTS - 1);
        let scale = SND_RATE_NUM_SLOTS as i64; // 1s / 100ms

        if count == 0 {
            // Only one slot filled and still accumulating: use it directly.
            let s = self.slots[self.cur_slot];
            if s.packets == 0 {
                return (0, 0);
            }
            return (s.packets * scale, s.bytes * scale);
        }

        // Sum the previous `count` completed slots, excluding the current one.
        let mut total_pkts = 0i64;
        let mut total_bytes = 0i64;
        for i in 1..=count {
            let idx = (self.cur_slot + SND_RATE_NUM_SLOTS - i) % SND_RATE_NUM_SLOTS;
            total_pkts += self.slots[idx].packets;
            total_bytes += self.slots[idx].bytes;
        }

        // rate = total / (count * 100ms) = total * 10 / count (integer division).
        (
            total_pkts * scale / count as i64,
            total_bytes * scale / count as i64,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ts(us: i64) -> Timestamp {
        Timestamp(us)
    }

    #[test]
    fn empty_estimator_is_zero() {
        let e = SndRateEstimator::default();
        assert_eq!(e.get_rate(), (0, 0));
    }

    #[test]
    fn single_window_scales_to_per_second() {
        // 100 packets of 1000 bytes in the first 100 ms window.
        let mut e = SndRateEstimator::default();
        let t0 = ts(1_000_000);
        e.init(t0);
        for _ in 0..100 {
            e.record(1, 1000);
        }
        // Advance one window (150 ms elapsed).
        e.rotate(ts(1_000_000 + 150_000));
        let (pps, bps) = e.get_rate();
        // 100 pkt / 100 ms -> 1000 pps; 100_000 B / 100 ms -> 1_000_000 Bps.
        assert_eq!(pps, 1000);
        assert_eq!(bps, 1_000_000);
    }

    #[test]
    fn averages_five_windows() {
        let mut e = SndRateEstimator::default();
        let t0 = ts(0).add(Microseconds(5_000_000));
        e.init(t0);
        for w in 0..5 {
            e.record(200, 200_000);
            e.rotate(t0.add(Microseconds((w + 1) * SND_RATE_WINDOW.get())));
        }
        let (pps, bps) = e.get_rate();
        // 200 pkt per 100 ms window -> 2000 pps; 200_000 B -> 2_000_000 Bps.
        assert_eq!(pps, 2000);
        assert_eq!(bps, 2_000_000);
    }

    #[test]
    fn wrap_around_uses_last_nine_slots() {
        let mut e = SndRateEstimator::default();
        let t0 = ts(10_000_000);
        e.init(t0);
        // Fill more than ten slots; each completed slot holds 10 pkts / 5000 B.
        for w in 0..15 {
            e.record(10, 5000);
            e.rotate(t0.add(Microseconds((w + 1) * SND_RATE_WINDOW.get())));
        }
        let (pps, bps) = e.get_rate();
        // 9 completed slots × 10 pkts = 90 over 0.9 s -> 100 pps.
        assert_eq!(pps, 100);
        assert_eq!(bps, 50_000);
    }

    #[test]
    fn single_filled_slot_fallback() {
        // count == 0 path: exactly one slot filled (the completed slot 0).
        let mut e = SndRateEstimator::default();
        let t0 = ts(2_000_000);
        e.init(t0);
        e.record(50, 25_000);
        e.rotate(t0); // drains into slot 0, no advance (delta 0)
        e.advance(); // filled becomes 1, current slot is now 1 (empty)
        let (pps, bps) = e.get_rate();
        // 50 pkt / 100 ms -> 500 pps; 25_000 B -> 250_000 Bps.
        assert_eq!(pps, 500);
        assert_eq!(bps, 250_000);
    }

    #[test]
    fn rotate_lazy_seeds_then_rotates() {
        let mut e = SndRateEstimator::default();
        let t0 = ts(3_000_000);
        // No init: rotate_lazy seeds slot_time from the first now.
        e.record(7, 700);
        e.rotate_lazy(t0);
        assert!(!e.slot_time.is_zero());
        assert_eq!(e.get_rate(), (0, 0)); // nothing completed yet
    }

    #[test]
    fn large_time_jump_advances_multiple_slots() {
        let mut e = SndRateEstimator::default();
        let t0 = ts(4_000_000);
        e.init(t0);
        e.record(5, 500);
        // Jump 500 ms ahead -> 5 windows.
        e.rotate(t0.add(Microseconds(500_000)));
        assert!(e.filled >= 5);
    }
}
