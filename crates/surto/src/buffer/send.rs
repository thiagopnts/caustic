//! Send buffer: a ring of sent packets awaiting acknowledgement.

use super::{mark_retransmitted, next_pow2};
use crate::clock::{Microseconds, Timestamp};
use crate::packet::Packet;
use crate::seq::Number;

/// One slot in the send buffer.
#[derive(Clone, Default)]
struct SendEntry {
    pkt: Packet,
    /// Whether this slot holds a valid packet.
    used: bool,
    /// When the packet was pushed.
    sent_at: Timestamp,
    /// Last retransmission time (zero = never retransmitted).
    rexmit_time: Timestamp,
    /// Per-message TTL in nanoseconds (0 = none, from `MsgCtrl`).
    msg_ttl: i64,
}

/// A ring buffer for sent packets awaiting ACK.
///
/// Supports O(1) insertion, ACK processing (advancing the base pointer), and
/// NAK-based retransmission lookup. Capacity is rounded up to a power of two so
/// a sequence number maps to a slot with a single mask.
pub struct SendBuffer {
    entries: Vec<SendEntry>,
    /// `capacity - 1`, for fast modulo.
    mask: usize,
    /// Sequence number tracked at the head of the unacked window.
    start_seq: Number,
    /// Next sequence number to be inserted.
    next_seq: Number,
    /// Number of used entries (unacked packets).
    size: usize,
    /// Number of live entries carrying a per-message TTL (`msg_ttl > 0`), so the
    /// connection's periodic TTL-expiry scan can be skipped once none remain.
    ttl_count: usize,
}

impl SendBuffer {
    /// Creates a send buffer with the given capacity (rounded up to the next
    /// power of two) starting at `initial_seq`.
    pub fn new(capacity: usize, initial_seq: Number) -> SendBuffer {
        let cap2 = next_pow2(capacity);
        SendBuffer {
            entries: vec![SendEntry::default(); cap2],
            mask: cap2 - 1,
            start_seq: initial_seq,
            next_seq: initial_seq,
            size: 0,
            ttl_count: 0,
        }
    }

    #[inline]
    fn slot(&self, s: Number) -> usize {
        (s.value() as usize) & self.mask
    }

    /// Adds a packet to the buffer, recording its send time. Returns `false`
    /// if the buffer is full.
    pub fn push(&mut self, pkt: Packet, sent_at: Timestamp) -> bool {
        if self.size >= self.entries.len() {
            return false;
        }

        let idx = self.slot(self.next_seq);
        self.entries[idx] = SendEntry {
            pkt,
            used: true,
            sent_at,
            ..SendEntry::default()
        };
        self.next_seq = self.next_seq.inc();
        self.size += 1;
        true
    }

    /// Atomically adds multiple packets, all stamped with the same send time.
    /// Returns `false` (inserting nothing) if there is not enough space for
    /// every packet — all fragments of a multi-packet message go in together.
    pub fn push_batch(&mut self, pkts: Vec<Packet>, sent_at: Timestamp) -> bool {
        if self.size + pkts.len() > self.entries.len() {
            return false;
        }

        for pkt in pkts {
            let idx = self.slot(self.next_seq);
            self.entries[idx] = SendEntry {
                pkt,
                used: true,
                sent_at,
                ..SendEntry::default()
            };
            self.next_seq = self.next_seq.inc();
            self.size += 1;
        }
        true
    }

    /// Acknowledges all packets up to (but not including) `ack_seq`, releasing
    /// them. Returns the number of newly acknowledged packets.
    pub fn ack(&mut self, ack_seq: Number) -> usize {
        let mut count = 0;
        while self.start_seq.less_than(ack_seq) && self.size > 0 {
            let idx = self.slot(self.start_seq);
            if self.entries[idx].used {
                if self.entries[idx].msg_ttl > 0 {
                    self.ttl_count = self.ttl_count.saturating_sub(1);
                }
                self.entries[idx] = SendEntry::default();
                count += 1;
                self.size -= 1;
            }
            self.start_seq = self.start_seq.inc();
        }
        count
    }

    /// Returns true if `seq_no` is within the live `[start_seq, next_seq)`
    /// window.
    #[inline]
    fn in_range(&self, s: Number) -> bool {
        !(s.less_than(self.start_seq) || self.next_seq.less_than_or_equal(s))
    }

    /// Returns true if `s` still holds a live (unacked, undropped) packet. Used
    /// by the transmit path to discard queued clones whose buffer entry was
    /// cleared (TTL/too-late drop or ACK) while they waited behind the pacer.
    #[inline]
    pub fn contains(&self, s: Number) -> bool {
        self.in_range(s) && self.entries[self.slot(s)].used
    }

    /// Whether any live entry carries a per-message TTL. When false, the periodic
    /// TTL-expiry scan can be skipped entirely.
    #[inline]
    pub fn has_ttl(&self) -> bool {
        self.ttl_count > 0
    }

    /// Retrieves packets for retransmission based on a loss list. Returns
    /// cloned packets (marked retransmitted) that the caller owns.
    pub fn nak(&self, loss_seqs: &[u32]) -> Vec<Packet> {
        let mut retransmit = Vec::with_capacity(loss_seqs.len());
        for &seq_no in loss_seqs {
            let s = Number::new(seq_no);
            if !self.in_range(s) {
                continue;
            }
            let idx = (seq_no as usize) & self.mask;
            if self.entries[idx].used {
                let mut clone = self.entries[idx].pkt.clone();
                mark_retransmitted(&mut clone);
                retransmit.push(clone);
            }
        }
        retransmit
    }

    /// Retrieves packets for retransmission with a timing gate that prevents
    /// re-retransmission within one RTT of the last retransmit for each packet.
    ///
    /// A packet is skipped if it was retransmitted more recently than
    /// `now - (rtt - 4*rtt_var)`. The gate is clamped to be non-negative.
    pub fn nak_timed(
        &mut self,
        loss_seqs: &[u32],
        now: Timestamp,
        rtt: Microseconds,
        rtt_var: Microseconds,
    ) -> Vec<Packet> {
        // time_nak = now - (SRTT - 4*RTTVar); a packet's last rexmit time must
        // be strictly before time_nak to be eligible again.
        let mut gate = Microseconds(rtt.0 - 4 * rtt_var.0);
        if gate.0 < 0 {
            gate = Microseconds(0);
        }
        let time_nak = now.add(-gate);

        let mut retransmit = Vec::with_capacity(loss_seqs.len());
        for &seq_no in loss_seqs {
            let s = Number::new(seq_no);
            if !self.in_range(s) {
                continue;
            }
            let idx = (seq_no as usize) & self.mask;
            if !self.entries[idx].used {
                continue;
            }
            // Skip if last rexmit was at-or-after time_nak (too recent).
            let rexmit = self.entries[idx].rexmit_time;
            if !rexmit.is_zero() && !rexmit.before(time_nak) {
                continue;
            }

            let mut clone = self.entries[idx].pkt.clone();
            mark_retransmitted(&mut clone);
            retransmit.push(clone);
            self.entries[idx].rexmit_time = now;
        }
        retransmit
    }

    /// Retrieves a packet by sequence number for retransmission, returning a
    /// clone the caller owns.
    pub fn get(&self, seq_no: Number) -> Option<Packet> {
        if !self.in_range(seq_no) {
            return None;
        }
        let idx = self.slot(seq_no);
        if !self.entries[idx].used {
            return None;
        }
        Some(self.entries[idx].pkt.clone())
    }

    /// Returns the number of unacknowledged packets in the buffer.
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Returns the total buffer capacity.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len()
    }

    /// Returns the number of free slots.
    #[inline]
    pub fn available(&self) -> usize {
        self.entries.len() - self.size
    }

    /// Returns the oldest unacknowledged sequence number.
    #[inline]
    pub fn start_seq(&self) -> Number {
        self.start_seq
    }

    /// Returns the next sequence number to be used for insertion.
    #[inline]
    pub fn next_seq(&self) -> Number {
        self.next_seq
    }

    /// Aligns the next send sequence with the group's shared sequence space.
    /// Returns `true` when applied.
    ///
    /// An empty buffer can adopt any sequence. With packets in flight, reject
    /// backward jumps and jumps beyond half the wrapping sequence space to avoid
    /// reusing numbers already assigned to buffered packets.
    pub fn override_next_seq(&mut self, next_seq: Number) -> bool {
        if self.size == 0 {
            self.start_seq = next_seq;
            self.next_seq = next_seq;
            true
        } else if self.next_seq.distance(next_seq) < 0 {
            false
        } else {
            self.next_seq = next_seq;
            true
        }
    }

    /// Returns the send timestamp of the oldest unacked packet, or zero if the
    /// buffer is empty.
    pub fn oldest_send_time(&self) -> Timestamp {
        if self.size == 0 {
            return Timestamp(0);
        }
        let idx = self.slot(self.start_seq);
        self.entries[idx].sent_at
    }

    /// Drops (releases) packets from `start_seq` up to (but not including)
    /// `up_to`, used for too-late drops where the sender gives up on
    /// retransmission. Returns the number of dropped packets.
    pub fn drop_until(&mut self, up_to: Number) -> usize {
        let mut count = 0;
        while self.start_seq.less_than(up_to) && self.size > 0 {
            let idx = self.slot(self.start_seq);
            if self.entries[idx].used {
                if self.entries[idx].msg_ttl > 0 {
                    self.ttl_count = self.ttl_count.saturating_sub(1);
                }
                self.entries[idx] = SendEntry::default();
                count += 1;
                self.size -= 1;
            }
            self.start_seq = self.start_seq.inc();
        }
        count
    }

    /// Returns cloned packets (marked retransmitted) for all unacknowledged
    /// entries, used for `LATEREXMIT` blind retransmission on RTO when the loss
    /// list is empty.
    pub fn get_all_unacked(&self) -> Vec<Packet> {
        if self.size == 0 {
            return Vec::new();
        }
        let mut pkts = Vec::with_capacity(self.size);
        let mut s = self.start_seq;
        while s.less_than(self.next_seq) {
            let idx = self.slot(s);
            if self.entries[idx].used {
                let mut clone = self.entries[idx].pkt.clone();
                mark_retransmitted(&mut clone);
                pkts.push(clone);
            }
            s = s.inc();
        }
        pkts
    }

    /// Drops packets whose per-message TTL has expired. Returns the inclusive
    /// `[first, last]` sequence-number ranges that were dropped, as a list of
    /// maximal contiguous runs — TTL drop can release interior entries and leave
    /// holes, so the caller must emit one DROPREQ per run rather than a single
    /// span (a span would tell the receiver to skip live packets in the gaps).
    /// The total dropped count is the sum of the run lengths. `msg_ttl` is in
    /// nanoseconds; timestamps are in microseconds.
    pub fn drop_expired_ttl(&mut self, now: Timestamp) -> Vec<(u32, u32)> {
        let mut runs: Vec<(u32, u32)> = Vec::new();
        let mut run: Option<(u32, u32)> = None;
        let mut s = self.start_seq;
        while s.less_than(self.next_seq) {
            let idx = self.slot(s);
            let e = &self.entries[idx];
            let mut dropped_now = false;
            if e.used && e.msg_ttl > 0 {
                let elapsed = now.0 - e.sent_at.0;
                if elapsed > e.msg_ttl / 1000 {
                    self.entries[idx] = SendEntry::default();
                    self.size -= 1;
                    self.ttl_count = self.ttl_count.saturating_sub(1);
                    dropped_now = true;
                }
            }
            if dropped_now {
                // Consecutive iterations step the sequence by one, so adjacent
                // drops extend the current run; a non-dropped slot (live packet
                // or a pre-existing hole) closes it.
                match &mut run {
                    Some((_, end)) => *end = s.value(),
                    None => run = Some((s.value(), s.value())),
                }
            } else if let Some(r) = run.take() {
                runs.push(r);
            }
            s = s.inc();
        }
        if let Some(r) = run.take() {
            runs.push(r);
        }
        // Advance start_seq past any released entries at the front.
        while self.start_seq.less_than(self.next_seq) {
            let idx = self.slot(self.start_seq);
            if self.entries[idx].used {
                break;
            }
            self.start_seq = self.start_seq.inc();
        }
        runs
    }

    /// Sets the per-message TTL (nanoseconds) on the most recently pushed
    /// entry. Called immediately after [`push`](Self::push).
    pub fn set_msg_ttl(&mut self, ttl: i64) {
        if self.size == 0 {
            return;
        }
        let prev_seq = self.next_seq.dec();
        let idx = self.slot(prev_seq);
        if self.entries[idx].used && self.entries[idx].msg_ttl == 0 && ttl > 0 {
            self.entries[idx].msg_ttl = ttl;
            self.ttl_count += 1;
        }
    }

    /// Sets the per-message TTL (nanoseconds) on the last `n` pushed entries.
    /// Called after [`push_batch`](Self::push_batch) to associate one TTL with
    /// all fragments of a multi-packet message.
    pub fn set_msg_ttl_batch(&mut self, ttl: i64, n: usize) {
        if self.size == 0 || n == 0 {
            return;
        }
        for i in 0..n {
            let s = self.next_seq.sub((n - i) as u32);
            let idx = self.slot(s);
            if self.entries[idx].used && self.entries[idx].msg_ttl == 0 && ttl > 0 {
                self.entries[idx].msg_ttl = ttl;
                self.ttl_count += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::next_pow2;
    use crate::buffer::test_support::*;

    fn num(n: u32) -> Number {
        Number::new(n)
    }

    #[test]
    fn push_and_ack() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..10u32 {
            assert!(
                sb.push(data_pkt(i, i * 1000, "test"), Timestamp(0)),
                "push {i}"
            );
        }
        assert_eq!(sb.size(), 10);

        assert_eq!(sb.ack(num(5)), 5);
        assert_eq!(sb.size(), 5);
        assert_eq!(sb.start_seq(), num(5));

        assert_eq!(sb.ack(num(10)), 5);
        assert_eq!(sb.size(), 0);
    }

    #[test]
    fn full() {
        let mut sb = SendBuffer::new(4, num(0));
        for i in 0..4u32 {
            assert!(sb.push(data_pkt(i, 0, "x"), Timestamp(0)), "push {i}");
        }
        // Buffer should be full.
        assert!(!sb.push(data_pkt(4, 0, "x"), Timestamp(0)));

        // ACK one, then push should work.
        sb.ack(num(1));
        assert!(sb.push(data_pkt(4, 0, "x"), Timestamp(0)));
    }

    #[test]
    fn nak() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..10u32 {
            sb.push(data_pkt(i, i, "data"), Timestamp(0));
        }

        let retransmit = sb.nak(&[3, 5, 7]);
        assert_eq!(retransmit.len(), 3);
        for p in &retransmit {
            assert!(is_retransmitted(p));
        }

        // Out-of-range sequences are ignored.
        assert_eq!(sb.nak(&[100, 200]).len(), 0);
    }

    #[test]
    fn get() {
        let mut sb = SendBuffer::new(64, num(10));
        sb.push(data_pkt(10, 1000, "hello"), Timestamp(0));

        let got = sb.get(num(10)).expect("get failed");
        assert_eq!(payload(&got), "hello");

        assert!(sb.get(num(99)).is_none());
    }

    #[test]
    fn available() {
        let mut sb = SendBuffer::new(8, num(0));
        assert_eq!(sb.available(), 8);
        sb.push(data_pkt(0, 0, "x"), Timestamp(0));
        assert_eq!(sb.available(), 7);
    }

    /// Total dropped count = sum of run lengths.
    fn run_total(runs: &[(u32, u32)]) -> u32 {
        runs.iter().map(|(a, b)| b - a + 1).sum()
    }

    #[test]
    fn drop_expired_ttl_basic() {
        let mut sb = SendBuffer::new(64, num(0));
        let sent_at = Timestamp(1000);
        for i in 0..5u32 {
            sb.push(data_pkt(i, i * 100, "ttl-data"), sent_at);
        }
        // Set per-message TTL on packets 1 and 3 (100ms = 100_000_000 ns).
        sb.entries[1 & sb.mask].msg_ttl = 100_000_000;
        sb.entries[3 & sb.mask].msg_ttl = 100_000_000;

        // Before expiry (50ms after sent_at): nothing dropped.
        assert_eq!(sb.drop_expired_ttl(Timestamp(51_000)), vec![]);

        // After expiry (elapsed > 100_000us): packets 1 and 3 drop. They are
        // non-adjacent (packet 2 is still live), so they form two separate runs.
        assert_eq!(
            sb.drop_expired_ttl(Timestamp(101_001)),
            vec![(1, 1), (3, 3)]
        );
        assert_eq!(sb.size(), 3);
    }

    #[test]
    fn drop_expired_ttl_no_ttl() {
        let mut sb = SendBuffer::new(64, num(0));
        let sent_at = Timestamp(1000);
        for i in 0..5u32 {
            sb.push(data_pkt(i, i * 100, "no-ttl"), sent_at);
        }
        assert_eq!(sb.drop_expired_ttl(Timestamp(10_000_000)), vec![]);
        assert_eq!(sb.size(), 5);
    }

    #[test]
    fn drop_expired_ttl_advances_start_seq() {
        let mut sb = SendBuffer::new(64, num(0));
        let sent_at = Timestamp(1000);
        for i in 0..4u32 {
            sb.push(data_pkt(i, i * 100, "data"), sent_at);
        }
        sb.entries[0].msg_ttl = 50_000_000;
        sb.entries[1 & sb.mask].msg_ttl = 50_000_000;

        // Packets 0 and 1 are adjacent at the front, so one contiguous run.
        let runs = sb.drop_expired_ttl(Timestamp(51_001));
        assert_eq!(runs, vec![(0, 1)]);
        assert_eq!(run_total(&runs), 2);
        // StartSeq advances past the dropped packets at the front.
        assert_eq!(sb.start_seq(), num(2));
    }

    #[test]
    fn set_msg_ttl() {
        let mut sb = SendBuffer::new(64, num(0));
        sb.push(data_pkt(0, 100, "msg"), Timestamp(1000));
        let ttl = 200_000_000i64;
        sb.set_msg_ttl(ttl);
        assert_eq!(sb.entries[0].msg_ttl, ttl);
    }

    #[test]
    fn set_msg_ttl_empty() {
        let mut sb = SendBuffer::new(64, num(0));
        // Should not panic on an empty buffer.
        sb.set_msg_ttl(100_000);
    }

    #[test]
    fn push_batch_success() {
        let mut sb = SendBuffer::new(16, num(0));
        let pkts: Vec<_> = (0..4u32).map(|i| data_pkt(i, i * 100, "batch")).collect();

        assert!(sb.push_batch(pkts, Timestamp(5000)));
        assert_eq!(sb.size(), 4);
        assert_eq!(sb.next_seq(), num(4));

        for i in 0..4u32 {
            let p = sb.get(num(i)).unwrap_or_else(|| panic!("get {i}"));
            assert_eq!(payload(&p), "batch");
        }
    }

    #[test]
    fn push_batch_insufficient_space() {
        let mut sb = SendBuffer::new(4, num(0));
        for i in 0..3u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(0));
        }
        let pkts = vec![data_pkt(3, 0, "a"), data_pkt(4, 0, "b")];
        assert!(!sb.push_batch(pkts, Timestamp(1000)));
        // Buffer state unchanged (atomic failure).
        assert_eq!(sb.size(), 3);
    }

    #[test]
    fn nak_timed() {
        let mut sb = SendBuffer::new(64, num(0));
        let sent_at = Timestamp(1000);
        for i in 0..5u32 {
            sb.push(data_pkt(i, i * 100, "timed"), sent_at);
        }
        let rtt = Microseconds(10000);
        let rtt_var = Microseconds(1000);
        // gate = 10000 - 4000 = 6000; time_nak = now - 6000.

        let now = Timestamp(20000);
        let loss = [0, 1, 2, 3, 4];
        let r1 = sb.nak_timed(&loss, now, rtt, rtt_var);
        assert_eq!(r1.len(), 5);
        for p in &r1 {
            assert!(is_retransmitted(p));
        }

        // Immediate retry at same time — all gated out.
        assert_eq!(sb.nak_timed(&loss, now, rtt, rtt_var).len(), 0);

        // Advance past the gate (now2 - 6000 > 20000).
        let now2 = Timestamp(27000);
        assert_eq!(sb.nak_timed(&loss, now2, rtt, rtt_var).len(), 5);
    }

    #[test]
    fn nak_timed_out_of_range() {
        let mut sb = SendBuffer::new(64, num(5));
        for i in 5..8u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(1000));
        }
        let r = sb.nak_timed(
            &[2, 3, 10, 100],
            Timestamp(20000),
            Microseconds(5000),
            Microseconds(500),
        );
        assert_eq!(r.len(), 0);
    }

    #[test]
    fn nak_timed_negative_gate() {
        let mut sb = SendBuffer::new(64, num(0));
        sb.push(data_pkt(0, 0, "x"), Timestamp(1000));
        // rtt - 4*rtt_var = 1000 - 4000 = -3000 => clamped to 0.
        let r = sb.nak_timed(
            &[0],
            Timestamp(5000),
            Microseconds(1000),
            Microseconds(1000),
        );
        assert_eq!(r.len(), 1);
    }

    #[test]
    fn nak_timed_unused_slot() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..3u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(1000));
        }
        sb.ack(num(1)); // seq 0 becomes unused/out-of-range

        let r = sb.nak_timed(
            &[0, 1],
            Timestamp(20000),
            Microseconds(5000),
            Microseconds(500),
        );
        assert_eq!(r.len(), 1); // only seq 1
    }

    #[test]
    fn next_seq() {
        let mut sb = SendBuffer::new(64, num(10));
        assert_eq!(sb.next_seq(), num(10));
        sb.push(data_pkt(10, 0, "x"), Timestamp(0));
        assert_eq!(sb.next_seq(), num(11));
        sb.push(data_pkt(11, 0, "y"), Timestamp(0));
        assert_eq!(sb.next_seq(), num(12));
    }

    #[test]
    fn override_next_seq_empty() {
        let mut sb = SendBuffer::new(64, num(0));
        assert!(sb.override_next_seq(num(100)));
        assert_eq!(sb.start_seq(), num(100));
        assert_eq!(sb.next_seq(), num(100));
    }

    #[test]
    fn override_next_seq_non_empty() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..3u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert!(sb.override_next_seq(num(100)));
        assert_eq!(sb.start_seq(), num(0)); // unchanged
        assert_eq!(sb.next_seq(), num(100));
    }

    #[test]
    fn override_next_seq_rejects_backward_in_flight() {
        // With committed packets, reject backward jumps and forward overshoots
        // past half the sequence space. The next sequence is five.
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..5u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert!(
            !sb.override_next_seq(num(2)),
            "backward jump must be rejected"
        );
        assert_eq!(sb.next_seq(), num(5), "next_seq unchanged on reject");
        // A forward jump is still accepted.
        assert!(sb.override_next_seq(num(9)));
        assert_eq!(sb.next_seq(), num(9));
    }

    #[test]
    fn oldest_send_time() {
        let mut sb = SendBuffer::new(64, num(0));
        assert_eq!(sb.oldest_send_time(), Timestamp(0));

        sb.push(data_pkt(0, 0, "a"), Timestamp(5000));
        sb.push(data_pkt(1, 0, "b"), Timestamp(6000));
        assert_eq!(sb.oldest_send_time(), Timestamp(5000));

        sb.ack(num(1));
        assert_eq!(sb.oldest_send_time(), Timestamp(6000));
    }

    #[test]
    fn drop_until() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..10u32 {
            sb.push(data_pkt(i, i * 100, "drop"), Timestamp(1000));
        }
        assert_eq!(sb.drop_until(num(5)), 5);
        assert_eq!(sb.size(), 5);
        assert_eq!(sb.start_seq(), num(5));

        assert_eq!(sb.drop_until(num(10)), 5);
        assert_eq!(sb.size(), 0);
    }

    #[test]
    fn drop_until_empty() {
        let mut sb = SendBuffer::new(64, num(0));
        assert_eq!(sb.drop_until(num(5)), 0);
    }

    #[test]
    fn get_all_unacked() {
        let mut sb = SendBuffer::new(64, num(0));
        assert!(sb.get_all_unacked().is_empty());

        for i in 0..5u32 {
            sb.push(data_pkt(i, i * 100, "unacked"), Timestamp(1000));
        }
        sb.ack(num(2));

        let result = sb.get_all_unacked();
        assert_eq!(result.len(), 3);
        for p in &result {
            assert!(is_retransmitted(p));
            assert_eq!(payload(p), "unacked");
        }
    }

    #[test]
    fn capacity() {
        assert_eq!(SendBuffer::new(10, num(0)).capacity(), 16);
        assert_eq!(SendBuffer::new(8, num(0)).capacity(), 8);
    }

    #[test]
    fn set_msg_ttl_batch() {
        let mut sb = SendBuffer::new(64, num(0));
        let pkts = vec![
            data_pkt(0, 0, "f1"),
            data_pkt(1, 100, "f2"),
            data_pkt(2, 200, "f3"),
        ];
        sb.push_batch(pkts, Timestamp(5000));

        let ttl = 500_000_000i64;
        sb.set_msg_ttl_batch(ttl, 3);
        for i in 0..3usize {
            assert_eq!(sb.entries[i & sb.mask].msg_ttl, ttl, "entry {i}");
        }
    }

    #[test]
    fn set_msg_ttl_batch_empty() {
        let mut sb = SendBuffer::new(64, num(0));
        sb.set_msg_ttl_batch(100_000, 3); // no panic
    }

    #[test]
    fn set_msg_ttl_batch_zero_n() {
        let mut sb = SendBuffer::new(64, num(0));
        sb.push(data_pkt(0, 0, "x"), Timestamp(1000));
        sb.set_msg_ttl_batch(100_000, 0); // no-op
        assert_eq!(sb.entries[0].msg_ttl, 0);
    }

    #[test]
    fn drop_until_with_unused_slots() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..5u32 {
            sb.push(data_pkt(i, 0, "x"), Timestamp(1000));
        }
        sb.ack(num(2)); // 0,1 become unused
        for i in 5..8u32 {
            sb.push(data_pkt(i, 0, "y"), Timestamp(2000));
        }
        assert_eq!(sb.drop_until(num(5)), 3); // drops 2,3,4
        assert_eq!(sb.start_seq(), num(5));
    }

    #[test]
    fn get_all_unacked_with_gaps() {
        let mut sb = SendBuffer::new(64, num(0));
        for i in 0..5u32 {
            sb.push(data_pkt(i, i * 100, "data"), Timestamp(1000));
        }
        // Clear slot for seq 1, simulating a TTL drop.
        let idx = 1 & sb.mask;
        sb.entries[idx] = SendEntry::default();
        sb.size -= 1;

        let result = sb.get_all_unacked();
        assert_eq!(result.len(), 4); // skips the gap
    }

    #[test]
    fn next_pow2_table() {
        let cases = [
            (0, 1),
            (1, 1),
            (2, 2),
            (3, 4),
            (4, 4),
            (5, 8),
            (7, 8),
            (8, 8),
            (9, 16),
            (100, 128),
            (1000, 1024),
            (8192, 8192),
        ];
        for (input, expected) in cases {
            assert_eq!(next_pow2(input), expected, "next_pow2({input})");
        }
    }
}
