//! Receive buffer: a ring of received packets reordered by sequence number,
//! with TSBPD-timed delivery, gap detection for NAK, and optional out-of-order
//! message reading.

use super::{next_pow2, pkt_message_number, pkt_order, pkt_position};
use crate::clock::Timestamp;
use crate::packet::{Packet, PacketPosition};
use crate::seq::Number;

/// State of a receive buffer slot.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum EntryState {
    /// Slot is empty (packet not received).
    #[default]
    Empty,
    /// Packet received, not yet read by the application.
    Available,
    /// Packet has been read by the application.
    Read,
    /// Packet has been dropped (e.g. via DROPREQ or too-late).
    Drop,
}

/// One slot in the receive buffer.
#[derive(Default)]
struct RecvEntry {
    pkt: Packet,
    state: EntryState,
    /// When the packet arrived (for TSBPD).
    #[allow(dead_code)]
    arrival_ts: Timestamp,
}

/// Calculates the TSBPD delivery time for a packet from its 32-bit SRT
/// timestamp, delegating wrap handling and drift correction to the TSBPD timer.
pub type DeliveryTimeFunc<'a> = dyn Fn(u32) -> Timestamp + 'a;

/// Outcome of inserting a packet into the [`RecvBuffer`].
#[derive(Clone, Copy, Default, Debug)]
pub struct InsertResult {
    /// Whether the packet was inserted.
    pub inserted: bool,
    /// Start of a newly detected gap (inclusive). Zero if no gap.
    pub gap_start: u32,
    /// End of a newly detected gap (inclusive). Zero if no gap.
    pub gap_end: u32,
}

impl InsertResult {
    /// Returns true if a gap was detected during insertion.
    #[inline]
    pub fn has_gap(self) -> bool {
        self.inserted && (self.gap_start != 0 || self.gap_end != 0)
    }
}

/// A ring buffer for received packets.
///
/// Supports O(1) insertion, sequential reading with TSBPD timing, and gap
/// detection for NAK generation.
pub struct RecvBuffer {
    entries: Vec<RecvEntry>,
    mask: usize,
    /// Oldest un-read sequence number.
    start_seq: Number,
    /// Highest sequence number received, plus one.
    max_seq: Number,
    /// Count of `Available` entries.
    size: usize,

    // Out-of-order message reading (message API mode only). Packets with
    // `order == false` can be read out of order when no in-order data is
    // available — used in file transfer mode.
    /// Count of stored packets with the `order` flag clear.
    num_out_of_order_pkts: i32,
    /// Buffer index of the first complete out-of-order message (-1 = none).
    first_readable_ooo: isize,
    /// True if message API mode (and thus OOO reading) is enabled.
    message_api: bool,

    /// Invoked when a packet is read, passing its SRT timestamp — used to
    /// update the TSBPD time base on read.
    on_read: Option<Box<dyn FnMut(u32) + Send>>,
    /// Invoked when an available packet is dropped, passing its SRT timestamp.
    on_drop: Option<Box<dyn FnMut(u32) + Send>>,
}

impl RecvBuffer {
    /// Creates a receive buffer with the given capacity (rounded up to the next
    /// power of two) starting at `initial_seq`.
    pub fn new(capacity: usize, initial_seq: Number) -> RecvBuffer {
        let cap2 = next_pow2(capacity);
        let mut entries = Vec::with_capacity(cap2);
        entries.resize_with(cap2, RecvEntry::default);
        RecvBuffer {
            entries,
            mask: cap2 - 1,
            start_seq: initial_seq,
            max_seq: initial_seq,
            size: 0,
            num_out_of_order_pkts: 0,
            first_readable_ooo: -1,
            message_api: false,
            on_read: None,
            on_drop: None,
        }
    }

    #[inline]
    fn slot(&self, s: Number) -> usize {
        (s.value() as usize) & self.mask
    }

    /// Enables or disables message API mode (out-of-order message reading).
    pub fn set_message_api(&mut self, enabled: bool) {
        self.message_api = enabled;
    }

    /// Sets a callback invoked when a packet is read, receiving the packet's
    /// SRT timestamp for TSBPD wrap tracking.
    pub fn set_on_read(&mut self, f: impl FnMut(u32) + Send + 'static) {
        self.on_read = Some(Box::new(f));
    }

    /// Sets a callback invoked when an available packet is dropped, receiving
    /// the packet's SRT timestamp for TSBPD wrap tracking.
    pub fn set_on_drop(&mut self, f: impl FnMut(u32) + Send + 'static) {
        self.on_drop = Some(Box::new(f));
    }

    /// Advances past any `Drop` or `Read` entries at the head of the buffer.
    fn release_filler_entries(&mut self) {
        // Don't advance past max_seq (the farthest received).
        while self.start_seq.less_than(self.max_seq) {
            let idx = self.slot(self.start_seq);
            let st = self.entries[idx].state;
            if st != EntryState::Drop && st != EntryState::Read {
                break;
            }
            self.entries[idx] = RecvEntry::default();
            self.start_seq = self.start_seq.inc();
        }
    }

    /// Adds a received packet to the buffer. The result reports whether the
    /// packet was inserted and whether a new gap (in `[max_seq, seq-1]`) was
    /// revealed.
    pub fn insert(&mut self, p: Packet, arrival_ts: Timestamp) -> InsertResult {
        let s = super::pkt_seq(&p);

        // Too old — already read past this.
        if s.less_than(self.start_seq) {
            return InsertResult::default();
        }

        // Too far ahead — would exceed capacity. One slot is reserved to
        // distinguish full from empty.
        let dist = self.start_seq.distance(s);
        if dist < 0 || dist as usize >= self.entries.len() - 1 {
            return InsertResult::default();
        }

        let idx = self.slot(s);

        // Duplicate check.
        if self.entries[idx].state != EntryState::Empty {
            return InsertResult::default();
        }

        // Detect a new gap: if this packet lands beyond max_seq (and we've
        // received at least one packet), `[max_seq, s-1]` is missing.
        let mut result = InsertResult {
            inserted: true,
            ..InsertResult::default()
        };
        if self.max_seq != self.start_seq && self.max_seq.less_than(s) {
            result.gap_start = self.max_seq.value();
            result.gap_end = s.dec().value();
        }

        let order = pkt_order(&p);
        self.entries[idx] = RecvEntry {
            pkt: p,
            state: EntryState::Available,
            arrival_ts,
        };
        self.size += 1;

        // Advance max_seq if this packet extends the range.
        let next = s.inc();
        if self.max_seq.less_than(next) || self.max_seq == self.start_seq {
            self.max_seq = next;
        }

        // If the packet may be read out of order (message API mode only).
        if self.message_api && !order {
            self.num_out_of_order_pkts += 1;
            self.on_insert_not_in_order_packet(idx);
        }

        result
    }

    /// Returns the next in-order packet, or `None` if it is not available.
    pub fn read_next(&mut self) -> Option<Packet> {
        let idx = self.slot(self.start_seq);
        if self.entries[idx].state != EntryState::Available {
            return None;
        }
        let entry = std::mem::take(&mut self.entries[idx]);
        self.start_seq = self.start_seq.inc();
        self.size -= 1;
        Some(entry.pkt)
    }

    /// Returns all packets forming the next complete message.
    ///
    /// For single-packet messages (`PP_SINGLE`), returns one packet. For
    /// multi-packet messages, waits until all packets from `PP_FIRST` through
    /// `PP_LAST` are contiguously available, then returns them.
    ///
    /// When message API mode is enabled and no in-order message is available,
    /// falls back to reading the first complete out-of-order message. OOO reads
    /// mark entries as `Read` but do not advance `start_seq`.
    pub fn read_message(&mut self) -> Option<Vec<Packet>> {
        let can_in_order = self.can_read_in_order();
        if !can_in_order && self.first_readable_ooo < 0 {
            return None;
        }
        if can_in_order {
            return self.read_message_in_order();
        }
        self.read_message_out_of_order()
    }

    /// Returns true if the head of the buffer has an available packet.
    fn can_read_in_order(&self) -> bool {
        let idx = self.slot(self.start_seq);
        self.entries[idx].state == EntryState::Available
    }

    /// Reads the next in-order message from the head, advancing `start_seq`.
    fn read_message_in_order(&mut self) -> Option<Vec<Packet>> {
        let idx = self.slot(self.start_seq);
        let pp = pkt_position(&self.entries[idx].pkt);

        // Single-packet message.
        if pp == PacketPosition::Single {
            if self.num_out_of_order_pkts > 0 && !pkt_order(&self.entries[idx].pkt) {
                self.num_out_of_order_pkts -= 1;
            }
            let entry = std::mem::take(&mut self.entries[idx]);
            self.start_seq = self.start_seq.inc();
            self.size -= 1;
            self.release_filler_entries();
            if self.message_api {
                self.update_first_readable_out_of_order();
            }
            return Some(vec![entry.pkt]);
        }

        // Multi-packet message: must start with PP_FIRST.
        if pp != PacketPosition::First {
            // Not the first packet of a message — skip this corrupted packet.
            if self.num_out_of_order_pkts > 0 && !pkt_order(&self.entries[idx].pkt) {
                self.num_out_of_order_pkts -= 1;
            }
            self.entries[idx] = RecvEntry::default();
            self.start_seq = self.start_seq.inc();
            self.size -= 1;
            self.release_filler_entries();
            if self.message_api {
                self.update_first_readable_out_of_order();
            }
            return None;
        }

        // Scan forward to find PP_LAST, verifying all packets are available and
        // share the same message number.
        let msg_no = pkt_message_number(&self.entries[idx].pkt);
        let mut s = self.start_seq;
        let mut count: usize = 0;
        loop {
            let si = self.slot(s);
            if self.entries[si].state != EntryState::Available {
                return None; // gap — message not complete yet
            }
            if pkt_message_number(&self.entries[si].pkt) != msg_no {
                // Different message number — corrupted sequence. Skip head.
                if self.num_out_of_order_pkts > 0 && !pkt_order(&self.entries[idx].pkt) {
                    self.num_out_of_order_pkts -= 1;
                }
                self.entries[idx] = RecvEntry::default();
                self.start_seq = self.start_seq.inc();
                self.size -= 1;
                self.release_filler_entries();
                if self.message_api {
                    self.update_first_readable_out_of_order();
                }
                return None;
            }
            count += 1;
            let pos = pkt_position(&self.entries[si].pkt);
            if pos == PacketPosition::Last || pos == PacketPosition::Single {
                break; // found the end
            }
            s = s.inc();
            if count > self.entries.len() {
                return None; // safety: prevent infinite loop
            }
        }

        // All packets available — consume them, advancing start_seq.
        let mut pkts = Vec::with_capacity(count);
        for _ in 0..count {
            let si = self.slot(self.start_seq);
            if self.num_out_of_order_pkts > 0 && !pkt_order(&self.entries[si].pkt) {
                self.num_out_of_order_pkts -= 1;
            }
            let entry = std::mem::take(&mut self.entries[si]);
            pkts.push(entry.pkt);
            self.start_seq = self.start_seq.inc();
            self.size -= 1;
        }

        self.release_filler_entries();
        if self.message_api {
            self.update_first_readable_out_of_order();
        }
        Some(pkts)
    }

    /// Reads a complete out-of-order message starting at `first_readable_ooo`.
    /// Packets are marked `Read` but `start_seq` is not advanced.
    fn read_message_out_of_order(&mut self) -> Option<Vec<Packet>> {
        if self.first_readable_ooo < 0 {
            return None;
        }
        let read_pos = self.first_readable_ooo as usize;

        let mut pkts: Vec<Packet> = Vec::with_capacity(8);
        let mut i = read_pos;
        loop {
            if self.entries[i].state != EntryState::Available {
                // Should not happen if first_readable_ooo is correct.
                self.first_readable_ooo = -1;
                return None;
            }

            let order = pkt_order(&self.entries[i].pkt);
            let pos = pkt_position(&self.entries[i].pkt);

            // Take the packet data out, marking the slot Read (not Empty —
            // start_seq is not advancing).
            let pkt = std::mem::take(&mut self.entries[i].pkt);
            self.entries[i].state = EntryState::Read;
            pkts.push(pkt);

            if self.num_out_of_order_pkts > 0 && !order {
                self.num_out_of_order_pkts -= 1;
            }
            self.size -= 1;

            if pos == PacketPosition::Last || pos == PacketPosition::Single {
                break;
            }

            if pkts.len() > self.entries.len() {
                self.first_readable_ooo = -1;
                return None;
            }
            i = (i + 1) & self.mask;
        }

        self.first_readable_ooo = -1;
        self.release_filler_entries();
        self.update_first_readable_out_of_order();
        Some(pkts)
    }

    /// Called when a packet with `order == false` is inserted; checks whether
    /// it completes a message readable out of order.
    fn on_insert_not_in_order_packet(&mut self, insert_pos: usize) {
        if self.num_out_of_order_pkts == 0 {
            return;
        }
        // If we already have a readable OOO message, defer the search until it
        // is read out.
        if self.first_readable_ooo >= 0 {
            return;
        }

        let pp = pkt_position(&self.entries[insert_pos].pkt);
        let msg_no = pkt_message_number(&self.entries[insert_pos].pkt);

        // Single-packet message: immediately readable.
        if pp == PacketPosition::Single {
            self.first_readable_ooo = insert_pos as isize;
            return;
        }

        // Find the last packet (expected to arrive last).
        let has_last = pp == PacketPosition::Last
            || self.scan_not_in_order_message_right(insert_pos, msg_no) >= 0;
        if !has_last {
            return;
        }

        // Find the first packet position.
        let first_pkt_pos = if pp == PacketPosition::First {
            insert_pos as isize
        } else {
            self.scan_not_in_order_message_left(insert_pos, msg_no)
        };
        if first_pkt_pos < 0 {
            return;
        }
        self.first_readable_ooo = first_pkt_pos;
    }

    /// Scans forward from `start_pos` for `PP_LAST` of the same message,
    /// returning the buffer index of the last packet, or -1.
    fn scan_not_in_order_message_right(&self, start_pos: usize, msg_no: u32) -> isize {
        let max_off = self.start_seq.distance(self.max_seq.dec());
        if max_off <= 0 {
            return -1;
        }
        let last_pos =
            (self.start_seq.value() as usize).wrapping_add(max_off as usize) & self.mask;
        if start_pos == last_pos {
            return -1;
        }

        let mut pos = start_pos;
        loop {
            pos = (pos + 1) & self.mask;
            let entry = &self.entries[pos];
            if entry.state != EntryState::Available {
                break;
            }
            if pkt_message_number(&entry.pkt) != msg_no {
                return -1;
            }
            let pp = pkt_position(&entry.pkt);
            if pp == PacketPosition::Last || pp == PacketPosition::Single {
                return pos as isize;
            }
            if pos == last_pos {
                break;
            }
        }
        -1
    }

    /// Scans backward from `start_pos` for `PP_FIRST` of the same message,
    /// returning the buffer index of the first packet, or -1.
    fn scan_not_in_order_message_left(&self, start_pos: usize, msg_no: u32) -> isize {
        let start_idx = self.slot(self.start_seq);
        if start_pos == start_idx {
            return -1;
        }

        let mut pos = start_pos;
        loop {
            pos = (pos + self.entries.len() - 1) & self.mask;
            let entry = &self.entries[pos];
            if entry.state != EntryState::Available {
                return -1;
            }
            if pkt_message_number(&entry.pkt) != msg_no {
                return -1;
            }
            let pp = pkt_position(&entry.pkt);
            if pp == PacketPosition::First || pp == PacketPosition::Single {
                return pos as isize;
            }
            if pos == start_idx {
                break;
            }
        }
        -1
    }

    /// Verifies that `first_readable_ooo` still points to a valid complete
    /// out-of-order message. Returns false if invalidated.
    fn check_first_readable_out_of_order(&self) -> bool {
        if self.num_out_of_order_pkts <= 0 || self.first_readable_ooo < 0 {
            return false;
        }
        if self.start_seq == self.max_seq {
            return false;
        }

        let max_off = self.start_seq.distance(self.max_seq);
        let end_pos =
            (self.start_seq.value() as usize).wrapping_add(max_off as usize) & self.mask;
        let mut msg_no: i64 = -1;

        let mut pos = self.first_readable_ooo as usize;
        while pos != end_pos {
            let entry = &self.entries[pos];
            if entry.state != EntryState::Available {
                return false;
            }
            if pkt_order(&entry.pkt) {
                return false;
            }
            let m = pkt_message_number(&entry.pkt) as i64;
            if msg_no == -1 {
                msg_no = m;
            } else if m != msg_no {
                return false;
            }
            let pp = pkt_position(&entry.pkt);
            if pp == PacketPosition::Last || pp == PacketPosition::Single {
                return true;
            }
            pos = (pos + 1) & self.mask;
        }
        false
    }

    /// Scans the buffer to find the earliest complete out-of-order message when
    /// `first_readable_ooo` is -1.
    fn update_first_readable_out_of_order(&mut self) {
        // Skip if in-order data is readable, there are no OOO packets, or a
        // position is already known.
        if self.can_read_in_order()
            || self.num_out_of_order_pkts <= 0
            || self.first_readable_ooo >= 0
        {
            return;
        }
        if self.start_seq == self.max_seq {
            return;
        }

        let mut ooo_remain = self.num_out_of_order_pkts;

        let max_off = self.start_seq.distance(self.max_seq);
        if max_off <= 0 {
            return;
        }
        let last_pos = (self.start_seq.value() as usize)
            .wrapping_add(max_off as usize - 1)
            & self.mask;

        let mut pos_first: isize = -1;
        let mut msg_no: i64 = -1;

        let mut pos = self.slot(self.start_seq);
        while ooo_remain > 0 {
            let entry = &self.entries[pos];

            if entry.state != EntryState::Available {
                pos_first = -1;
                msg_no = -1;
                if pos == last_pos {
                    break;
                }
                pos = (pos + 1) & self.mask;
                continue;
            }

            if pkt_order(&entry.pkt) {
                pos_first = -1;
                msg_no = -1;
                if pos == last_pos {
                    break;
                }
                pos = (pos + 1) & self.mask;
                continue;
            }

            ooo_remain -= 1;
            let pp = pkt_position(&entry.pkt);

            if pp == PacketPosition::First || pp == PacketPosition::Single {
                pos_first = pos as isize;
                msg_no = pkt_message_number(&entry.pkt) as i64;
            }

            if pkt_message_number(&entry.pkt) as i64 != msg_no {
                pos_first = -1;
                msg_no = -1;
                if pos == last_pos {
                    break;
                }
                pos = (pos + 1) & self.mask;
                continue;
            }

            if (pp == PacketPosition::Last || pp == PacketPosition::Single)
                && pos_first >= 0
            {
                self.first_readable_ooo = pos_first;
                return;
            }

            if pos == last_pos {
                break;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    /// Returns true if there is any readable message — in-order at the head or
    /// a complete out-of-order message.
    pub fn has_available_packets(&self) -> bool {
        if self.can_read_in_order() {
            return true;
        }
        self.num_out_of_order_pkts > 0 && self.first_readable_ooo >= 0
    }

    /// Returns the next in-order packet if its TSBPD delivery time has passed.
    /// The delivery time is computed from the sender's packet timestamp (not
    /// arrival time). Returns `None` if no packet is ready.
    pub fn read_tsbpd(
        &mut self,
        now: Timestamp,
        delivery_time: &DeliveryTimeFunc,
    ) -> Option<Packet> {
        let idx = self.slot(self.start_seq);
        if self.entries[idx].state != EntryState::Available {
            return None;
        }

        let ts = self.entries[idx].pkt.header.timestamp;
        let dt = delivery_time(ts);
        if now.before(dt) {
            return None; // not ready yet
        }

        if let Some(cb) = &mut self.on_read {
            cb(ts);
        }
        let entry = std::mem::take(&mut self.entries[idx]);
        self.start_seq = self.start_seq.inc();
        self.size -= 1;
        Some(entry.pkt)
    }

    /// Returns the next complete message if its TSBPD delivery time has passed.
    /// In live mode multi-packet messages are forbidden, so this only handles
    /// single-packet messages; the delivery check applies to the first packet.
    pub fn read_message_tsbpd(
        &mut self,
        now: Timestamp,
        delivery_time: &DeliveryTimeFunc,
    ) -> Option<Vec<Packet>> {
        let idx = self.slot(self.start_seq);
        if self.entries[idx].state != EntryState::Available {
            return None;
        }

        let ts = self.entries[idx].pkt.header.timestamp;
        let dt = delivery_time(ts);
        if now.before(dt) {
            return None;
        }

        if let Some(cb) = &mut self.on_read {
            cb(ts);
        }
        let entry = std::mem::take(&mut self.entries[idx]);
        self.start_seq = self.start_seq.inc();
        self.size -= 1;
        Some(vec![entry.pkt])
    }

    /// Drops packets from `start_seq` up to (but not including) `up_to`, used
    /// for DROPREQ handling. Returns the number of dropped sequence numbers
    /// (both available and empty). Entries are marked `Drop` rather than
    /// cleared so `release_filler_entries` can
    /// skip past them.
    pub fn drop(&mut self, up_to: Number) -> usize {
        let mut count = 0;
        while self.start_seq.less_than(up_to) {
            let idx = self.slot(self.start_seq);
            match self.entries[idx].state {
                EntryState::Available => {
                    let ts = self.entries[idx].pkt.header.timestamp;
                    if let Some(cb) = &mut self.on_drop {
                        cb(ts);
                    }
                    if self.message_api && !pkt_order(&self.entries[idx].pkt) {
                        self.num_out_of_order_pkts -= 1;
                        if idx as isize == self.first_readable_ooo {
                            self.first_readable_ooo = -1;
                        }
                    }
                    count += 1;
                    self.size -= 1;
                }
                EntryState::Empty => {
                    // Empty entries count as dropped (missing packets).
                    count += 1;
                }
                EntryState::Read | EntryState::Drop => {
                    // Already read/dropped — don't double-count.
                }
            }
            self.entries[idx] = RecvEntry {
                state: EntryState::Drop,
                ..RecvEntry::default()
            };
            self.start_seq = self.start_seq.inc();
        }

        self.release_filler_entries();

        if self.message_api {
            if !self.check_first_readable_out_of_order() {
                self.first_readable_ooo = -1;
            }
            self.update_first_readable_out_of_order();
        }

        count
    }

    /// Skips empty or already-dropped slots at the head whose TSBPD delivery
    /// time has passed. An empty slot is "too late" if the nearest subsequent
    /// available packet's delivery time has already passed. Returns the number
    /// of skipped sequence numbers.
    pub fn drop_too_late(
        &mut self,
        now: Timestamp,
        delivery_time: &DeliveryTimeFunc,
    ) -> usize {
        let mut dropped = 0;
        while self.start_seq.less_than(self.max_seq) {
            let idx = self.slot(self.start_seq);
            if self.entries[idx].state == EntryState::Available {
                break; // head has a valid packet — let read_tsbpd handle it
            }

            // Find the nearest available packet to decide if this gap is late.
            let mut ref_delivery = Timestamp(0);
            let mut s = self.start_seq.inc();
            while s.less_than(self.max_seq) {
                let si = self.slot(s);
                if self.entries[si].state == EntryState::Available {
                    ref_delivery = delivery_time(self.entries[si].pkt.header.timestamp);
                    break;
                }
                s = s.inc();
            }

            if ref_delivery == Timestamp(0) {
                break; // no reference packet — can't tell
            }
            if now.before(ref_delivery) {
                break; // reference not ready — retransmit may still arrive
            }

            // The reference's delivery time has passed, so this gap is too late.
            self.entries[idx] = RecvEntry {
                state: EntryState::Drop,
                ..RecvEntry::default()
            };
            self.start_seq = self.start_seq.inc();
            dropped += 1;
        }

        self.release_filler_entries();
        dropped
    }

    /// Returns the sequence numbers of gaps (empty slots) between `start_seq`
    /// and `max_seq` — packets not yet received that should be NAK'd.
    pub fn generate_loss_list(&self) -> Vec<u32> {
        if self.start_seq == self.max_seq {
            return Vec::new();
        }
        let mut losses = Vec::new();
        let mut s = self.start_seq;
        while s.less_than(self.max_seq) {
            let idx = self.slot(s);
            if self.entries[idx].state == EntryState::Empty {
                losses.push(s.value());
            }
            s = s.inc();
        }
        losses
    }

    /// Returns the highest contiguous sequence number received (the next
    /// expected sequence number), scanning from `start_seq` until a gap.
    pub fn ack_sequence(&self) -> Number {
        let mut s = self.start_seq;
        while s.less_than(self.max_seq) {
            let idx = self.slot(s);
            if self.entries[idx].state == EntryState::Empty {
                break;
            }
            s = s.inc();
        }
        s
    }

    /// Returns the number of available (received but not read) packets.
    #[inline]
    pub fn size(&self) -> usize {
        self.size
    }

    /// Returns the usable capacity. One slot is reserved to distinguish a full
    /// ring from an empty one.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.entries.len() - 1
    }

    /// Returns the available buffer size for an ACK, computed as
    /// `capacity - seqlen(start_seq, last_ack) + 1`, counting gap slots as
    /// occupied (more conservative than `capacity - size`).
    pub fn available_size(&self, last_ack: Number) -> usize {
        let cap = self.entries.len() - 1; // one slot reserved
        if !self.start_seq.less_than(last_ack) {
            return cap;
        }
        let used = self.start_seq.distance(last_ack) as usize;
        if used > cap {
            return 0;
        }
        cap - used + 1
    }

    /// Returns the oldest unread sequence number.
    #[inline]
    pub fn start_seq(&self) -> Number {
        self.start_seq
    }

    /// Returns one past the highest received sequence number.
    #[inline]
    pub fn max_seq(&self) -> Number {
        self.max_seq
    }

    /// Returns true if the buffer has no available packets.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.size == 0
    }

    /// Resets the buffer to a new initial sequence number, dropping all data.
    /// Used by group idle-link synchronization.
    pub fn set_initial_rcv_seq(&mut self, new_isn: Number) {
        for e in &mut self.entries {
            *e = RecvEntry::default();
        }
        self.start_seq = new_isn;
        self.max_seq = new_isn;
        self.size = 0;
        self.num_out_of_order_pkts = 0;
        self.first_readable_ooo = -1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::buffer::test_support::*;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::{Arc, Mutex};

    fn num(n: u32) -> Number {
        Number::new(n)
    }

    /// A delivery-time function adding a fixed delay to the SRT timestamp.
    fn delay_fn(delay: i64) -> impl Fn(u32) -> Timestamp {
        move |ts: u32| Timestamp(ts as i64 + delay)
    }

    #[test]
    fn insert_and_read() {
        let mut rb = RecvBuffer::new(64, num(0));
        for i in 0..5u32 {
            assert!(
                rb.insert(data_pkt(i, i * 1000, "test"), Timestamp(i as i64 * 1000))
                    .inserted
            );
        }
        assert_eq!(rb.size(), 5);

        for i in 0..5u32 {
            let p = rb.read_next().unwrap_or_else(|| panic!("read {i}"));
            assert_eq!(seq_no(&p), i);
        }
        assert_eq!(rb.size(), 0);
    }

    #[test]
    fn out_of_order() {
        let mut rb = RecvBuffer::new(64, num(0));
        for s in [2u32, 0, 3, 1] {
            rb.insert(data_pkt(s, 0, "test"), Timestamp(0));
        }
        for i in 0..4u32 {
            let p = rb.read_next().unwrap_or_else(|| panic!("read {i}"));
            assert_eq!(seq_no(&p), i);
        }
    }

    #[test]
    fn duplicate() {
        let mut rb = RecvBuffer::new(64, num(0));
        assert!(rb.insert(data_pkt(0, 0, "first"), Timestamp(0)).inserted);
        assert!(
            !rb.insert(data_pkt(0, 0, "duplicate"), Timestamp(0))
                .inserted
        );
    }

    #[test]
    fn too_old() {
        let mut rb = RecvBuffer::new(64, num(5));
        assert!(!rb.insert(data_pkt(3, 0, "old"), Timestamp(0)).inserted);
    }

    #[test]
    fn gap_detection_loss_list() {
        let mut rb = RecvBuffer::new(64, num(0));
        for s in [0u32, 1, 4, 5] {
            rb.insert(data_pkt(s, 0, "test"), Timestamp(0));
        }
        let losses = rb.generate_loss_list();
        assert_eq!(losses, vec![2, 3]);
    }

    #[test]
    fn insert_gap_detection() {
        let mut rb = RecvBuffer::new(64, num(0));
        let r0 = rb.insert(data_pkt(0, 0, "test"), Timestamp(0));
        assert!(r0.inserted && !r0.has_gap());

        let r3 = rb.insert(data_pkt(3, 0, "test"), Timestamp(0));
        assert!(r3.inserted && r3.has_gap());
        assert_eq!((r3.gap_start, r3.gap_end), (1, 2));
    }

    #[test]
    fn insert_no_gap_on_fill() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.insert(data_pkt(0, 0, "test"), Timestamp(0));
        rb.insert(data_pkt(3, 0, "test"), Timestamp(0));
        let r1 = rb.insert(data_pkt(1, 0, "test"), Timestamp(0));
        assert!(r1.inserted && !r1.has_gap());
    }

    #[test]
    fn insert_consecutive() {
        let mut rb = RecvBuffer::new(64, num(0));
        for i in 0..4u32 {
            let r = rb.insert(data_pkt(i, 0, "test"), Timestamp(0));
            assert!(r.inserted && !r.has_gap(), "insert {i}");
        }
    }

    #[test]
    fn insert_single_gap() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.insert(data_pkt(0, 0, "test"), Timestamp(0));
        let r2 = rb.insert(data_pkt(2, 0, "test"), Timestamp(0));
        assert!(r2.has_gap());
        assert_eq!((r2.gap_start, r2.gap_end), (1, 1));
    }

    #[test]
    fn ack_sequence() {
        let mut rb = RecvBuffer::new(64, num(0));
        for s in [0u32, 1, 2, 5] {
            rb.insert(data_pkt(s, 0, "test"), Timestamp(0));
        }
        assert_eq!(rb.ack_sequence(), num(3));

        for s in [3u32, 4] {
            rb.insert(data_pkt(s, 0, "test"), Timestamp(0));
        }
        assert_eq!(rb.ack_sequence(), num(6));
    }

    #[test]
    fn tsbpd() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dt = delay_fn(100_000);
        rb.insert(data_pkt(0, 1_000_000, "tsbpd"), Timestamp(1_000_000));

        assert!(rb.read_tsbpd(Timestamp(1_050_000), &dt).is_none());
        let p = rb.read_tsbpd(Timestamp(1_100_001), &dt).expect("deliver");
        assert_eq!(payload(&p), "tsbpd");
    }

    #[test]
    fn drop() {
        let mut rb = RecvBuffer::new(64, num(0));
        for i in 0..5u32 {
            rb.insert(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert_eq!(rb.drop(num(3)), 3);
        assert_eq!(rb.size(), 2);
        assert_eq!(rb.start_seq(), num(3));
    }

    #[test]
    fn drop_too_late() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dt = delay_fn(100_000);
        for s in [1u32, 3] {
            rb.insert(data_pkt(s, 1_000_000, "data"), Timestamp(1_000_000));
        }

        // Before delivery time: nothing dropped.
        assert_eq!(rb.drop_too_late(Timestamp(1_050_000), &dt), 0);
        assert_eq!(rb.start_seq(), num(0));

        // After delivery: empty slot 0 is skipped.
        assert_eq!(rb.drop_too_late(Timestamp(1_200_000), &dt), 1);
        assert_eq!(rb.start_seq(), num(1));

        // Packet 1 at head (Available) — stops.
        assert_eq!(rb.drop_too_late(Timestamp(1_200_000), &dt), 0);

        rb.read_next().expect("read packet 1");

        // startSeq=2 (empty), packet 3 is the reference — drop slot 2.
        assert_eq!(rb.drop_too_late(Timestamp(1_200_000), &dt), 1);
        assert_eq!(rb.start_seq(), num(3));
    }

    #[test]
    fn drop_too_late_no_false_positive() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dt = delay_fn(100_000);
        rb.insert(data_pkt(1, 1_000_000, "data"), Timestamp(1_000_000));
        assert_eq!(rb.drop_too_late(Timestamp(1_050_000), &dt), 0);
        assert_eq!(rb.start_seq(), num(0));
    }

    #[test]
    fn drop_too_late_no_reference() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dt = delay_fn(100_000);
        rb.insert(data_pkt(0, 0, "data"), Timestamp(1_000_000));
        rb.read_next(); // startSeq=1, maxSeq=1
        assert_eq!(rb.drop_too_late(Timestamp(2_000_000), &dt), 0);
    }

    #[test]
    fn read_message_tsbpd_single_packet() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.insert(
            with_pos_msg(data_pkt(0, 1000, "hello"), PacketPosition::Single, 1),
            Timestamp(1000),
        );
        let dt = delay_fn(100);

        assert!(rb.read_message_tsbpd(Timestamp(1050), &dt).is_none());
        let msgs = rb.read_message_tsbpd(Timestamp(1200), &dt).expect("ready");
        assert_eq!(msgs.len(), 1);
        assert_eq!(payload(&msgs[0]), "hello");
        assert_eq!(msg_no(&msgs[0]), 1);
    }

    #[test]
    fn read_message_tsbpd_empty() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dt = delay_fn(100);
        assert!(rb.read_message_tsbpd(Timestamp(99999), &dt).is_none());
    }

    #[test]
    fn read_message_single() {
        let mut rb = RecvBuffer::new(16, num(1));
        rb.insert(
            with_pos_msg(data_pkt(1, 0, "hello"), PacketPosition::Single, 100),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("single message");
        assert_eq!(pkts.len(), 1);
        assert_eq!(payload(&pkts[0]), "hello");
    }

    #[test]
    fn read_message_multi_packet() {
        let mut rb = RecvBuffer::new(16, num(1));
        let parts = [
            (1u32, PacketPosition::First, "AAA"),
            (2, PacketPosition::Middle, "BBB"),
            (3, PacketPosition::Last, "CCC"),
        ];
        for (s, pos, d) in parts {
            rb.insert(with_pos_msg(data_pkt(s, 0, d), pos, 42), Timestamp(0));
        }
        let pkts = rb.read_message().expect("complete message");
        assert_eq!(pkts.len(), 3);
        let combined: String = pkts.iter().map(payload).collect();
        assert_eq!(combined, "AAABBBCCC");
    }

    #[test]
    fn read_message_incomplete() {
        let mut rb = RecvBuffer::new(16, num(1));
        rb.insert(
            with_pos_msg(data_pkt(1, 0, "AAA"), PacketPosition::First, 42),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());

        rb.insert(
            with_pos_msg(data_pkt(2, 0, "BBB"), PacketPosition::Last, 42),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("complete after LAST");
        assert_eq!(pkts.len(), 2);
    }

    // ---- Out-of-order message reading ----

    #[test]
    fn ooo_single_packet() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(0, PacketPosition::Single, 1, true, "msg1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Single, 2, false, "ooo-msg"),
            Timestamp(0),
        );

        let pkts = rb.read_message().expect("in-order seq 0");
        assert_eq!(payload(&pkts[0]), "msg1");

        let pkts = rb.read_message().expect("ooo seq 2");
        assert_eq!(pkts.len(), 1);
        assert_eq!(payload(&pkts[0]), "ooo-msg");
        assert_eq!(rb.start_seq(), num(1)); // OOO read does not advance
    }

    #[test]
    fn ooo_multi_packet() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "AAA"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Middle, 10, false, "BBB"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Last, 10, false, "CCC"),
            Timestamp(0),
        );

        let pkts = rb.read_message().expect("ooo multi");
        assert_eq!(pkts.len(), 3);
        let combined: String = pkts.iter().map(payload).collect();
        assert_eq!(combined, "AAABBBCCC");
        assert_eq!(rb.start_seq(), num(0));
        assert_eq!(rb.size(), 0);
    }

    #[test]
    fn ooo_prefer_in_order() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(0, PacketPosition::Single, 1, true, "inorder"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Single, 2, false, "ooo"),
            Timestamp(0),
        );

        assert_eq!(payload(&rb.read_message().unwrap()[0]), "inorder");
        assert_eq!(payload(&rb.read_message().unwrap()[0]), "ooo");
    }

    #[test]
    fn ooo_disabled() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.insert(
            make_pkt(1, PacketPosition::Single, 1, false, "ooo"),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());
    }

    #[test]
    fn ooo_does_not_advance_start_seq() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "ooo1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Single, 11, false, "ooo2"),
            Timestamp(0),
        );

        assert_eq!(payload(&rb.read_message().unwrap()[0]), "ooo1");
        assert_eq!(rb.start_seq(), num(0));
        assert_eq!(payload(&rb.read_message().unwrap()[0]), "ooo2");
        assert_eq!(rb.start_seq(), num(0));
        assert!(rb.read_message().is_none());
    }

    #[test]
    fn ooo_gap_filled_after_ooo_read() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "ooo"),
            Timestamp(0),
        );

        assert_eq!(payload(&rb.read_message().unwrap()[0]), "ooo");
        assert_eq!(rb.start_seq(), num(0));

        rb.insert(
            make_pkt(0, PacketPosition::Single, 9, true, "gap-fill"),
            Timestamp(0),
        );
        assert_eq!(payload(&rb.read_message().unwrap()[0]), "gap-fill");
        // Advances past seq 0 (read) and seq 1 (EntryRead from OOO).
        assert_eq!(rb.start_seq(), num(2));
    }

    #[test]
    fn ooo_incomplete_not_readable() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "AAA"),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());

        rb.insert(
            make_pkt(2, PacketPosition::Last, 10, false, "BBB"),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("complete after LAST");
        assert_eq!(pkts.len(), 2);
    }

    #[test]
    fn ooo_order_flag_true() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, true, "ordered"),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());
    }

    #[test]
    fn has_available_packets() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        assert!(!rb.has_available_packets());

        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "ooo"),
            Timestamp(0),
        );
        assert!(rb.has_available_packets());

        rb.read_message();
        assert!(!rb.has_available_packets());
    }

    #[test]
    fn ooo_drop_resets_state() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "ooo1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Single, 11, false, "ooo2"),
            Timestamp(0),
        );

        rb.drop(num(2));
        assert_eq!(rb.start_seq(), num(2));

        let pkts = rb.read_message().expect("ooo seq 3 after drop");
        assert_eq!(payload(&pkts[0]), "ooo2");
    }

    #[test]
    fn ooo_multiple_messages() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "A1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Last, 10, false, "A2"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::First, 11, false, "B1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(4, PacketPosition::Last, 11, false, "B2"),
            Timestamp(0),
        );

        let pkts = rb.read_message().expect("first ooo");
        assert_eq!(pkts.len(), 2);
        assert_eq!((payload(&pkts[0]), payload(&pkts[1])), ("A1", "A2"));

        let pkts = rb.read_message().expect("second ooo");
        assert_eq!((payload(&pkts[0]), payload(&pkts[1])), ("B1", "B2"));

        assert!(rb.read_message().is_none());
    }

    #[test]
    fn ooo_last_packet_triggers_scan() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "F"),
            Timestamp(0),
        );
        assert!(!rb.has_available_packets());

        rb.insert(
            make_pkt(2, PacketPosition::Last, 10, false, "L"),
            Timestamp(0),
        );
        assert!(rb.has_available_packets());
        assert_eq!(rb.read_message().unwrap().len(), 2);
    }

    #[test]
    fn ooo_first_packet_triggers_scan() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(2, PacketPosition::Last, 10, false, "L"),
            Timestamp(0),
        );
        assert!(!rb.has_available_packets());

        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "F"),
            Timestamp(0),
        );
        assert!(rb.has_available_packets());
        let pkts = rb.read_message().expect("complete");
        assert_eq!((payload(&pkts[0]), payload(&pkts[1])), ("F", "L"));
    }

    #[test]
    fn ooo_after_in_order_exhausted() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(0, PacketPosition::Single, 1, true, "io1"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(1, PacketPosition::Single, 2, true, "io2"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Single, 3, false, "ooo"),
            Timestamp(0),
        );

        assert_eq!(payload(&rb.read_message().unwrap()[0]), "io1");
        assert_eq!(payload(&rb.read_message().unwrap()[0]), "io2");
        assert_eq!(payload(&rb.read_message().unwrap()[0]), "ooo");
    }

    #[test]
    fn ooo_num_counter() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "a"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Single, 11, false, "b"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Single, 12, false, "c"),
            Timestamp(0),
        );
        assert_eq!(rb.num_out_of_order_pkts, 3);

        rb.read_message();
        assert_eq!(rb.num_out_of_order_pkts, 2);

        rb.drop(num(3));
        assert_eq!(rb.num_out_of_order_pkts, 1);
    }

    #[test]
    fn is_empty_and_read() {
        let mut rb = RecvBuffer::new(64, num(100));
        assert!(rb.is_empty());
        rb.insert(data_pkt(100, 1000, "data"), Timestamp(1000));
        assert!(!rb.is_empty());
        rb.read_next().expect("read");
        assert!(rb.is_empty());
    }

    #[test]
    fn set_initial_rcv_seq() {
        let mut rb = RecvBuffer::new(64, num(100));
        for i in 0..5u32 {
            rb.insert(
                data_pkt(100 + i, (100 + i) * 1000, "data"),
                Timestamp(1000 + i as i64),
            );
        }
        assert_eq!(rb.size(), 5);

        rb.set_initial_rcv_seq(num(200));
        assert_eq!(rb.size(), 0);
        assert_eq!(rb.start_seq(), num(200));
        assert_eq!(rb.max_seq(), num(200));
        assert!(rb.is_empty());

        rb.insert(data_pkt(200, 2000, "new"), Timestamp(5000));
        assert_eq!(rb.size(), 1);
    }

    // ---- callbacks ----

    #[test]
    fn on_read_callback() {
        let mut rb = RecvBuffer::new(64, num(0));
        let captured = Arc::new(AtomicU32::new(0));
        let c = captured.clone();
        rb.set_on_read(move |ts| c.store(ts, Ordering::SeqCst));

        rb.insert(
            with_pos_msg(data_pkt(0, 42000, "callback"), PacketPosition::Single, 1),
            Timestamp(1000),
        );
        let dt = delay_fn(0);
        rb.read_tsbpd(Timestamp(50000), &dt).expect("read");
        assert_eq!(captured.load(Ordering::SeqCst), 42000);
    }

    #[test]
    fn on_drop_callback() {
        let mut rb = RecvBuffer::new(64, num(0));
        let dropped = Arc::new(Mutex::new(Vec::new()));
        let d = dropped.clone();
        rb.set_on_drop(move |ts| d.lock().unwrap().push(ts));

        rb.insert(data_pkt(0, 10000, "drop0"), Timestamp(1000));
        rb.insert(data_pkt(1, 20000, "drop1"), Timestamp(2000));
        rb.drop(num(2));

        assert_eq!(*dropped.lock().unwrap(), vec![10000, 20000]);
    }

    #[test]
    fn read_message_tsbpd_on_read_callback() {
        let mut rb = RecvBuffer::new(64, num(0));
        let captured = Arc::new(AtomicU32::new(0));
        let c = captured.clone();
        rb.set_on_read(move |ts| c.store(ts, Ordering::SeqCst));

        rb.insert(
            with_pos_msg(data_pkt(0, 55000, "tsbpd-cb"), PacketPosition::Single, 1),
            Timestamp(1000),
        );
        let dt = delay_fn(0);
        rb.read_message_tsbpd(Timestamp(60000), &dt).expect("read");
        assert_eq!(captured.load(Ordering::SeqCst), 55000);
    }

    // ---- capacity / sizing ----

    #[test]
    fn capacity() {
        assert_eq!(RecvBuffer::new(10, num(0)).capacity(), 15);
        assert_eq!(RecvBuffer::new(8, num(0)).capacity(), 7);
    }

    #[test]
    fn available_size() {
        let mut rb = RecvBuffer::new(16, num(0));
        let cap = rb.capacity(); // 15
        assert_eq!(rb.available_size(num(0)), cap);

        for i in 0..5u32 {
            rb.insert(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert_eq!(rb.available_size(num(5)), 11);

        for _ in 0..5 {
            rb.read_next();
        }
        assert_eq!(rb.available_size(num(5)), cap);
    }

    #[test]
    fn available_size_overflow() {
        let mut rb = RecvBuffer::new(8, num(0));
        for i in 0..7u32 {
            rb.insert(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert_eq!(rb.available_size(num(20)), 0);
    }

    // ---- internal OOO-state checks ----

    #[test]
    fn check_first_readable_ooo() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        assert!(!rb.check_first_readable_out_of_order()); // empty

        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "ooo"),
            Timestamp(0),
        );
        assert!(rb.first_readable_ooo >= 0);
        assert!(rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_invalid() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.num_out_of_order_pkts = 1;
        rb.first_readable_ooo = 5; // empty slot
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_order_flag_true() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, true, "ordered"),
            Timestamp(0),
        );
        rb.num_out_of_order_pkts = 1;
        rb.first_readable_ooo = (1 & rb.mask) as isize;
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_zero_count() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.num_out_of_order_pkts = 0;
        rb.first_readable_ooo = 3;
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_msg_no_mismatch() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "A"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Last, 11, false, "B"),
            Timestamp(0),
        );
        rb.first_readable_ooo = (1 & rb.mask) as isize;
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_start_equals_max() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.num_out_of_order_pkts = 1;
        rb.first_readable_ooo = 0;
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_multi_packet_complete() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "A"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Middle, 10, false, "B"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Last, 10, false, "C"),
            Timestamp(0),
        );
        assert!(rb.check_first_readable_out_of_order());
    }

    #[test]
    fn check_first_readable_ooo_incomplete_at_end() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "A"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Middle, 10, false, "B"),
            Timestamp(0),
        );
        rb.first_readable_ooo = (1 & rb.mask) as isize;
        assert!(!rb.check_first_readable_out_of_order());
    }

    #[test]
    fn insert_exceeds_capacity() {
        let mut rb = RecvBuffer::new(4, num(0)); // usable 3
        assert!(rb.insert(data_pkt(0, 0, "x"), Timestamp(0)).inserted);
        assert!(!rb.insert(data_pkt(3, 0, "too-far"), Timestamp(0)).inserted);
    }

    #[test]
    fn read_message_in_order_not_first() {
        let mut rb = RecvBuffer::new(16, num(1));
        rb.insert(
            with_pos_msg(data_pkt(1, 0, "middle"), PacketPosition::Middle, 42),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());
        // Corrupted packet consumed (startSeq advanced).
        assert_eq!(rb.start_seq(), num(2));
    }

    #[test]
    fn read_message_msg_no_mismatch() {
        let mut rb = RecvBuffer::new(16, num(1));
        rb.insert(
            with_pos_msg(data_pkt(1, 0, "first"), PacketPosition::First, 42),
            Timestamp(0),
        );
        rb.insert(
            with_pos_msg(data_pkt(2, 0, "wrong-msg"), PacketPosition::Last, 99),
            Timestamp(0),
        );
        assert!(rb.read_message().is_none());
        assert_eq!(rb.start_seq(), num(2));
    }

    #[test]
    fn generate_loss_list_empty() {
        let rb = RecvBuffer::new(64, num(0));
        assert!(rb.generate_loss_list().is_empty());
    }

    #[test]
    fn generate_loss_list_no_gaps() {
        let mut rb = RecvBuffer::new(64, num(0));
        for i in 0..4u32 {
            rb.insert(data_pkt(i, 0, "x"), Timestamp(0));
        }
        assert!(rb.generate_loss_list().is_empty());
    }

    #[test]
    fn drop_with_empty_slots() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.insert(data_pkt(2, 0, "x"), Timestamp(0));
        assert_eq!(rb.drop(num(3)), 3); // 2 empty + 1 available
    }

    #[test]
    fn drop_already_dropped() {
        let mut rb = RecvBuffer::new(64, num(0));
        for i in 0..3u32 {
            rb.insert(data_pkt(i, 0, "x"), Timestamp(0));
        }
        rb.drop(num(2));
        rb.insert(data_pkt(3, 0, "y"), Timestamp(0));
        let p = rb.read_next().expect("read packet 2");
        assert_eq!(seq_no(&p), 2);
    }

    #[test]
    fn has_available_packets_no_ooo() {
        let mut rb = RecvBuffer::new(64, num(0));
        assert!(!rb.has_available_packets());
        rb.insert(data_pkt(0, 0, "x"), Timestamp(0));
        assert!(rb.has_available_packets());
    }

    #[test]
    fn read_next_empty() {
        let mut rb = RecvBuffer::new(64, num(0));
        assert!(rb.read_next().is_none());
    }

    #[test]
    fn read_message_ooo_safety() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.first_readable_ooo = 5; // points at an empty slot
        rb.num_out_of_order_pkts = 1;
        assert!(rb.read_message_out_of_order().is_none());
    }

    #[test]
    fn read_message_ooo_negative_index() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.first_readable_ooo = -1;
        assert!(rb.read_message_out_of_order().is_none());
    }

    #[test]
    fn on_insert_ooo_existing_readable() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, false, "first-ooo"),
            Timestamp(0),
        );
        let first = rb.first_readable_ooo;
        rb.insert(
            make_pkt(3, PacketPosition::Single, 11, false, "second-ooo"),
            Timestamp(0),
        );
        assert_eq!(rb.first_readable_ooo, first);
    }

    #[test]
    fn scan_not_in_order_right_not_found() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "F"),
            Timestamp(0),
        );
        assert!(!rb.has_available_packets());
    }

    #[test]
    fn scan_not_in_order_different_msg_no_right() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Middle, 10, false, "M"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Last, 11, false, "L"),
            Timestamp(0),
        );
        assert!(!rb.has_available_packets());
    }

    #[test]
    fn update_first_readable_ooo_msg_no_mismatch() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "F"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Last, 11, false, "L"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Single, 12, false, "S"),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("single at seq 3");
        assert_eq!(payload(&pkts[0]), "S");
    }

    #[test]
    fn update_first_readable_ooo_in_order_packet() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::Single, 10, true, "ordered"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(2, PacketPosition::Single, 11, false, "ooo"),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("ooo at seq 2");
        assert_eq!(payload(&pkts[0]), "ooo");
    }

    #[test]
    fn update_first_readable_ooo_gap_entry() {
        let mut rb = RecvBuffer::new(64, num(0));
        rb.set_message_api(true);
        rb.insert(
            make_pkt(1, PacketPosition::First, 10, false, "F"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(3, PacketPosition::Last, 10, false, "L"),
            Timestamp(0),
        );
        rb.insert(
            make_pkt(4, PacketPosition::Single, 11, false, "S"),
            Timestamp(0),
        );
        let pkts = rb.read_message().expect("single at seq 4");
        assert_eq!(payload(&pkts[0]), "S");
    }
}
