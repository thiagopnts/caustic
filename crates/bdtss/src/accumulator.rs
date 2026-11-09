//! Per-PID packet buffering and the continuity-counter reassembly state machine.

use std::collections::{BTreeMap, HashSet};

use bytes::{Bytes, BytesMut};

use crate::packet::Packet;
use crate::psi::PID_PAT;

/// Concatenates the payloads of a packet group into one contiguous buffer.
///
/// The single-packet case (the overwhelming majority of PSI and small PES
/// units) is returned zero-copy; multi-packet units are joined into one
/// allocation.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(packets = packets.len()))
)]
pub(crate) fn concat_payloads(packets: &[Packet]) -> Bytes {
    match packets {
        [] => Bytes::new(),
        [one] => one.payload.clone(),
        many => {
            let total: usize = many.iter().map(|p| p.payload.len()).sum();
            let mut buf = BytesMut::with_capacity(total);
            for p in many {
                buf.extend_from_slice(&p.payload);
            }
            buf.freeze()
        }
    }
}

/// Tracks which PIDs carry PMT sections (discovered from the PAT).
#[derive(Debug, Default, Clone)]
pub(crate) struct ProgramMap {
    pmt_pids: HashSet<u16>,
}

impl ProgramMap {
    pub(crate) fn add_pmt_pid(&mut self, pid: u16) {
        self.pmt_pids.insert(pid);
    }

    /// Whether `pid` carries PSI (the PAT PID, or a PID announced as a PMT).
    pub(crate) fn is_psi_pid(&self, pid: u16) -> bool {
        pid == PID_PAT || self.pmt_pids.contains(&pid)
    }
}

/// Buffers packets for a single PID until a flush is triggered.
#[derive(Debug)]
struct PacketAccumulator {
    pid: u16,
    packets: Vec<Packet>,
}

impl PacketAccumulator {
    fn new(pid: u16) -> Self {
        Self {
            pid,
            packets: Vec::new(),
        }
    }

    /// Feeds one packet. Returns a completed packet group when a flush triggers
    /// (a new payload-unit start, or a complete PSI section), else `None`.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "accumulate_packet",
            level = "trace",
            skip_all,
            fields(
                pid = self.pid,
                continuity_counter = packet.header.continuity_counter,
                payload_bytes = packet.payload.len(),
                buffered_packets = self.packets.len()
            )
        )
    )]
    fn add(&mut self, packet: Packet, program_map: &ProgramMap) -> Option<Vec<Packet>> {
        if packet.header.transport_error {
            self.packets.clear();
            return None;
        }

        // Adaptation-only packets do not advance the continuity counter.
        if !packet.header.has_payload {
            return None;
        }

        if !packet.header.discontinuity
            && let Some(previous) = self.packets.last()
        {
            let prev = previous.header.continuity_counter;
            let expected = (prev + 1) & 0x0F;
            if packet.header.continuity_counter != expected {
                if packet.header.continuity_counter == prev {
                    return None; // exact duplicate: drop, buffer unchanged
                }
                log::trace!(
                    "continuity discontinuity on pid {}: expected {expected}, got {}",
                    self.pid,
                    packet.header.continuity_counter
                );
                self.packets.clear(); // unsignalled discontinuity: discard buffer
            }
        }

        let mut flushed = None;
        if packet.header.payload_unit_start && !self.packets.is_empty() {
            flushed = Some(std::mem::take(&mut self.packets));
        }

        self.packets.push(packet);

        // A payload-unit start may already have flushed the previous group;
        // return that group before checking whether the new one is complete.
        if flushed.is_none()
            && program_map.is_psi_pid(self.pid)
            && is_psi_complete(&self.packets)
        {
            flushed = Some(std::mem::take(&mut self.packets));
        }

        flushed
    }

    /// Returns and clears any buffered packets (used at end-of-stream).
    fn flush(&mut self) -> Option<Vec<Packet>> {
        if self.packets.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.packets))
        }
    }
}

/// Whether the buffered packets contain at least one complete PSI section.
fn is_psi_complete(packets: &[Packet]) -> bool {
    let payload = concat_payloads(packets);
    if payload.is_empty() {
        return false;
    }

    let pointer_field = payload[0] as usize;
    let mut offset = 1 + pointer_field;
    if offset >= payload.len() {
        return false;
    }

    while offset < payload.len() {
        if payload[offset] == 0xFF {
            return true; // stuffing bytes: section is complete
        }
        if offset + 3 > payload.len() {
            return false; // can't read the section header yet
        }
        // section_syntax_indicator must be set for PAT/PMT; a clear bit marks
        // zero padding, which we treat as a complete boundary.
        if payload[offset + 1] & 0x80 == 0 {
            return true;
        }
        let section_length = (usize::from(payload[offset + 1] & 0x0F) << 8)
            | usize::from(payload[offset + 2]);
        let needed = 3 + section_length;
        if offset + needed > payload.len() {
            return false; // section continues into packets we don't have yet
        }
        offset += needed;
    }
    true
}

/// Manages one [`PacketAccumulator`] per PID.
///
/// Backed by a `BTreeMap` so [`dump`](PacketPool::dump) yields groups in
/// ascending PID order — guaranteeing the PAT (PID 0) is processed before any
/// PMT PID during an end-of-stream drain.
#[derive(Debug, Default)]
pub(crate) struct PacketPool {
    accumulators: BTreeMap<u16, PacketAccumulator>,
}

impl PacketPool {
    pub(crate) fn add(
        &mut self,
        packet: Packet,
        program_map: &ProgramMap,
    ) -> Option<Vec<Packet>> {
        let pid = packet.header.pid;
        self.accumulators
            .entry(pid)
            .or_insert_with(|| PacketAccumulator::new(pid))
            .add(packet, program_map)
    }

    /// Flushes every accumulator, in ascending PID order, skipping empty ones.
    pub(crate) fn dump(&mut self) -> Vec<Vec<Packet>> {
        self.accumulators
            .values_mut()
            .filter_map(PacketAccumulator::flush)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packet::{Packet, PacketHeader};
    use bytes::Bytes;

    /// Builds a packet with the given header bits and a 1-byte payload.
    fn pkt(pid: u16, cc: u8, pusi: bool, payload: &[u8]) -> Packet {
        Packet {
            header: PacketHeader {
                pid,
                continuity_counter: cc,
                has_adaptation_field: false,
                has_payload: true,
                payload_unit_start: pusi,
                transport_error: false,
                discontinuity: false,
            },
            payload: Bytes::copy_from_slice(payload),
        }
    }

    fn empty_map() -> ProgramMap {
        ProgramMap::default()
    }

    #[test]
    fn pusi_flush() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        assert!(acc.add(pkt(0x100, 0, true, &[0x01]), &pm).is_none());
        assert!(acc.add(pkt(0x100, 1, false, &[0x02]), &pm).is_none());
        let flushed = acc.add(pkt(0x100, 2, true, &[0x03]), &pm).unwrap();
        assert_eq!(flushed.len(), 2);
    }

    #[test]
    fn cc_discontinuity_discards_buffer() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 0, true, &[0x01]), &pm);
        acc.add(pkt(0x100, 1, false, &[0x02]), &pm);
        // CC jumps 1 -> 5 (unsignalled): buffer discarded, this packet kept.
        acc.add(pkt(0x100, 5, false, &[0x03]), &pm);
        let flushed = acc.add(pkt(0x100, 6, true, &[0x04]), &pm).unwrap();
        assert_eq!(
            flushed.len(),
            1,
            "only the post-discontinuity packet survives"
        );
    }

    #[test]
    fn duplicate_filtered() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 3, true, &[0x01]), &pm);
        assert!(
            acc.add(pkt(0x100, 3, false, &[0x01]), &pm).is_none(),
            "dupe dropped"
        );
        let flushed = acc.add(pkt(0x100, 4, true, &[0x02]), &pm).unwrap();
        assert_eq!(flushed.len(), 1, "only the original, not the dupe");
    }

    #[test]
    fn duplicate_then_in_sequence_packet() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 3, true, &[0x01]), &pm);
        acc.add(pkt(0x100, 3, false, &[0x01]), &pm); // duplicate, dropped
        acc.add(pkt(0x100, 4, false, &[0x02]), &pm); // in-order, appended
        let flushed = acc.add(pkt(0x100, 5, true, &[0x03]), &pm).unwrap();
        assert_eq!(flushed.len(), 2, "original + in-order continuation");
    }

    #[test]
    fn tei_discards_buffer() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 0, true, &[0x01]), &pm);
        let mut tei = pkt(0x100, 1, false, &[0x02]);
        tei.header.transport_error = true;
        acc.add(tei, &pm);
        // Buffer cleared by TEI; later PUSI has nothing to flush.
        assert!(acc.add(pkt(0x100, 2, true, &[0x03]), &pm).is_none());
    }

    #[test]
    fn tei_discards_multi_packet_buffer() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 0, true, &[0x01]), &pm);
        acc.add(pkt(0x100, 1, false, &[0x02]), &pm);
        acc.add(pkt(0x100, 2, false, &[0x03]), &pm);
        let mut tei = pkt(0x100, 3, false, &[0x04]);
        tei.header.transport_error = true;
        acc.add(tei, &pm);
        assert!(acc.add(pkt(0x100, 4, true, &[0x05]), &pm).is_none());
    }

    #[test]
    fn adaptation_only_skipped() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 0, true, &[0x01]), &pm);
        let mut af_only = pkt(0x100, 0, false, &[]);
        af_only.header.has_payload = false;
        af_only.header.has_adaptation_field = true;
        assert!(acc.add(af_only, &pm).is_none());
    }

    #[test]
    fn cc_wraparound_preserved() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 15, true, &[0x01]), &pm);
        acc.add(pkt(0x100, 0, false, &[0x02]), &pm); // 15 -> 0 is expected
        let flushed = acc.add(pkt(0x100, 1, true, &[0x03]), &pm).unwrap();
        assert_eq!(flushed.len(), 2);
    }

    #[test]
    fn discontinuity_indicator_preserves_buffer() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 0, true, &[0x01]), &pm);
        acc.add(pkt(0x100, 1, false, &[0x02]), &pm);
        // CC 1 -> 9 but discontinuity indicator set: buffer preserved.
        let mut disc = pkt(0x100, 9, false, &[0x03]);
        disc.header.discontinuity = true;
        acc.add(disc, &pm);
        let flushed = acc.add(pkt(0x100, 10, true, &[0x04]), &pm).unwrap();
        assert_eq!(flushed.len(), 3);
    }

    #[test]
    fn discontinuity_indicator_with_cc_equal_prev_is_not_a_duplicate() {
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100);
        acc.add(pkt(0x100, 3, true, &[0x01]), &pm);
        let mut disc = pkt(0x100, 3, false, &[0x02]); // same CC, but DI set
        disc.header.discontinuity = true;
        acc.add(disc, &pm);
        let flushed = acc.add(pkt(0x100, 4, true, &[0x03]), &pm).unwrap();
        assert_eq!(flushed.len(), 2, "DI packet appended despite CC==prev");
    }

    #[test]
    fn pool_dump_sorted_by_pid() {
        let pm = empty_map();
        let mut pool = PacketPool::default();
        pool.add(pkt(0x200, 0, true, &[0x02]), &pm);
        pool.add(pkt(0x100, 0, true, &[0x01]), &pm);
        pool.add(pkt(0x000, 0, true, &[0x00]), &pm);
        let groups = pool.dump();
        assert_eq!(groups.len(), 3);
        assert_eq!(groups[0][0].header.pid, 0x000);
        assert_eq!(groups[1][0].header.pid, 0x100);
        assert_eq!(groups[2][0].header.pid, 0x200);
    }

    fn psi_payload(section_len_byte: u8, present: usize) -> Vec<u8> {
        // pointer_field=0, table_id=0x00, ssi=1 + section_length, then `present`
        // section bytes.
        let mut v = vec![0x00, 0x00, 0x80, section_len_byte];
        v.extend(std::iter::repeat_n(0x01, present));
        v
    }

    #[test]
    fn psi_complete_single_section() {
        let packets = [pkt(0, 0, true, &psi_payload(5, 5))];
        assert!(is_psi_complete(&packets));
    }

    #[test]
    fn psi_incomplete_section() {
        let packets = [pkt(0, 0, true, &psi_payload(10, 3))];
        assert!(!is_psi_complete(&packets));
    }

    #[test]
    fn psi_complete_with_padding() {
        let payload = vec![0x00, 0x00, 0x00, 0x02, 0x01, 0x02, 0xFF, 0xFF];
        let packets = [pkt(0, 0, true, &payload)];
        assert!(is_psi_complete(&packets));
    }

    #[test]
    fn psi_complete_across_two_packets() {
        let mut full = vec![0x00, 0x00, 0x80, 0x0A]; // section_length = 10
        full.extend(std::iter::repeat_n(0xAB, 10));
        let (first, second) = full.split_at(8);
        let p1 = pkt(0, 0, true, first);
        assert!(!is_psi_complete(std::slice::from_ref(&p1)));
        let p2 = pkt(0, 1, false, second);
        assert!(is_psi_complete(&[p1, p2]));
    }

    #[test]
    fn psi_pointer_field_at_end_is_incomplete() {
        let packets = [pkt(0, 0, true, &[0x00])];
        assert!(!is_psi_complete(&packets));
    }

    #[test]
    fn psi_completeness_only_for_psi_pids() {
        // A complete-looking section on a non-PSI PID is never flushed by the
        // completeness path (only PUSI flushes it).
        let pm = empty_map();
        let mut acc = PacketAccumulator::new(0x100); // not PID 0, not a PMT PID
        let flushed = acc.add(pkt(0x100, 0, true, &psi_payload(5, 5)), &pm);
        assert!(flushed.is_none());
    }

    #[test]
    fn psi_completeness_flush_for_pmt_pid() {
        // Once a PID is registered as a PMT PID, completeness flushes it.
        let mut pm = empty_map();
        pm.add_pmt_pid(0x100);
        let mut acc = PacketAccumulator::new(0x100);
        let flushed = acc.add(pkt(0x100, 0, true, &psi_payload(5, 5)), &pm);
        assert_eq!(flushed.unwrap().len(), 1);
    }

    #[test]
    fn pusi_flush_suppresses_completeness_check_this_call() {
        let pm = ProgramMap::default(); // PID 0 is PSI
        let mut acc = PacketAccumulator::new(0);
        // First complete section flushes via the completeness path.
        let first = acc.add(pkt(0, 0, true, &psi_payload(5, 5)), &pm);
        assert_eq!(first.unwrap().len(), 1);
        // A second PUSI packet that is itself complete: buffer was empty, so
        // PUSI doesn't flush; completeness flushes it.
        let second = acc.add(pkt(0, 1, true, &psi_payload(5, 5)), &pm);
        assert_eq!(second.unwrap().len(), 1);
    }
}
