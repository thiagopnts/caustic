//! Per-PID reassembly: continuity counters, unit boundaries, and which PIDs
//! carry tables, private sections, or PES packets.

use std::collections::{BTreeMap, BTreeSet, HashMap};

use bytes::{Bytes, BytesMut};

use crate::demuxer::{DataKind, DemuxerData};
use crate::packet::{Packet, PacketHeader};
use crate::psi::PID_PAT;

/// The largest PES packet reassembled. Anything bigger is dropped, so a PID
/// that never starts a new unit cannot grow without bound.
const MAX_PES_BYTES: usize = 64 << 20;
/// The largest run of sections reassembled; a section spans at most 4,096
/// bytes.
const MAX_SECTION_BYTES: usize = 16 << 10;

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

/// What a PID carries.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PidKind {
    /// The PAT, or a PMT the PAT announced.
    Table,
    /// Private sections, such as SCTE-35 cues, on a PID a PMT declared.
    Sections,
    /// PES packets.
    Pes,
}

/// Which PIDs carry tables and sections, as the PAT and PMTs declare them.
#[derive(Debug, Default, Clone)]
pub(crate) struct ProgramMap {
    pmt_pids: BTreeSet<u16>,
    /// Each program's streams, `(pid, stream_type)`, from its latest PMT.
    programs: HashMap<u16, Vec<(u16, u8)>>,
}

impl ProgramMap {
    pub(crate) fn kind(&self, pid: u16) -> PidKind {
        if pid == PID_PAT || self.pmt_pids.contains(&pid) {
            return PidKind::Table;
        }
        let sections = self
            .programs
            .values()
            .flatten()
            .any(|&(stream, stream_type)| stream == pid && carries_sections(stream_type));
        if sections {
            PidKind::Sections
        } else {
            PidKind::Pes
        }
    }

    /// The PMT PIDs announced so far, ascending.
    pub(crate) fn pmt_pids(&self) -> Vec<u16> {
        self.pmt_pids.iter().copied().collect()
    }

    /// Learns PMT PIDs from a PAT and streams from a PMT, returning the PIDs
    /// a new PMT version drops or changes the stream type of: their open
    /// units belong to the old version.
    pub(crate) fn learn(&mut self, data: &DemuxerData) -> Vec<u16> {
        match &data.kind {
            DataKind::Pat(pat) => {
                self.pmt_pids
                    .extend(pat.programs.iter().map(|program| program.pmt_pid));
                Vec::new()
            }
            DataKind::Pmt(pmt) => {
                let streams: Vec<(u16, u8)> = pmt
                    .elementary_streams
                    .iter()
                    .map(|es| (es.pid, es.stream_type.raw()))
                    .collect();
                let old = self.programs.insert(pmt.program_number, streams);
                let new = &self.programs[&pmt.program_number];
                old.into_iter()
                    .flatten()
                    .filter(|stream| !new.contains(stream))
                    .map(|(pid, _)| pid)
                    .collect()
            }
            _ => Vec::new(),
        }
    }
}

/// Whether streams of `stream_type` are carried in sections rather than PES
/// packets: ISO/IEC 13818-1 private sections, and SCTE-35.
fn carries_sections(stream_type: u8) -> bool {
    matches!(stream_type, 0x05 | 0x86)
}

/// One reassembled unit: a PES packet, or a run of sections.
#[derive(Debug)]
pub(crate) struct Unit {
    pub(crate) pid: u16,
    pub(crate) packets: Vec<Packet>,
    /// Packets were lost inside the unit.
    pub(crate) corrupt: bool,
    /// A `discontinuity_indicator` came with the unit.
    pub(crate) discontinuity: bool,
}

/// Reassembly state for one PID.
#[derive(Debug, Default)]
struct Accumulator {
    packets: Vec<Packet>,
    bytes: usize,
    corrupt: bool,
    discontinuity: bool,
    /// A `discontinuity_indicator` seen while no unit was open, for the next.
    pending_discontinuity: bool,
    /// The continuity counter of the last payload packet.
    last_cc: Option<u8>,
}

impl Accumulator {
    /// Feeds one packet, emitting the units it completes: the previous one on
    /// a unit start, and for sections, the current one once whole.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "accumulate_packet",
            level = "trace",
            skip_all,
            fields(
                pid = packet.header.pid,
                continuity_counter = packet.header.continuity_counter,
                payload_bytes = packet.payload.len(),
                buffered_packets = self.packets.len()
            )
        )
    )]
    fn add(&mut self, packet: Packet, kind: PidKind, out: &mut impl FnMut(Unit)) {
        let header = packet.header;
        // Packets without a payload do not advance the continuity counter.
        if !header.has_payload {
            self.pending_discontinuity |= header.discontinuity;
            return;
        }

        if !header.discontinuity
            && let Some(last) = self.last_cc
        {
            if header.continuity_counter == last {
                return; // a duplicate, which a multiplexer may send once
            }
            if header.continuity_counter != (last + 1) & 0x0F {
                log::trace!(
                    "continuity gap on pid {}: expected {}, got {}",
                    header.pid,
                    (last + 1) & 0x0F,
                    header.continuity_counter
                );
                match kind {
                    // What arrived is kept; the unit says it is damaged.
                    PidKind::Pes => self.corrupt |= !self.packets.is_empty(),
                    // A section with a hole fails its CRC anyway.
                    PidKind::Table | PidKind::Sections => self.clear(),
                }
            }
        }
        self.last_cc = Some(header.continuity_counter);

        let discontinuity =
            header.discontinuity || std::mem::take(&mut self.pending_discontinuity);
        if header.payload_unit_start {
            if !self.packets.is_empty() {
                if kind != PidKind::Pes
                    && let Some(tail) = pointer_tail(&packet)
                {
                    // The bytes before pointer_field's target finish the
                    // previous section.
                    self.append(Packet {
                        header: PacketHeader {
                            payload_unit_start: false,
                            ..header
                        },
                        payload: tail,
                    });
                }
                out(self.take(header.pid));
            }
            self.discontinuity = discontinuity;
        } else if self.packets.is_empty() {
            // The rest of a unit whose start was lost.
            self.pending_discontinuity |= discontinuity;
            return;
        } else {
            self.discontinuity |= discontinuity;
        }

        self.append(packet);
        let limit = match kind {
            PidKind::Pes => MAX_PES_BYTES,
            PidKind::Table | PidKind::Sections => MAX_SECTION_BYTES,
        };
        if self.bytes > limit {
            log::warn!(
                "dropping a unit of {} bytes on pid {} past the {limit}-byte limit",
                self.bytes,
                header.pid
            );
            self.clear();
            return;
        }
        let complete = match kind {
            PidKind::Pes => self.pes_length().is_some_and(|length| self.bytes >= length),
            PidKind::Table | PidKind::Sections => {
                sections_complete(&self.packets, kind == PidKind::Table)
            }
        };
        if complete {
            out(self.take(header.pid));
        }
    }

    /// The length of the open PES, header included, when its
    /// `PES_packet_length` declares one; video's is usually left at zero.
    fn pes_length(&self) -> Option<usize> {
        let [0, 0, 1, _, high, low, ..] = self.packets.first()?.payload[..] else {
            return None;
        };
        let length = usize::from(u16::from_be_bytes([high, low]));
        (length > 0).then_some(6 + length)
    }

    fn append(&mut self, packet: Packet) {
        self.bytes += packet.payload.len();
        self.packets.push(packet);
    }

    /// The open unit, which is then closed.
    fn take(&mut self, pid: u16) -> Unit {
        self.bytes = 0;
        Unit {
            pid,
            packets: std::mem::take(&mut self.packets),
            corrupt: std::mem::take(&mut self.corrupt),
            discontinuity: std::mem::take(&mut self.discontinuity),
        }
    }

    /// Drops the open unit, keeping its discontinuity for the next.
    fn clear(&mut self) {
        self.packets.clear();
        self.bytes = 0;
        self.corrupt = false;
        self.pending_discontinuity |= std::mem::take(&mut self.discontinuity);
    }
}

/// The bytes of a unit-starting PSI packet before the section its
/// `pointer_field` points to: the end of the previous section, if any.
fn pointer_tail(packet: &Packet) -> Option<Bytes> {
    let pointer = usize::from(*packet.payload.first()?);
    let end = (1 + pointer).min(packet.payload.len());
    (end > 1).then(|| packet.payload.slice(1..end))
}

/// Whether the buffered packets hold only whole sections, so the unit can be
/// parsed now.
///
/// Sections end at stuffing (`0xFF`). For the PAT and PMTs (`tables`), whose
/// `section_syntax_indicator` is always set, a clear bit also ends them:
/// some multiplexers pad with zeros.
fn sections_complete(packets: &[Packet], tables: bool) -> bool {
    let payload = concat_payloads(packets);
    let Some(&pointer) = payload.first() else {
        return false;
    };
    let mut offset = 1 + usize::from(pointer);
    if offset >= payload.len() {
        return false;
    }
    while offset < payload.len() {
        if payload[offset] == 0xFF {
            return true;
        }
        if offset + 3 > payload.len() {
            return false; // the section header is still to come
        }
        if tables && payload[offset + 1] & 0x80 == 0 {
            return true;
        }
        let section_length = (usize::from(payload[offset + 1] & 0x0F) << 8)
            | usize::from(payload[offset + 2]);
        if offset + 3 + section_length > payload.len() {
            return false; // the section continues in packets to come
        }
        offset += 3 + section_length;
    }
    true
}

/// One [`Accumulator`] per PID.
#[derive(Debug, Default)]
pub(crate) struct Accumulators {
    accumulators: BTreeMap<u16, Accumulator>,
}

impl Accumulators {
    pub(crate) fn add(
        &mut self,
        packet: Packet,
        kind: PidKind,
        out: &mut impl FnMut(Unit),
    ) {
        self.accumulators
            .entry(packet.header.pid)
            .or_default()
            .add(packet, kind, out);
    }

    /// The open unit of `pid`, if any, which is then closed.
    pub(crate) fn take(&mut self, pid: u16) -> Option<Unit> {
        let accumulator = self.accumulators.get_mut(&pid)?;
        (!accumulator.packets.is_empty()).then(|| accumulator.take(pid))
    }

    /// Every PID with an open unit, ascending.
    pub(crate) fn open(&self) -> Vec<u16> {
        let open = self.accumulators.iter();
        open.filter(|(_, accumulator)| !accumulator.packets.is_empty())
            .map(|(&pid, _)| pid)
            .collect()
    }

    /// Forgets every PID's state, as after a reconnect.
    pub(crate) fn clear(&mut self) {
        self.accumulators.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Feeds `packets` to one accumulator, returning the units completed.
    fn feed(kind: PidKind, packets: impl IntoIterator<Item = Packet>) -> Vec<Unit> {
        let mut accumulator = Accumulator::default();
        let mut units = Vec::new();
        for packet in packets {
            accumulator.add(packet, kind, &mut |unit| units.push(unit));
        }
        units
    }

    fn payloads(unit: &Unit) -> Vec<u8> {
        concat_payloads(&unit.packets).to_vec()
    }

    #[test]
    fn a_unit_start_closes_the_previous_unit() {
        let units = feed(
            PidKind::Pes,
            [
                pkt(0x100, 0, true, &[1]),
                pkt(0x100, 1, false, &[2]),
                pkt(0x100, 2, true, &[3]),
            ],
        );
        assert_eq!(units.len(), 1);
        assert_eq!(payloads(&units[0]), [1, 2]);
        assert!(!units[0].corrupt);
    }

    #[test]
    fn a_continuity_gap_marks_a_pes_corrupt_and_keeps_what_arrived() {
        let units = feed(
            PidKind::Pes,
            [
                pkt(0x100, 0, true, &[1]),
                pkt(0x100, 1, false, &[2]),
                pkt(0x100, 5, false, &[3]), // 2 to 4 were lost
                pkt(0x100, 6, true, &[4]),
                pkt(0x100, 7, true, &[5]),
            ],
        );
        assert_eq!(payloads(&units[0]), [1, 2, 3]);
        assert!(units[0].corrupt);
        assert!(!units[1].corrupt, "the next unit starts clean");
    }

    #[test]
    fn a_continuity_gap_drops_a_partial_section() {
        let mut first = vec![0x00, 0x00, 0x80, 0x0A]; // a 10-byte section
        first.extend([0xAB; 4]);
        let units = feed(
            PidKind::Table,
            [
                pkt(0, 0, true, &first),
                pkt(0, 2, false, &[0xAB; 6]), // 1 was lost
            ],
        );
        assert!(units.is_empty());
    }

    #[test]
    fn duplicates_are_dropped_once_in_sequence() {
        let units = feed(
            PidKind::Pes,
            [
                pkt(0x100, 3, true, &[1]),
                pkt(0x100, 3, false, &[1]), // duplicate
                pkt(0x100, 4, false, &[2]),
                pkt(0x100, 5, true, &[3]),
            ],
        );
        assert_eq!(payloads(&units[0]), [1, 2]);
        assert!(!units[0].corrupt);
    }

    #[test]
    fn the_rest_of_a_unit_whose_start_was_lost_is_dropped() {
        let units = feed(
            PidKind::Pes,
            [
                pkt(0x100, 0, false, &[9]),
                pkt(0x100, 1, true, &[1]),
                pkt(0x100, 2, true, &[2]),
            ],
        );
        assert_eq!(units.len(), 1);
        assert_eq!(payloads(&units[0]), [1]);
    }

    #[test]
    fn continuity_wraps_and_a_signalled_jump_is_not_a_gap() {
        let mut jump = pkt(0x100, 9, false, &[3]);
        jump.header.discontinuity = true;
        let units = feed(
            PidKind::Pes,
            [
                pkt(0x100, 15, true, &[1]),
                pkt(0x100, 0, false, &[2]),
                jump,
                pkt(0x100, 10, true, &[4]),
            ],
        );
        assert_eq!(payloads(&units[0]), [1, 2, 3]);
        assert!(!units[0].corrupt);
        assert!(units[0].discontinuity);
    }

    #[test]
    fn a_discontinuity_without_payload_flags_the_next_unit() {
        let mut flag = pkt(0x100, 0, false, &[]);
        flag.header.has_payload = false;
        flag.header.has_adaptation_field = true;
        flag.header.discontinuity = true;
        let units = feed(
            PidKind::Pes,
            [flag, pkt(0x100, 0, true, &[1]), pkt(0x100, 1, true, &[2])],
        );
        assert!(units[0].discontinuity);
    }

    #[test]
    fn whole_sections_close_at_once_and_tails_finish_the_previous_one() {
        // A section completing in a single packet closes on its own.
        let section = [0x00, 0x00, 0x80, 0x02, 0xAA, 0xBB];
        assert_eq!(feed(PidKind::Table, [pkt(0, 0, true, &section)]).len(), 1);

        // A 10-byte section split so that its last 3 bytes come before the
        // pointer_field's target in the next unit-starting packet.
        let mut first = vec![0x00, 0x02, 0x00, 0x0A];
        first.extend([0xAB; 7]);
        let mut second = vec![0x03, 0xAB, 0xAB, 0xAB];
        second.extend([0x02, 0x00, 0x01, 0xCD]);
        let units = feed(
            PidKind::Sections,
            [pkt(0x1F0, 0, true, &first), pkt(0x1F0, 1, true, &second)],
        );
        let first_unit = payloads(&units[0]);
        assert_eq!(first_unit.len(), 1 + 13, "the tail joined its section");
        assert_eq!(units.len(), 2, "the next section is whole too");
    }

    #[test]
    fn private_sections_may_clear_the_syntax_bit() {
        // SCTE-35's section_syntax_indicator is 0; the length still counts.
        let mut first = vec![0x00, 0xFC, 0x30, 0x05];
        first.extend([0x01; 2]);
        let units = feed(
            PidKind::Sections,
            [
                pkt(0x1F0, 0, true, &first),
                pkt(0x1F0, 1, false, &[0x01; 3]),
            ],
        );
        assert_eq!(units.len(), 1);
        assert_eq!(payloads(&units[0]).len(), 1 + 8);
        // The same bytes on a table PID end at the clear bit.
        assert_eq!(feed(PidKind::Table, [pkt(0, 0, true, &first)]).len(), 1);
    }

    #[test]
    fn units_past_their_limit_are_dropped() {
        static CHUNK: [u8; 184] = [0; 184];
        let mut accumulator = Accumulator::default();
        let mut units = Vec::new();
        let mut packet = pkt(0x100, 0, true, &[]);
        packet.payload = Bytes::from_static(&CHUNK);
        accumulator.add(packet.clone(), PidKind::Pes, &mut |u| units.push(u));
        packet.header.payload_unit_start = false;
        let mut added = 1;
        while !accumulator.packets.is_empty() {
            packet.header.continuity_counter =
                (packet.header.continuity_counter + 1) & 0x0F;
            accumulator.add(packet.clone(), PidKind::Pes, &mut |u| units.push(u));
            added += 1;
        }
        assert_eq!(
            added,
            MAX_PES_BYTES / CHUNK.len() + 1,
            "dropped once past the limit"
        );
        assert!(units.is_empty());
    }

    #[test]
    fn programs_declare_their_section_pids_and_what_changed() {
        use crate::psi::{ElementaryStream, Pmt, StreamType};
        let pmt = |streams: &[(u8, u16)]| DemuxerData {
            pid: 0x1000,
            kind: DataKind::Pmt(Pmt {
                program_number: 1,
                pcr_pid: 0x100,
                version: 0,
                current_next_indicator: true,
                program_info: Bytes::new(),
                elementary_streams: streams
                    .iter()
                    .map(|&(stream_type, pid)| ElementaryStream {
                        stream_type: StreamType::from(stream_type),
                        pid,
                        descriptors: Bytes::new(),
                    })
                    .collect(),
            }),
        };
        let mut map = ProgramMap::default();
        assert!(map.learn(&pmt(&[(0x1B, 0x100), (0x86, 0x1F0)])).is_empty());
        assert_eq!(map.kind(0x1F0), PidKind::Sections);
        assert_eq!(map.kind(0x100), PidKind::Pes);
        assert_eq!(map.kind(PID_PAT), PidKind::Table);
        // A repetition changes nothing.
        assert!(map.learn(&pmt(&[(0x1B, 0x100), (0x86, 0x1F0)])).is_empty());
        // A version that drops the cues and recodes the video makes the cue
        // PID plain again, and names both for flushing.
        assert_eq!(map.learn(&pmt(&[(0x24, 0x100)])), [0x100, 0x1F0]);
        assert_eq!(map.kind(0x1F0), PidKind::Pes);
    }
}
