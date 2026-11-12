//! Writing transport packets: PSI sections and PES packets cut into
//! 188-byte packets, with a continuity counter per PID.

use bytes::{BufMut, BytesMut};

use crate::packet::{SYNC_BYTE, TS_PACKET_SIZE};
use crate::pes::{Timestamp, has_optional_header};

/// The payload room of a packet without an adaptation field.
const PAYLOAD: usize = TS_PACKET_SIZE - 4;

/// The 33-bit range of PTS, DTS, and the PCR base.
const WRAP: u64 = 1 << 33;

/// A program clock reference, in ticks of the 27 MHz system clock.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Pcr(pub u64);

impl Pcr {
    /// The PCR at `ticks` of the 90 kHz clock.
    pub const fn from_90khz(ticks: u64) -> Self {
        Self(ticks.saturating_mul(300))
    }

    /// The 33-bit base, in ticks of the 90 kHz clock.
    pub const fn base(self) -> u64 {
        (self.0 / 300) % WRAP
    }

    /// The 9-bit extension, in ticks of the 27 MHz clock below the base.
    pub const fn extension(self) -> u16 {
        (self.0 % 300) as u16
    }
}

/// What a PES packet's header says.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PesHeader {
    /// The `stream_id`: `0xE0` for video, `0xC0` for audio, `0xBD` for
    /// private data, for example.
    pub stream_id: u8,
    /// The presentation timestamp, written modulo 2³³.
    pub pts: Option<Timestamp>,
    /// The decode timestamp, written when it differs from the PTS and a PTS
    /// is present.
    pub dts: Option<Timestamp>,
    /// `data_alignment_indicator`: the payload starts with an access unit.
    pub data_alignment: bool,
}

/// The adaptation field of a unit's first packet.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct AdaptationField {
    /// A program clock reference.
    pub pcr: Option<Pcr>,
    /// `random_access_indicator`: decoding can start in this packet, as at a
    /// keyframe.
    pub random_access: bool,
    /// `discontinuity_indicator`: the system time base jumps here, so the
    /// PCR does.
    pub discontinuity: bool,
}

impl AdaptationField {
    fn is_empty(&self) -> bool {
        self.pcr.is_none() && !self.random_access && !self.discontinuity
    }

    /// The flags and PCR bytes, after the length byte.
    fn len(&self) -> usize {
        if self.is_empty() {
            0
        } else {
            1 + if self.pcr.is_some() { 6 } else { 0 }
        }
    }
}

/// Cuts PSI sections and PES packets into transport packets, keeping each
/// PID's continuity counter.
///
/// Packets are appended to a [`BytesMut`], so a caller can collect a unit's
/// packets, or several units', and split them off without copying.
///
/// ```
/// use bdtss::{
///     AdaptationField, BytesMut, DataKind, Packetizer, Pcr, PesHeader, PushDemuxer, Timestamp,
/// };
///
/// let mut packets = Packetizer::new();
/// let mut out = BytesMut::new();
/// let header = PesHeader {
///     stream_id: 0xC0,
///     pts: Some(Timestamp(90_000)),
///     dts: None,
///     data_alignment: true,
/// };
/// let field = AdaptationField { pcr: Some(Pcr::from_90khz(80_000)), ..Default::default() };
/// packets.pes(0x101, &header, &[b"some ", b"audio"].map(|part| &part[..]), field, &mut out);
/// assert_eq!(out.len(), 188);
///
/// let mut units = Vec::new();
/// let mut demuxer = PushDemuxer::new();
/// demuxer.push(out.freeze(), |unit| units.push(unit));
/// demuxer.flush(|unit| units.push(unit));
/// let DataKind::Pes(pes) = &units[0].kind else { unreachable!() };
/// assert_eq!((&pes.data[..], pes.pts), (&b"some audio"[..], Some(Timestamp(90_000))));
/// ```
#[derive(Clone)]
pub struct Packetizer {
    /// The last continuity counter each PID used.
    counters: Box<[u8; 1 << 13]>,
}

impl Packetizer {
    /// A packetizer whose PIDs all start their counters at 0.
    pub fn new() -> Self {
        Self {
            counters: Box::new([0x0F; 1 << 13]),
        }
    }

    /// Appends `section` on `pid`: a pointer field, the section, and `0xFF`
    /// stuffing to the end of its last packet.
    pub fn section(&mut self, pid: u16, section: &[u8], out: &mut BytesMut) {
        let mut data = Parts::new(&[0], std::slice::from_ref(&section));
        let mut start = true;
        while !data.is_empty() {
            let take = data.remaining.min(PAYLOAD);
            self.header(out, pid, start, 0b01, true);
            data.copy_to(out, take);
            out.put_bytes(0xFF, PAYLOAD - take);
            start = false;
        }
    }

    /// Appends a PES packet on `pid` carrying the concatenation of
    /// `payload`, with `field` in its first packet. Its last packet is
    /// filled by stuffing in its adaptation field.
    ///
    /// `PES_packet_length` is written when it fits in 16 bits, and is 0,
    /// unbounded, otherwise.
    pub fn pes(
        &mut self,
        pid: u16,
        header: &PesHeader,
        payload: &[&[u8]],
        field: AdaptationField,
        out: &mut BytesMut,
    ) {
        let length = payload.iter().map(|part| part.len()).sum();
        let (head, head_len) = pes_header(header, length);
        let mut data = Parts::new(&head[..head_len], payload);
        let mut field = field;
        let mut start = true;
        while start || !data.is_empty() {
            self.packet(out, pid, start, field, &mut data);
            field = AdaptationField::default();
            start = false;
        }
    }

    /// Appends a packet on `pid` that carries only an adaptation field with
    /// `pcr`. It carries no payload, so the PID's counter does not move.
    pub fn pcr(&mut self, pid: u16, pcr: Pcr, discontinuity: bool, out: &mut BytesMut) {
        let field = AdaptationField {
            pcr: Some(pcr),
            random_access: false,
            discontinuity,
        };
        self.packet(out, pid, false, field, &mut Parts::new(&[], &[]));
    }

    /// One packet of `data`, with `field` and as much stuffing as fills it.
    fn packet(
        &mut self,
        out: &mut BytesMut,
        pid: u16,
        start: bool,
        field: AdaptationField,
        data: &mut Parts<'_>,
    ) {
        let flags = field.len();
        let room = PAYLOAD - if flags > 0 { 1 + flags } else { 0 };
        let take = data.remaining.min(room);
        let stuffing = room - take;
        // The adaptation field, its length byte included.
        let size = match flags {
            0 => stuffing,
            _ => 1 + flags + stuffing,
        };
        let control = match (size > 0, take > 0) {
            (true, true) => 0b11,
            (true, false) => 0b10,
            _ => 0b01,
        };
        self.header(out, pid, start, control, take > 0);
        if size > 0 {
            out.put_u8((size - 1) as u8);
        }
        if size > 1 {
            out.put_u8(
                (u8::from(field.discontinuity) << 7)
                    | (u8::from(field.random_access) << 6)
                    | (u8::from(field.pcr.is_some()) << 4),
            );
            if let Some(pcr) = field.pcr {
                put_pcr(out, pcr);
            }
            out.put_bytes(0xFF, size - 2 - if field.pcr.is_some() { 6 } else { 0 });
        }
        data.copy_to(out, take);
    }

    /// The 4-byte header; a packet with a payload takes the PID's next
    /// counter.
    fn header(
        &mut self,
        out: &mut BytesMut,
        pid: u16,
        start: bool,
        control: u8,
        payload: bool,
    ) {
        let counter = &mut self.counters[usize::from(pid & 0x1FFF)];
        if payload {
            *counter = (*counter + 1) & 0x0F;
        }
        out.put_u8(SYNC_BYTE);
        out.put_u16((u16::from(start) << 14) | (pid & 0x1FFF));
        out.put_u8((control << 4) | *counter);
    }
}

impl Default for Packetizer {
    fn default() -> Self {
        Self::new()
    }
}

impl std::fmt::Debug for Packetizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Packetizer").finish_non_exhaustive()
    }
}

/// A PES header for a payload of `length` bytes, and its size.
fn pes_header(header: &PesHeader, length: usize) -> ([u8; 19], usize) {
    let mut head = [0u8; 19];
    head[..4].copy_from_slice(&[0, 0, 1, header.stream_id]);
    if !has_optional_header(header.stream_id) {
        head[4..6].copy_from_slice(&packet_length(length).to_be_bytes());
        return (head, 6);
    }
    let dts = header.dts.filter(|&dts| Some(dts) != header.pts);
    let (flags, data) = match (header.pts, dts) {
        (Some(pts), Some(dts)) => {
            head[9..14].copy_from_slice(&timestamp(0b0011, pts));
            head[14..19].copy_from_slice(&timestamp(0b0001, dts));
            (0b11, 10)
        }
        (Some(pts), None) => {
            head[9..14].copy_from_slice(&timestamp(0b0010, pts));
            (0b10, 5)
        }
        (None, _) => (0, 0),
    };
    head[4..6].copy_from_slice(&packet_length(3 + data + length).to_be_bytes());
    // The '10' marker, then data_alignment_indicator.
    head[6] = 0x80 | (u8::from(header.data_alignment) << 2);
    head[7] = flags << 6;
    head[8] = data as u8;
    (head, 9 + data)
}

/// `PES_packet_length` for `length` bytes after it: 0, unbounded, past 16
/// bits.
fn packet_length(length: usize) -> u16 {
    u16::try_from(length).unwrap_or(0)
}

/// A 33-bit timestamp with its 4-bit prefix and marker bits.
fn timestamp(prefix: u8, at: Timestamp) -> [u8; 5] {
    let value = at.ticks().rem_euclid(WRAP as i64) as u64;
    [
        (prefix << 4) | ((value >> 29) as u8 & 0x0E) | 0x01,
        (value >> 22) as u8,
        ((value >> 14) as u8 & 0xFE) | 0x01,
        (value >> 7) as u8,
        ((value << 1) as u8 & 0xFE) | 0x01,
    ]
}

/// A PCR: its 33-bit base, six reserved bits, and its 9-bit extension.
fn put_pcr(out: &mut BytesMut, pcr: Pcr) {
    let (base, extension) = (pcr.base(), pcr.extension());
    out.put_u32((base >> 1) as u32);
    out.put_u8(((base as u8 & 0x01) << 7) | 0x7E | ((extension >> 8) as u8 & 0x01));
    out.put_u8(extension as u8);
}

/// A cursor over a header and the parts of a payload.
struct Parts<'a> {
    current: &'a [u8],
    rest: std::slice::Iter<'a, &'a [u8]>,
    remaining: usize,
}

impl<'a> Parts<'a> {
    fn new(head: &'a [u8], parts: &'a [&'a [u8]]) -> Self {
        Self {
            current: head,
            rest: parts.iter(),
            remaining: head.len() + parts.iter().map(|part| part.len()).sum::<usize>(),
        }
    }

    fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    /// Appends the next `count` bytes, which must remain.
    fn copy_to(&mut self, out: &mut BytesMut, mut count: usize) {
        self.remaining -= count;
        while count > 0 {
            while self.current.is_empty() {
                self.current = self.rest.next().copied().unwrap_or_default();
            }
            let (now, later) = self.current.split_at(count.min(self.current.len()));
            out.put_slice(now);
            self.current = later;
            count -= now.len();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{DataKind, PushDemuxer, packet};

    fn header(stream_id: u8, pts: Option<i64>, dts: Option<i64>) -> PesHeader {
        PesHeader {
            stream_id,
            pts: pts.map(Timestamp),
            dts: dts.map(Timestamp),
            data_alignment: true,
        }
    }

    fn parsed(out: &BytesMut) -> Vec<packet::Packet> {
        out.chunks(TS_PACKET_SIZE)
            .map(|packet| packet::parse_packet(packet).unwrap())
            .collect()
    }

    fn demux(out: BytesMut) -> Vec<crate::DemuxerData> {
        let mut units = Vec::new();
        let mut demuxer = PushDemuxer::new();
        demuxer.push(out.freeze(), |unit| units.push(unit));
        demuxer.flush(|unit| units.push(unit));
        units
    }

    /// The PCR of a packet's adaptation field.
    fn pcr_of(packet: &[u8]) -> Option<(u64, u16)> {
        if packet[3] & 0x20 == 0 || packet[4] == 0 || packet[5] & 0x10 == 0 {
            return None;
        }
        let bytes = &packet[6..12];
        let base = (u64::from(bytes[0]) << 25)
            | (u64::from(bytes[1]) << 17)
            | (u64::from(bytes[2]) << 9)
            | (u64::from(bytes[3]) << 1)
            | u64::from(bytes[4] >> 7);
        let extension = (u16::from(bytes[4] & 0x01) << 8) | u16::from(bytes[5]);
        Some((base, extension))
    }

    #[test]
    fn pes_payloads_of_any_length_fill_whole_packets() {
        for length in [
            0, 1, 160, 169, 170, 171, 183, 184, 185, 367, 368, 1_000, 70_000,
        ] {
            let data: Vec<u8> = (0..length).map(|i| i as u8).collect();
            let (head, tail) = data.split_at(length / 3);
            let mut packets = Packetizer::new();
            let mut out = BytesMut::new();
            let header = header(0xE0, Some(900_000), Some(897_000));
            packets.pes(
                0x100,
                &header,
                &[head, &[], tail],
                AdaptationField::default(),
                &mut out,
            );
            assert_eq!(out.len() % TS_PACKET_SIZE, 0, "{length}");
            let parsed = parsed(&out);
            assert!(parsed[0].header.payload_unit_start);
            assert!(parsed[1..].iter().all(|p| !p.header.payload_unit_start));
            let counters: Vec<u8> =
                parsed.iter().map(|p| p.header.continuity_counter).collect();
            assert!(
                counters
                    .iter()
                    .enumerate()
                    .all(|(n, &cc)| usize::from(cc) == n % 16)
            );

            let units = demux(out);
            let [unit] = &units[..] else {
                panic!("{length}: expected one unit, got {}", units.len())
            };
            let DataKind::Pes(pes) = &unit.kind else {
                panic!("expected a PES")
            };
            assert_eq!(pes.data, data, "{length}");
            assert_eq!(
                (pes.pts, pes.dts),
                (Some(Timestamp(900_000)), Some(Timestamp(897_000)))
            );
            assert!(!pes.corrupt);
        }
    }

    #[test]
    fn short_pes_packets_declare_their_length_and_long_ones_do_not() {
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        let audio = header(0xC0, Some(1), None);
        packets.pes(
            0x101,
            &audio,
            &[&[0xAB; 300]],
            AdaptationField::default(),
            &mut out,
        );
        // PTS only: 3 header bytes, 5 for the PTS, and the payload.
        assert_eq!(&out[4..10], &[0, 0, 1, 0xC0, 0x01, 0x34]);
        assert_eq!(out[11] >> 6, 0b10, "PTS only");
        out.clear();
        let video = header(0xE0, Some(3_000), Some(3_000));
        packets.pes(
            0x100,
            &video,
            &[&vec![0; 70_000]],
            AdaptationField::default(),
            &mut out,
        );
        assert_eq!(&out[4..10], &[0, 0, 1, 0xE0, 0, 0], "unbounded");
        assert_eq!(out[11] >> 6, 0b10, "a DTS equal to the PTS is left out");
        assert_eq!(out[10], 0x84, "data alignment");
    }

    #[test]
    fn timestamps_wrap_at_33_bits() {
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        let header = header(0xC0, Some((1 << 33) + 5), Some(-1));
        packets.pes(
            0x101,
            &header,
            &[&[1, 2, 3]],
            AdaptationField::default(),
            &mut out,
        );
        let units = demux(out);
        let DataKind::Pes(pes) = &units[0].kind else {
            panic!("expected a PES")
        };
        assert_eq!(
            (pes.pts, pes.dts),
            (Some(Timestamp(5)), Some(Timestamp((1 << 33) - 1)))
        );
    }

    #[test]
    fn adaptation_fields_carry_pcr_and_flags() {
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        let field = AdaptationField {
            pcr: Some(Pcr((1 << 33) * 300 + 2 * 300 + 299)),
            random_access: true,
            discontinuity: false,
        };
        packets.pes(
            0x100,
            &header(0xE0, Some(10), None),
            &[&[0; 400]],
            field,
            &mut out,
        );
        let first = &out[..TS_PACKET_SIZE];
        assert_eq!(pcr_of(first), Some((2, 299)), "the base wraps at 33 bits");
        assert_eq!(first[5] & 0x40, 0x40, "random access");
        assert_eq!(pcr_of(&out[TS_PACKET_SIZE..2 * TS_PACKET_SIZE]), None);

        // A PCR-only packet: adaptation field and no payload, so the
        // counter stays.
        out.clear();
        packets.pcr(0x100, Pcr::from_90khz(90_000), true, &mut out);
        let parsed = parsed(&out);
        assert!(!parsed[0].header.has_payload && parsed[0].header.discontinuity);
        assert_eq!(parsed[0].header.continuity_counter, 2, "the PES's last");
        assert_eq!(pcr_of(&out), Some((90_000, 0)));
        assert_eq!(out[4], 183);
    }

    #[test]
    fn single_bytes_of_stuffing_use_an_empty_adaptation_field() {
        // 183 bytes of PES: 9 of header, 5 of PTS, and 169 of payload.
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        packets.pes(
            0x101,
            &header(0xC0, Some(0), None),
            &[&[7; 169]],
            AdaptationField::default(),
            &mut out,
        );
        assert_eq!(out.len(), TS_PACKET_SIZE);
        assert_eq!(out[3] >> 4, 0b11);
        assert_eq!(out[4], 0, "a length byte alone");
        let units = demux(out);
        let DataKind::Pes(pes) = &units[0].kind else {
            panic!("expected a PES")
        };
        assert_eq!(pes.data.len(), 169);
    }

    #[test]
    fn sections_are_pointed_to_and_stuffed() {
        let pat = crate::Pat {
            transport_stream_id: 1,
            version: 0,
            current_next_indicator: true,
            programs: vec![crate::PatProgram {
                program_number: 1,
                pmt_pid: 0x1000,
            }],
        };
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        packets.section(0, &pat.to_section().unwrap(), &mut out);
        assert_eq!(out.len(), TS_PACKET_SIZE);
        assert_eq!(out[4], 0, "pointer field");
        assert!(out[5 + 16..].iter().all(|&byte| byte == 0xFF));
        let units = demux(out);
        assert!(matches!(&units[0].kind, DataKind::Pat(parsed) if *parsed == pat));

        // A section longer than a packet continues without a pointer field.
        let long = vec![0x42; 400];
        out = BytesMut::new();
        packets.section(0x30, &long, &mut out);
        let parsed = parsed(&out);
        assert_eq!(parsed.len(), 3);
        assert_eq!(
            parsed
                .iter()
                .map(|p| p.header.payload_unit_start)
                .collect::<Vec<_>>(),
            [true, false, false]
        );
    }

    #[test]
    fn counters_wrap_per_pid() {
        let mut packets = Packetizer::new();
        let mut out = BytesMut::new();
        for _ in 0..20 {
            packets.section(0, &[0x00, 0xB0, 0x01, 0xFF], &mut out);
            packets.section(0x1000, &[0x02, 0xB0, 0x01, 0xFF], &mut out);
        }
        let parsed = parsed(&out);
        for pid in [0, 0x1000] {
            let counters: Vec<u8> = parsed
                .iter()
                .filter(|p| p.header.pid == pid)
                .map(|p| p.header.continuity_counter)
                .collect();
            assert_eq!(
                counters,
                (0..20).map(|n| (n % 16) as u8).collect::<Vec<_>>()
            );
        }
    }
}
