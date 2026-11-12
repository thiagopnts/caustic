//! The push demuxer: transport stream bytes in, parsed units out, with no
//! I/O of its own.

use std::fmt;

use bytes::{Bytes, BytesMut};

use crate::accumulator::{Accumulators, PidKind, ProgramMap, Unit, concat_payloads};
use crate::demuxer::{DataKind, DemuxerData, PacketSize, PacketsParser, ParseOutcome};
use crate::packet::{self, NULL_PID, Packet, SYNC_BYTE, TS_PACKET_SIZE};
use crate::pes::{is_pes_payload, parse_pes};
use crate::psi::{
    PID_PAT, TABLE_ID_PAT, TABLE_ID_PMT, parse_pat_section, parse_pmt_section,
};

/// A sans-I/O MPEG-TS demuxer: push transport stream bytes in, and parsed
/// units come out.
///
/// [`push`](Self::push) takes chunks of any size and alignment, such as SRT
/// payloads or file reads. Packets are slices of the chunks, so a unit that
/// fits in one packet is never copied, and one that spans packets is joined
/// once; only a packet split between two chunks is copied whole. After
/// garbage or a lost byte, the demuxer finds the packet boundaries again.
///
/// Units come out as they complete: a PAT, a PMT, or a private section as
/// soon as it is whole, and a PES packet when the next one on its PID starts.
/// Private sections come from PIDs a PMT declares as carrying them, such as
/// SCTE-35's. [`flush`](Self::flush) emits what is left when the stream ends,
/// and [`reset`](Self::reset) forgets the packet state, as a reconnect
/// requires, while keeping what the tables declared.
///
/// A PES packet whose continuity counters skip still comes out, marked
/// [`corrupt`](crate::Pes::corrupt). Packets with the transport error flag
/// set are dropped, since even their PID may be wrong; the gap they leave
/// marks their PES.
///
/// ```
/// use bdtss::{Bytes, DataKind, PushDemuxer};
///
/// let stream = Bytes::from_static(include_bytes!("../testdata/bbb_clip.ts"));
/// let mut demuxer = PushDemuxer::new();
/// let mut pes = 0;
/// let mut count = |unit: bdtss::DemuxerData| {
///     if let DataKind::Pes(_) = unit.kind {
///         pes += 1;
///     }
/// };
/// // Chunks of any size work, such as SRT's 1316-byte payloads.
/// for start in (0..stream.len()).step_by(1316) {
///     demuxer.push(stream.slice(start..(start + 1316).min(stream.len())), &mut count);
/// }
/// demuxer.flush(&mut count);
/// assert_eq!(pes, 19); // 16 video and 3 audio
/// ```
pub struct PushDemuxer {
    packet_size: PacketSize,
    /// Bytes held over from earlier chunks: the start of a packet they cut
    /// off, or, out of sync, a candidate packet waiting for confirmation.
    partial: BytesMut,
    /// Whether packets are where the framing puts them. Out of sync, a
    /// candidate packet counts only once another sync byte follows it.
    in_sync: bool,
    accumulators: Accumulators,
    parsing: Parsing,
}

impl PushDemuxer {
    /// A demuxer for raw 188-byte transport packets.
    pub fn new() -> Self {
        Self::with_packet_size(PacketSize::Ts)
    }

    /// A demuxer for a specific [`PacketSize`] framing.
    pub fn with_packet_size(packet_size: PacketSize) -> Self {
        Self {
            packet_size,
            partial: BytesMut::new(),
            in_sync: true,
            accumulators: Accumulators::default(),
            parsing: Parsing::default(),
        }
    }

    /// Installs a callback that sees each completed packet group before the
    /// demuxer's own parsing, to intercept PIDs it doesn't handle itself.
    pub fn with_parser<F>(mut self, parser: F) -> Self
    where
        F: FnMut(&[Packet]) -> ParseOutcome + Send + 'static,
    {
        self.parsing.parser = Some(Box::new(parser));
        self
    }

    /// The framing this demuxer expects.
    pub fn packet_size(&self) -> PacketSize {
        self.packet_size
    }

    /// Demuxes the next chunk of the stream, emitting every unit it
    /// completes.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "demux_push",
            level = "trace",
            skip_all,
            fields(bytes = data.len())
        )
    )]
    pub fn push(&mut self, mut data: Bytes, mut out: impl FnMut(DemuxerData)) {
        let stride = self.packet_size.stride();
        if !self.partial.is_empty() {
            if !self.in_sync {
                // Rare: gather bytes until a candidate can be confirmed.
                self.partial.extend_from_slice(&data);
                let buffered = self.partial.split().freeze();
                self.scan(buffered, false, &mut out);
                return;
            }
            let need = stride - self.partial.len();
            if data.len() < need {
                self.partial.extend_from_slice(&data);
                return;
            }
            self.partial.extend_from_slice(&data.split_to(need));
            let joined = self.partial.split().freeze();
            if joined[self.packet_size.sync_offset()] == SYNC_BYTE {
                self.packet(joined, &mut out);
            } else {
                // Sync was lost in the bytes held over: search again from the
                // byte after their start, on into the new chunk.
                self.lost_sync();
                let mut rescan = BytesMut::with_capacity(stride - 1 + data.len());
                rescan.extend_from_slice(&joined[1..]);
                rescan.extend_from_slice(&data);
                data = rescan.freeze();
            }
        }
        self.scan(data, false, &mut out);
    }

    /// Emits the units still open at the end of the stream: the PAT first,
    /// then the PMTs, so they still route the units after them.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "drain", level = "trace", skip_all)
    )]
    pub fn flush(&mut self, mut out: impl FnMut(DemuxerData)) {
        // A candidate that waited for confirmation has none coming.
        let held = self.partial.split().freeze();
        if held.len() >= self.packet_size.stride() {
            self.scan(held, true, &mut out);
        }
        self.partial.clear();
        self.in_sync = true;
        let Self {
            accumulators,
            parsing,
            ..
        } = self;
        let tables = std::iter::once(PID_PAT).chain(parsing.map.pmt_pids());
        for pid in tables {
            if let Some(unit) = accumulators.take(pid) {
                parsing.process(unit, &mut out);
                parsing.settle(accumulators, &mut out);
            }
        }
        for pid in accumulators.open() {
            if let Some(unit) = accumulators.take(pid) {
                parsing.process(unit, &mut out);
            }
        }
    }

    /// Forgets the packet state: partial packets, open units, and
    /// continuity counters, as when a source reconnects. What the PAT and
    /// PMTs declared is kept.
    pub fn reset(&mut self) {
        self.partial.clear();
        self.in_sync = true;
        self.accumulators.clear();
    }

    /// Cuts packets out of `data`, holding back a trailing partial packet,
    /// or a candidate packet that the end of `data` keeps from being
    /// confirmed, unless `data` ends the stream.
    fn scan(&mut self, data: Bytes, end: bool, out: &mut impl FnMut(DemuxerData)) {
        let stride = self.packet_size.stride();
        let sync = self.packet_size.sync_offset();
        let mut pos = 0;
        while data.len() - pos >= stride {
            let at = pos + sync;
            if data[at] == SYNC_BYTE {
                let next = data.get(at + stride);
                if self.in_sync || next == Some(&SYNC_BYTE) || (next.is_none() && end) {
                    self.in_sync = true;
                    self.packet(data.slice(pos..pos + stride), out);
                    pos += stride;
                    continue;
                }
                if next.is_none() {
                    break; // wait for the byte that confirms it
                }
            }
            self.lost_sync();
            // A packet can only start where a sync byte follows it by the
            // framing's offset.
            pos = match memchr::memchr(SYNC_BYTE, &data[at + 1..]) {
                Some(i) => pos + 1 + i,
                None => data.len() - sync,
            };
        }
        self.partial.extend_from_slice(&data[pos..]);
    }

    fn lost_sync(&mut self) {
        if std::mem::take(&mut self.in_sync) {
            log::debug!("lost transport stream sync, searching for the next packet");
        }
    }

    /// Routes one packet, given with its framing, to its PID's reassembly.
    fn packet(&mut self, framed: Bytes, out: &mut impl FnMut(DemuxerData)) {
        let sync = self.packet_size.sync_offset();
        let Ok(packet) = packet::parse(framed.slice(sync..sync + TS_PACKET_SIZE)) else {
            return;
        };
        if packet.header.transport_error {
            log::trace!("dropping a packet with the transport error flag set");
            return;
        }
        if packet.header.pid == NULL_PID {
            return;
        }
        let kind = self.parsing.map.kind(packet.header.pid);
        let Self {
            accumulators,
            parsing,
            ..
        } = self;
        accumulators.add(packet, kind, &mut |unit| parsing.process(unit, out));
        parsing.settle(accumulators, out);
    }
}

impl Default for PushDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl fmt::Debug for PushDemuxer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PushDemuxer")
            .field("packet_size", &self.packet_size)
            .field("in_sync", &self.in_sync)
            .field("parser", &self.parsing.parser.is_some())
            .finish_non_exhaustive()
    }
}

/// Everything that turns reassembled units into [`DemuxerData`].
#[derive(Default)]
struct Parsing {
    map: ProgramMap,
    parser: Option<PacketsParser>,
    /// Tables held back until the open units of the PIDs they change are
    /// out, with those PIDs.
    held: Vec<DemuxerData>,
    flush_first: Vec<u16>,
}

impl Parsing {
    /// Runs the parser callback, then the standard parsing, for one unit.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "process_packets",
            level = "trace",
            skip_all,
            fields(packets = unit.packets.len(), pid = unit.pid)
        )
    )]
    fn process(&mut self, unit: Unit, out: &mut impl FnMut(DemuxerData)) {
        let pid = unit.pid;
        if let Some(parser) = self.parser.as_mut()
            && let ParseOutcome::Skip(results) = parser(&unit.packets)
        {
            for data in results {
                self.table(data, out);
            }
            return;
        }

        let payload = concat_payloads(&unit.packets);
        if payload.is_empty() {
            return;
        }
        match self.map.kind(pid) {
            PidKind::Table => {
                for data in parse_psi_sections(payload, pid) {
                    self.table(data, out);
                }
            }
            PidKind::Sections => private_sections(payload, |section| {
                out(DemuxerData {
                    pid,
                    kind: DataKind::Section(section),
                })
            }),
            PidKind::Pes => {
                if is_pes_payload(&payload)
                    && let Ok(mut pes) = parse_pes(payload)
                {
                    pes.corrupt = unit.corrupt;
                    pes.discontinuity = unit.discontinuity;
                    out(DemuxerData {
                        pid,
                        kind: DataKind::Pes(pes),
                    });
                }
            }
        }
    }

    /// Learns from a table, and emits it, unless the PIDs it drops or
    /// changes still have open units, which belong before it.
    fn table(&mut self, data: DemuxerData, out: &mut impl FnMut(DemuxerData)) {
        let changed = self.map.learn(&data);
        if changed.is_empty() && self.held.is_empty() {
            out(data);
        } else {
            self.flush_first.extend(changed);
            self.held.push(data);
        }
    }

    /// Emits the open units of the PIDs held tables change, then the tables.
    fn settle(
        &mut self,
        accumulators: &mut Accumulators,
        out: &mut impl FnMut(DemuxerData),
    ) {
        if self.held.is_empty() {
            return;
        }
        for pid in std::mem::take(&mut self.flush_first) {
            if let Some(unit) = accumulators.take(pid) {
                log::debug!(
                    "closing the last unit of pid {pid} before its table changes"
                );
                self.process(unit, out);
            }
        }
        for data in self.held.drain(..) {
            out(data);
        }
    }
}

/// Walks the PSI sections in one reassembled payload, emitting a
/// [`DemuxerData`] per PAT/PMT section. A section that fails to parse (bad
/// CRC, too short) discards the whole payload.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(pid, bytes = payload.len()))
)]
fn parse_psi_sections(payload: Bytes, pid: u16) -> Vec<DemuxerData> {
    let mut results = Vec::new();
    let Some(&pointer) = payload.first() else {
        return results;
    };
    let mut offset = 1 + usize::from(pointer);
    while offset + 3 <= payload.len() {
        let table_id = payload[offset];
        // Stuffing ends the sections, and so does a clear
        // section_syntax_indicator: zero padding.
        if table_id == 0xFF || payload[offset + 1] & 0x80 == 0 {
            break;
        }
        let section_length = (usize::from(payload[offset + 1] & 0x0F) << 8)
            | usize::from(payload[offset + 2]);
        let section_end = offset + 3 + section_length;
        if section_end > payload.len() {
            break;
        }
        let section = payload.slice(offset..section_end);
        let parsed = match table_id {
            TABLE_ID_PAT => parse_pat_section(section).map(DataKind::Pat),
            TABLE_ID_PMT => parse_pmt_section(section).map(DataKind::Pmt),
            _ => {
                offset = section_end; // another table: skip it
                continue;
            }
        };
        match parsed {
            Ok(kind) => {
                match &kind {
                    DataKind::Pat(pat) => {
                        log::debug!("PAT on pid {pid}: {} programs", pat.programs.len());
                    }
                    DataKind::Pmt(pmt) => log::debug!(
                        "PMT on pid {pid}: program {}, {} streams",
                        pmt.program_number,
                        pmt.elementary_streams.len()
                    ),
                    _ => {}
                }
                results.push(DemuxerData { pid, kind });
            }
            Err(error) => {
                if let crate::ParseError::CrcMismatch { .. } = error {
                    log::warn!("discarding PSI on pid {pid}: {error}");
                }
                return Vec::new();
            }
        }
        offset = section_end;
    }
    results
}

/// Walks the private sections in one reassembled payload. Their
/// `section_syntax_indicator` may be clear, as SCTE-35's is, so only
/// stuffing ends them.
fn private_sections(payload: Bytes, mut emit: impl FnMut(Bytes)) {
    let Some(&pointer) = payload.first() else {
        return;
    };
    let mut offset = 1 + usize::from(pointer);
    while offset + 3 <= payload.len() && payload[offset] != 0xFF {
        let section_length = (usize::from(payload[offset + 1] & 0x0F) << 8)
            | usize::from(payload[offset + 2]);
        let end = offset + 3 + section_length;
        if end > payload.len() {
            log::debug!("dropping a truncated section");
            return;
        }
        emit(payload.slice(offset..end));
        offset = end;
    }
}
