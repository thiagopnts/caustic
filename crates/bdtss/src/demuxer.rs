//! The streaming demuxer: an [`Iterator`] over the parsed units of a transport
//! stream read from any [`Read`] source.

use std::io::{self, ErrorKind, Read};

use bytes::Bytes;

use crate::accumulator::{PacketPool, ProgramMap, concat_payloads};
use crate::packet::{Packet, SYNC_BYTE, TS_PACKET_SIZE, parse_packet};
use crate::pes::{Pes, is_pes_payload, parse_pes};
use crate::psi::{
    Pat, Pmt, TABLE_ID_PAT, TABLE_ID_PMT, parse_pat_section, parse_pmt_section,
};

/// The on-wire size of each transport-stream packet.
///
/// Every container wraps the same 188-byte TS packet; the variants differ only
/// in framing. Unlike a raw byte count, this can't be set to a value that
/// silently breaks parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum PacketSize {
    /// Raw 188-byte transport stream. The sync byte is at offset 0.
    #[default]
    Ts,
    /// 192-byte M2TS / BDAV: a 4-byte `TP_extra_header` precedes each packet,
    /// so the sync byte is at offset 4.
    M2ts,
    /// 204-byte DVB: a 16-byte Reed–Solomon FEC trailer follows each packet;
    /// the sync byte is at offset 0.
    Dvb,
}

impl PacketSize {
    /// Bytes consumed from the stream per packet.
    pub const fn stride(self) -> usize {
        match self {
            Self::Ts => 188,
            Self::M2ts => 192,
            Self::Dvb => 204,
        }
    }

    /// Offset of the 188-byte TS packet (the `0x47` sync byte) within a stride.
    const fn sync_offset(self) -> usize {
        match self {
            Self::M2ts => 4,
            Self::Ts | Self::Dvb => 0,
        }
    }
}

/// Detects the [`PacketSize`] of a transport stream from a sample of its bytes.
///
/// Candidate sync bytes are scored by their position modulo each candidate
/// stride; the stride whose score beats the median of the three wins. Pass at
/// least a few kilobytes for a reliable result. Returns `None` when no size
/// stands out (the caller should then assume [`PacketSize::Ts`]).
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = buf.len()))
)]
pub fn detect_packet_size(buf: &[u8]) -> Option<PacketSize> {
    fn analyze(buf: &[u8], stride: usize) -> i32 {
        let mut stat = vec![0i32; stride];
        let mut stat_all = 0i32;
        let mut best = 0i32;
        for (i, &b) in buf.iter().enumerate().take(buf.len().saturating_sub(3)) {
            if b == SYNC_BYTE {
                let x = i % stride;
                stat[x] += 1;
                stat_all += 1;
                best = best.max(stat[x]);
            }
        }
        best - (stat_all - 10 * best).max(0) / 10
    }

    let s188 = analyze(buf, 188);
    let s192 = analyze(buf, 192);
    let s204 = analyze(buf, 204);
    // Median of the three scores; the winner must strictly exceed it.
    let (lo, hi) = (s188.min(s192), s188.max(s192));
    let margin = lo.max(hi.min(s204));

    if s188 > margin {
        Some(PacketSize::Ts)
    } else if s192 > margin {
        Some(PacketSize::M2ts)
    } else if s204 > margin {
        Some(PacketSize::Dvb)
    } else {
        None
    }
}

/// What a [`PacketsParser`] callback decides for a group of packets.
#[derive(Debug)]
#[non_exhaustive]
pub enum ParseOutcome {
    /// Let the demuxer perform its standard PSI/PES parsing for this group.
    Continue,
    /// Skip standard parsing and emit these results instead (may be empty, to
    /// silently intercept and drop the group — e.g. for SCTE-35).
    Skip(Vec<DemuxerData>),
}

/// A callback invoked with each completed packet group *before* standard
/// parsing, for intercepting PIDs the demuxer doesn't handle itself.
///
/// The bound is `Send` so a [`Demuxer`] carrying a parser can be moved to a
/// blocking worker thread (e.g. `tokio::task::spawn_blocking`).
pub type PacketsParser = Box<dyn FnMut(&[Packet]) -> ParseOutcome + Send>;

/// One parsed unit emitted by the [`Demuxer`]: a PAT, a PMT, or a PES packet,
/// tagged with the PID it arrived on.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DemuxerData {
    /// The PID the unit was carried on. For a PES packet this is the elementary
    /// stream PID used to route audio/video; for a PAT it is always 0.
    pub pid: u16,
    /// The parsed payload.
    pub kind: DataKind,
}

/// The payload of a [`DemuxerData`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DataKind {
    /// A Program Association Table.
    Pat(Pat),
    /// A Program Map Table.
    Pmt(Pmt),
    /// A reassembled PES packet.
    Pes(Pes),
}

impl DemuxerData {
    /// Borrows the PAT, if this unit is one.
    pub fn pat(&self) -> Option<&Pat> {
        match &self.kind {
            DataKind::Pat(p) => Some(p),
            _ => None,
        }
    }

    /// Borrows the PMT, if this unit is one.
    pub fn pmt(&self) -> Option<&Pmt> {
        match &self.kind {
            DataKind::Pmt(p) => Some(p),
            _ => None,
        }
    }

    /// Borrows the PES packet, if this unit is one.
    pub fn pes(&self) -> Option<&Pes> {
        match &self.kind {
            DataKind::Pes(p) => Some(p),
            _ => None,
        }
    }
}

/// An MPEG-TS demuxer that reads packets from a [`Read`] source and yields
/// parsed [`DemuxerData`] units.
///
/// The demuxer is an [`Iterator`]: each [`next`](Iterator::next) returns
/// `Some(Ok(unit))`, `Some(Err(io_error))` if the underlying reader fails, or
/// `None` at end of stream. Malformed packets and sections are silently
/// skipped, mirroring how a real receiver tolerates corruption.
///
/// ```no_run
/// use bdtss::{Demuxer, DataKind};
///
/// # fn main() -> std::io::Result<()> {
/// let file = std::fs::File::open("stream.ts")?;
/// for unit in Demuxer::new(file) {
///     match unit?.kind {
///         DataKind::Pmt(pmt) => {
///             for es in &pmt.elementary_streams {
///                 log::info!("stream {:?} on pid {}", es.stream_type, es.pid);
///             }
///         }
///         DataKind::Pes(pes) => {
///             log::info!("stream_id={:#x} pts={:?}", pes.stream_id, pes.pts);
///         }
///         _ => {}
///     }
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Cancellation
///
/// Cancellation follows the reader's model. To interrupt a blocking read,
/// supply a reader that supports timeouts or deadlines, such as a socket with
/// a read timeout.
pub struct Demuxer<R> {
    reader: R,
    packet_size: PacketSize,
    read_buf: Vec<u8>,
    pool: PacketPool,
    program_map: ProgramMap,
    parser: Option<PacketsParser>,
    pending: std::collections::VecDeque<DemuxerData>,
    drained: bool,
}

impl<R: Read> Demuxer<R> {
    /// Creates a demuxer reading raw 188-byte transport packets from `reader`.
    pub fn new(reader: R) -> Self {
        Self::with_packet_size(reader, PacketSize::Ts)
    }

    /// Creates a demuxer for a specific [`PacketSize`] framing.
    pub fn with_packet_size(reader: R, packet_size: PacketSize) -> Self {
        Self {
            reader,
            packet_size,
            read_buf: vec![0u8; packet_size.stride()],
            pool: PacketPool::default(),
            program_map: ProgramMap::default(),
            parser: None,
            pending: std::collections::VecDeque::new(),
            drained: false,
        }
    }

    /// Installs a callback invoked with each completed packet group before the
    /// demuxer's own parsing, letting you intercept PIDs it doesn't handle
    /// (e.g. SCTE-35). Builder-style; returns `self`.
    pub fn with_parser<F>(mut self, parser: F) -> Self
    where
        F: FnMut(&[Packet]) -> ParseOutcome + Send + 'static,
    {
        self.parser = Some(Box::new(parser));
        self
    }

    /// Reads one packet's worth of bytes into `read_buf`.
    fn read_stride(&mut self) -> Result<ReadStep, io::Error> {
        match self.reader.read_exact(&mut self.read_buf) {
            Ok(()) => Ok(ReadStep::Packet),
            // A clean EOF, or a truncated trailing packet, ends the stream.
            Err(e) if e.kind() == ErrorKind::UnexpectedEof => Ok(ReadStep::Eof),
            Err(e) => Err(e),
        }
    }

    /// Runs the parser callback then the standard PSI/PES parsing for one group.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            skip_all,
            fields(packets = packets.len(), pid = ?packets.first().map(|p| p.header.pid))
        )
    )]
    fn process_packets(&mut self, packets: Vec<Packet>) -> Vec<DemuxerData> {
        let Some(first) = packets.first() else {
            return Vec::new();
        };
        let pid = first.header.pid;

        if let Some(parser) = self.parser.as_mut() {
            match parser(&packets) {
                ParseOutcome::Skip(results) => return results,
                ParseOutcome::Continue => {}
            }
        }

        let payload = concat_payloads(&packets);
        if payload.is_empty() {
            return Vec::new();
        }

        if self.program_map.is_psi_pid(pid) {
            return parse_psi_sections(payload, pid);
        }
        if is_pes_payload(&payload)
            && let Ok(pes) = parse_pes(payload)
        {
            return vec![DemuxerData {
                pid,
                kind: DataKind::Pes(pes),
            }];
        }
        Vec::new()
    }

    /// Flushes every buffered PID at end of stream, in ascending PID order so
    /// the PAT registers PMT PIDs before those PMT groups are processed.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all))]
    fn drain(&mut self) {
        for group in self.pool.dump() {
            let results = self.process_packets(group);
            register_pmt_pids(&mut self.program_map, &results);
            self.pending.extend(results);
        }
    }
}

#[non_exhaustive]
enum ReadStep {
    Packet,
    Eof,
}

/// Registers the PMT PIDs announced by any PAT in `results`, so subsequent
/// packets on those PIDs are parsed as PSI.
fn register_pmt_pids(program_map: &mut ProgramMap, results: &[DemuxerData]) {
    for data in results {
        if let DataKind::Pat(pat) = &data.kind {
            for program in &pat.programs {
                program_map.add_pmt_pid(program.pmt_pid);
            }
        }
    }
}

/// Walks the PSI sections in one reassembled payload, emitting a [`DemuxerData`]
/// per PAT/PMT section. A section that fails to parse (bad CRC, too short)
/// discards the whole payload.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(pid, bytes = payload.len()))
)]
fn parse_psi_sections(payload: Bytes, pid: u16) -> Vec<DemuxerData> {
    let mut results = Vec::new();
    if payload.is_empty() {
        return results;
    }
    let pointer_field = payload[0] as usize;
    let mut offset = 1 + pointer_field;
    if offset >= payload.len() {
        return results;
    }

    while offset < payload.len() {
        let table_id = payload[offset];
        if table_id == 0xFF {
            break; // stuffing
        }
        if offset + 3 > payload.len() {
            break;
        }
        // section_syntax_indicator must be set; a clear bit marks padding.
        if payload[offset + 1] & 0x80 == 0 {
            break;
        }
        let section_length = (usize::from(payload[offset + 1] & 0x0F) << 8)
            | usize::from(payload[offset + 2]);
        let section_end = offset + 3 + section_length;
        if section_end > payload.len() {
            break;
        }
        let section = payload.slice(offset..section_end);

        match table_id {
            TABLE_ID_PAT => match parse_pat_section(section) {
                Ok(pat) => {
                    log::debug!("PAT on pid {pid}: {} programs", pat.programs.len());
                    results.push(DemuxerData {
                        pid,
                        kind: DataKind::Pat(pat),
                    });
                }
                Err(e) => {
                    if let crate::ParseError::CrcMismatch { .. } = e {
                        log::warn!("discarding PSI on pid {pid}: {e}");
                    }
                    return Vec::new();
                }
            },
            TABLE_ID_PMT => match parse_pmt_section(section) {
                Ok(pmt) => {
                    log::debug!(
                        "PMT on pid {pid}: program {}, {} streams",
                        pmt.program_number,
                        pmt.elementary_streams.len()
                    );
                    results.push(DemuxerData {
                        pid,
                        kind: DataKind::Pmt(pmt),
                    });
                }
                Err(e) => {
                    if let crate::ParseError::CrcMismatch { .. } = e {
                        log::warn!("discarding PSI on pid {pid}: {e}");
                    }
                    return Vec::new();
                }
            },
            _ => {} // unknown table: skip this section
        }

        offset = section_end;
    }

    results
}

impl<R: Read> Iterator for Demuxer<R> {
    type Item = io::Result<DemuxerData>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "demux_next", level = "trace", skip_all, fields(stride = self.packet_size.stride()))
    )]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(data) = self.pending.pop_front() {
                return Some(Ok(data));
            }
            if self.drained {
                return None;
            }

            match self.read_stride() {
                Err(e) => return Some(Err(e)),
                Ok(ReadStep::Eof) => {
                    self.drained = true;
                    self.drain();
                    continue;
                }
                Ok(ReadStep::Packet) => {
                    let off = self.packet_size.sync_offset();
                    let window = &self.read_buf[off..off + TS_PACKET_SIZE];
                    let Ok(packet) = parse_packet(window) else {
                        continue; // skip corrupt packet
                    };
                    if let Some(group) = self.pool.add(packet, &self.program_map) {
                        let results = self.process_packets(group);
                        register_pmt_pids(&mut self.program_map, &results);
                        self.pending.extend(results);
                    }
                    continue;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lays `stride`-byte packets carrying a repeating sync pattern so that
    /// `detect_packet_size` has a dominant bin at the right modulus.
    fn synthetic_stream(stride: usize, sync_offset: usize, count: usize) -> Vec<u8> {
        let mut buf = vec![0u8; stride * count];
        for i in 0..count {
            buf[i * stride + sync_offset] = SYNC_BYTE;
        }
        buf
    }

    #[test]
    fn detect_188() {
        let buf = synthetic_stream(188, 0, 50);
        assert_eq!(detect_packet_size(&buf), Some(PacketSize::Ts));
    }

    #[test]
    fn detect_192() {
        let buf = synthetic_stream(192, 4, 50);
        assert_eq!(detect_packet_size(&buf), Some(PacketSize::M2ts));
    }

    #[test]
    fn detect_204() {
        let buf = synthetic_stream(204, 0, 50);
        // 204 and 188 both have sync at offset 0; 204 spacing must win its bin.
        assert_eq!(detect_packet_size(&buf), Some(PacketSize::Dvb));
    }

    #[test]
    fn detect_nothing_on_noise() {
        assert_eq!(detect_packet_size(&[0u8; 1000]), None);
    }

    #[test]
    fn packet_size_strides_and_offsets() {
        assert_eq!(PacketSize::Ts.stride(), 188);
        assert_eq!(PacketSize::M2ts.stride(), 192);
        assert_eq!(PacketSize::Dvb.stride(), 204);
        assert_eq!(PacketSize::Ts.sync_offset(), 0);
        assert_eq!(PacketSize::M2ts.sync_offset(), 4);
        assert_eq!(PacketSize::Dvb.sync_offset(), 0);
    }
}
