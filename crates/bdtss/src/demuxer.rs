//! The demuxer's units, and [`Demuxer`]: an [`Iterator`] over the parsed
//! units of a transport stream read from any [`Read`] source.

use std::collections::VecDeque;
use std::io::{self, ErrorKind, Read};

use bytes::{Bytes, BytesMut};

use crate::packet::{Packet, SYNC_BYTE};
use crate::pes::Pes;
use crate::psi::{Pat, Pmt};
use crate::push::PushDemuxer;

/// Packets read per [`Read::read`] call.
const READ_PACKETS: usize = 64;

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
    pub(crate) const fn sync_offset(self) -> usize {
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
    /// A private section, from `table_id` through its last byte, on a PID
    /// whose PMT entry carries sections, such as an SCTE-35 cue. Its CRC is
    /// not checked here.
    Section(Bytes),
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

    /// Borrows the private section, if this unit is one.
    pub fn section(&self) -> Option<&Bytes> {
        match &self.kind {
            DataKind::Section(section) => Some(section),
            _ => None,
        }
    }
}

/// An MPEG-TS demuxer that reads packets from a [`Read`] source and yields
/// parsed [`DemuxerData`] units.
///
/// The demuxer is an [`Iterator`]: each [`next`](Iterator::next) returns
/// `Some(Ok(unit))`, `Some(Err(io_error))` if the underlying reader fails, or
/// `None` at end of stream. It reads into [`Bytes`] chunks and feeds a
/// [`PushDemuxer`], so it parses exactly what that does: malformed packets and
/// sections are skipped, mirroring how a real receiver tolerates corruption.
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
    demuxer: PushDemuxer,
    pending: VecDeque<DemuxerData>,
    done: bool,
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
            demuxer: PushDemuxer::with_packet_size(packet_size),
            pending: VecDeque::new(),
            done: false,
        }
    }

    /// Installs a callback invoked with each completed packet group before the
    /// demuxer's own parsing, letting you intercept PIDs it doesn't handle.
    /// Builder-style; returns `self`.
    pub fn with_parser<F>(mut self, parser: F) -> Self
    where
        F: FnMut(&[Packet]) -> ParseOutcome + Send + 'static,
    {
        self.demuxer = self.demuxer.with_parser(parser);
        self
    }
}

impl<R: Read> Iterator for Demuxer<R> {
    type Item = io::Result<DemuxerData>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "demux_next",
            level = "trace",
            skip_all,
            fields(stride = self.demuxer.packet_size().stride())
        )
    )]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(data) = self.pending.pop_front() {
                return Some(Ok(data));
            }
            if self.done {
                return None;
            }
            let mut buf =
                BytesMut::zeroed(self.demuxer.packet_size().stride() * READ_PACKETS);
            let pending = &mut self.pending;
            match self.reader.read(&mut buf) {
                // A clean end, or a truncated trailing packet, ends the stream.
                Ok(0) => {
                    self.done = true;
                    self.demuxer.flush(|data| pending.push_back(data));
                }
                Ok(read) => {
                    buf.truncate(read);
                    self.demuxer
                        .push(buf.freeze(), |data| pending.push_back(data));
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => {}
                Err(error) => return Some(Err(error)),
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
