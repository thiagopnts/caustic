//! MPEG-TS and lumen track events: the TS demux of a caustic ingest, and
//! the TS mux of its outputs.
//!
//! [`TsMux`] goes the other way, from the track events of one program to
//! transport stream bytes; its documentation covers how each codec is
//! carried.
//!
//! [`TsDemux`] is an `Inline` stage from transport stream bytes to
//! [`TrackEvent`]s for one program. The program's PMT is the authority: each
//! version goes through a [`TrackTable`], so a stream joins as soon as a
//! version declares it, with its configuration pending until its parser
//! finds one, and leaves as soon as a version drops it. Track ids are PIDs.
//!
//! | PMT entry | Track | Frames |
//! |---|---|---|
//! | H.264 (`0x1B`) or H.265 (`0x24`) | `H264` or `H265` | access units, from cleave's parsers |
//! | AV1: private data (`0x06`) registered as `AV01` | `Av1` | one per PES, in the low-overhead format |
//! | AAC in ADTS (`0x0F`) | `Aac` | raw AAC frames |
//! | SCTE-35 (`0x86`) | `Scte35` | one `splice_info_section` each |
//! | anything else | `Opaque`, with its stream type and descriptors | one per PES, verbatim |
//!
//! Timestamps are on the program's 90 kHz clock, unwrapped past the 33-bit
//! wrap. A `discontinuity_indicator` becomes `DISCONTINUITY` on the frame its
//! PES starts, and lost packets `CORRUPT`. A cue, which carries no timestamp,
//! takes the program's latest decode time, so it lands next to the frames
//! that arrived with it; one that comes before any timestamp waits for the
//! first. Opaque frames and cues are sync points.
//!
//! ```
//! use bdtss::Bytes;
//! use bdtss::framing::{Extract, TsDemux};
//! use lumen::stage::Stage;
//! use lumen::track::TrackEvent;
//!
//! let stream = Bytes::from_static(include_bytes!("../testdata/bbb_clip.ts"));
//! let mut demux = TsDemux::new().extract(Extract::CAPTIONS);
//! let mut events = Vec::new();
//! demux.push(stream, &mut events);
//! demux.flush(&mut events);
//!
//! // The PMT declares H.264 video on PID 256, AAC audio on 257, and SCTE-35
//! // cues on 500.
//! let added: Vec<_> = events
//!     .iter()
//!     .filter_map(|event| match event {
//!         TrackEvent::Added(info) => Some((info.id.0, info.params.name())),
//!         _ => None,
//!     })
//!     .collect();
//! assert_eq!(added, [(256, "H264"), (257, "Aac"), (500, "Scte35")]);
//! ```

use bytes::Bytes;
use cleave::framing::{AdtsParser, Av1Parser, Chunk, H264Parser, H265Parser};
use lumen::codec::{
    Aac, AnyFrame, Av1, Codec, CodecParams, H264, H265, Kind, Opaque, OpaqueConfig,
    OpaqueFormat, Scte35,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::{Emit, Inline, Stage};
use lumen::time::{Timescale, Timestamp, Unwrapper};
use lumen::track::{TrackEvent, TrackId, TrackInfo, TrackTable};

pub use cleave::framing::Extract;

mod mux;

pub use mux::TsMux;

use crate::demuxer::{DataKind, DemuxerData, PacketSize};
use crate::psi::{ElementaryStream, Pat, Pmt};
use crate::push::PushDemuxer;
use crate::{Pes, crc};

/// How many timeless frames may wait for the program clock to start.
const MAX_WAITING: usize = 64;

/// Transport stream bytes in, the [`TrackEvent`]s of one program out.
///
/// It follows the first program the PAT lists, or the one
/// [`program`](Self::program) names; a multi-program stream takes one demux
/// per program. When the source reconnects, call
/// [`reconnect`](Self::reconnect) before pushing the new session's bytes.
#[derive(Debug)]
pub struct TsDemux {
    demuxer: PushDemuxer,
    program: Program,
}

impl TsDemux {
    /// A demux of 188-byte packets that follows the first program the PAT
    /// lists.
    pub fn new() -> Self {
        Self {
            demuxer: PushDemuxer::new(),
            program: Program::default(),
        }
    }

    /// Expects `packet_size` framing. Call before the first push.
    pub fn packet_size(mut self, packet_size: PacketSize) -> Self {
        self.demuxer = PushDemuxer::with_packet_size(packet_size);
        self
    }

    /// Follows program `number` instead of the first the PAT lists.
    pub fn program(mut self, number: u16) -> Self {
        self.program.number = Some(number);
        self
    }

    /// Decodes this frame metadata from the video bitstreams.
    pub fn extract(mut self, extract: Extract) -> Self {
        self.program.extract = extract;
        self
    }

    /// Continues a stream that already lists `tracks`, as a new session of a
    /// reconnecting source does: the first PMT is reconciled against them,
    /// so the tracks it no longer declares are removed and the others
    /// continue. A publisher's `tracks()` are such a list.
    pub fn continuing(mut self, tracks: Vec<TrackInfo>) -> Self {
        self.program.table = TrackTable::with_tracks(tracks);
        self
    }

    /// Starts a new input session, as after a reconnect.
    ///
    /// The next push first finishes the frames the parsers hold, forgets the
    /// packet state, and emits [`TrackEvent::Discontinuity`], so a rebaser
    /// splices the timeline; the next frame of every track is also flagged
    /// `DISCONTINUITY`. The tracks stay: the new session's PMT is reconciled
    /// against the last one, so the tracks it still lists continue in place.
    pub fn reconnect(&mut self) {
        self.program.reconnected = true;
    }
}

impl Default for TsDemux {
    fn default() -> Self {
        Self::new()
    }
}

impl Stage for TsDemux {
    type In = Bytes;
    type Out = TrackEvent;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "ts_demux", level = "trace", skip_all, fields(bytes = data.len()))
    )]
    fn push(&mut self, data: Bytes, out: &mut impl Emit<TrackEvent>) {
        let Self { demuxer, program } = self;
        if std::mem::take(&mut program.reconnected) {
            demuxer.reset();
            program.restart(out);
        }
        demuxer.push(data, |unit| program.unit(unit, out));
    }

    fn flush(&mut self, out: &mut impl Emit<TrackEvent>) {
        let Self { demuxer, program } = self;
        demuxer.flush(|unit| program.unit(unit, out));
        program.finish(out);
    }
}

impl Inline for TsDemux {}

/// What the demux knows of the program it follows.
#[derive(Debug, Default)]
struct Program {
    /// The program followed, once known.
    number: Option<u16>,
    pmt_pid: Option<u16>,
    table: TrackTable,
    streams: Vec<Stream>,
    clock: Clock,
    extract: Extract,
    reconnected: bool,
}

impl Program {
    fn unit(&mut self, unit: DemuxerData, out: &mut impl Emit<TrackEvent>) {
        match unit.kind {
            DataKind::Pat(pat) if pat.current_next_indicator => self.pat(&pat, out),
            DataKind::Pmt(pmt)
                if pmt.current_next_indicator
                    && Some(unit.pid) == self.pmt_pid
                    && Some(pmt.program_number) == self.number =>
            {
                self.pmt(&pmt, out);
            }
            DataKind::Pes(pes) => self.pes(unit.pid, pes, out),
            DataKind::Section(section) => self.section(unit.pid, section, out),
            _ => {}
        }
    }

    fn pat(&mut self, pat: &Pat, out: &mut impl Emit<TrackEvent>) {
        let number = match self.number {
            Some(number) => number,
            None => {
                let Some(first) = pat.programs.first() else {
                    return;
                };
                log::info!("following program {}", first.program_number);
                *self.number.insert(first.program_number)
            }
        };
        match pat
            .programs
            .iter()
            .find(|entry| entry.program_number == number)
        {
            Some(entry) => self.pmt_pid = Some(entry.pmt_pid),
            None => {
                if self.pmt_pid.take().is_some() {
                    log::info!("program {number} left the PAT");
                    self.declare(Vec::new(), out);
                }
            }
        }
    }

    fn pmt(&mut self, pmt: &Pmt, out: &mut impl Emit<TrackEvent>) {
        let tracks = pmt.elementary_streams.iter().map(describe).collect();
        self.declare(tracks, out);
    }

    /// Moves the program to a new version of its table.
    fn declare(&mut self, tracks: Vec<TrackInfo>, out: &mut impl Emit<TrackEvent>) {
        // Streams that leave, or change codec, finish first, so their last
        // frames come before the table's events.
        let retired = self.streams.extract_if(.., |stream| {
            !tracks
                .iter()
                .any(|info| info.id == stream.id && Handler::of(info) == stream.handler)
        });
        for mut stream in retired {
            stream.finish(out);
        }
        self.clock
            .waiting
            .retain(|(id, _)| tracks.iter().any(|info| info.id == *id));
        self.table.apply(tracks, out);
        for info in self.table.tracks() {
            if !self.streams.iter().any(|stream| stream.id == info.id) {
                self.streams.push(Stream::new(info, self.extract));
            }
        }
    }

    fn pes(&mut self, pid: u16, pes: Pes, out: &mut impl Emit<TrackEvent>) {
        let Some(stream) = self.streams.iter_mut().find(|stream| stream.pid == pid)
        else {
            return;
        };
        let pts = pes.pts.map(|pts| self.clock.stamp(pts.ticks()));
        let dts = pes.dts.map(|dts| self.clock.stamp(dts.ticks()));
        if let Some(now) = dts.or(pts) {
            self.clock.tick(now, out);
        }
        let mut flags = FrameFlags::NONE;
        if pes.discontinuity || std::mem::take(&mut stream.discontinuity) {
            flags |= FrameFlags::DISCONTINUITY;
        }
        if pes.corrupt {
            flags |= FrameFlags::CORRUPT;
        }
        stream.pes(pes.data, (pts, dts), flags, &mut self.clock, out);
    }

    fn section(&mut self, pid: u16, section: Bytes, out: &mut impl Emit<TrackEvent>) {
        let Some(stream) = self
            .streams
            .iter_mut()
            .find(|stream| stream.pid == pid && stream.handler == Handler::Cues)
        else {
            return;
        };
        if crc::compute(&section) != 0 {
            log::warn!("dropping an SCTE-35 section on pid {pid} that fails its CRC");
            return;
        }
        let mut flags = FrameFlags::KEY;
        if std::mem::take(&mut stream.discontinuity) {
            flags |= FrameFlags::DISCONTINUITY;
        }
        let cue = Frame::<Scte35>::new(Timestamp::new(0, Timescale::MPEG), section);
        self.clock
            .timeless(stream.id, Scte35::into_any(cue.with_flags(flags)), out);
    }

    /// Finishes the old session's frames, marks the break, and flags every
    /// track's next frame.
    fn restart(&mut self, out: &mut impl Emit<TrackEvent>) {
        for stream in &mut self.streams {
            stream.finish(out);
            stream.parser = Parser::new(stream.handler, self.extract);
            stream.discontinuity = true;
        }
        if !self.clock.waiting.is_empty() {
            log::debug!("dropping frames the old session never gave a time");
            self.clock.waiting.clear();
        }
        self.clock.now = None;
        out.emit(TrackEvent::Discontinuity);
    }

    fn finish(&mut self, out: &mut impl Emit<TrackEvent>) {
        for stream in &mut self.streams {
            stream.finish(out);
        }
        if !self.clock.waiting.is_empty() {
            log::warn!(
                "dropping {} frames that never got a program clock",
                self.clock.waiting.len()
            );
            self.clock.waiting.clear();
        }
    }
}

/// How a stream's PES packets become frames.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Handler {
    H264,
    H265,
    Av1,
    Aac,
    Cues,
    Verbatim,
}

impl Handler {
    fn of(info: &TrackInfo) -> Self {
        match info.params {
            CodecParams::H264(_) => Self::H264,
            CodecParams::H265(_) => Self::H265,
            CodecParams::Av1(_) => Self::Av1,
            CodecParams::Aac(_) => Self::Aac,
            CodecParams::Scte35(_) => Self::Cues,
            _ => Self::Verbatim,
        }
    }
}

#[derive(Debug)]
enum Parser {
    H264(H264Parser),
    H265(H265Parser),
    Av1(Av1Parser),
    Aac(AdtsParser),
    None,
}

impl Parser {
    fn new(handler: Handler, extract: Extract) -> Self {
        match handler {
            Handler::H264 => Self::H264(H264Parser::new().extract(extract)),
            Handler::H265 => Self::H265(H265Parser::new().extract(extract)),
            Handler::Av1 => Self::Av1(Av1Parser::new().extract(extract)),
            Handler::Aac => Self::Aac(AdtsParser::new()),
            Handler::Cues | Handler::Verbatim => Self::None,
        }
    }
}

/// One elementary stream of the program.
#[derive(Debug)]
struct Stream {
    pid: u16,
    id: TrackId,
    handler: Handler,
    parser: Parser,
    /// Whether the next frame follows a reconnect.
    discontinuity: bool,
}

impl Stream {
    fn new(info: &TrackInfo, extract: Extract) -> Self {
        let handler = Handler::of(info);
        Self {
            // Track ids are PIDs, so they fit.
            pid: info.id.0 as u16,
            id: info.id,
            handler,
            parser: Parser::new(handler, extract),
            discontinuity: false,
        }
    }

    fn pes(
        &mut self,
        data: Bytes,
        (pts, dts): (Option<Timestamp>, Option<Timestamp>),
        flags: FrameFlags,
        clock: &mut Clock,
        out: &mut impl Emit<TrackEvent>,
    ) {
        let id = self.id;
        let chunk = |data| {
            let mut chunk = Chunk::new(data).with_flags(flags);
            if let Some(pts) = pts {
                chunk = chunk.with_pts(pts);
            }
            if let Some(dts) = dts {
                chunk = chunk.with_dts(dts);
            }
            chunk
        };
        match &mut self.parser {
            Parser::H264(parser) => feed(parser, chunk(data), id, out),
            Parser::H265(parser) => feed(parser, chunk(data), id, out),
            // The carriage puts one access unit in each PES.
            Parser::Av1(parser) => {
                let unit = Bytes::from(cleave::av1::from_start_codes(&data));
                feed(parser, chunk(unit).complete(), id, out);
            }
            Parser::Aac(parser) => feed(parser, chunk(data), id, out),
            Parser::None if self.handler == Handler::Verbatim => {
                let frame =
                    Frame::<Opaque>::new(Timestamp::new(0, Timescale::MPEG), data)
                        .with_flags(flags)
                        .key();
                let frame = Opaque::into_any(frame);
                match pts {
                    Some(pts) => emit_at(id, frame, pts, dts, out),
                    None => clock.timeless(id, frame, out),
                }
            }
            Parser::None => log::debug!("ignoring a PES on SCTE-35 pid {}", self.pid),
        }
    }

    /// Emits the frames the parser holds.
    fn finish(&mut self, out: &mut impl Emit<TrackEvent>) {
        let id = self.id;
        match &mut self.parser {
            Parser::H264(parser) => drain(parser, id, out),
            Parser::H265(parser) => drain(parser, id, out),
            Parser::Av1(parser) => drain(parser, id, out),
            Parser::Aac(parser) => drain(parser, id, out),
            Parser::None => {}
        }
    }
}

fn feed<C: Codec>(
    parser: &mut impl Stage<In = Chunk, Out = Frame<C>>,
    chunk: Chunk,
    id: TrackId,
    out: &mut impl Emit<TrackEvent>,
) {
    parser.push(chunk, &mut |frame| out.emit(TrackEvent::frame(id, frame)));
}

fn drain<C: Codec>(
    parser: &mut impl Stage<In = Chunk, Out = Frame<C>>,
    id: TrackId,
    out: &mut impl Emit<TrackEvent>,
) {
    parser.flush(&mut |frame| out.emit(TrackEvent::frame(id, frame)));
}

fn emit_at(
    id: TrackId,
    mut frame: AnyFrame,
    pts: Timestamp,
    dts: Option<Timestamp>,
    out: &mut impl Emit<TrackEvent>,
) {
    let (frame_pts, frame_dts) = frame.times_mut();
    *frame_pts = pts;
    *frame_dts = dts.filter(|&dts| dts != pts);
    out.emit(TrackEvent::Frame(id, frame));
}

/// The program's clock: its timestamps, unwrapped, and the latest decode
/// time, for frames without a timestamp of their own.
#[derive(Debug)]
struct Clock {
    unwrapper: Unwrapper,
    now: Option<Timestamp>,
    /// Timeless frames that came before the first timestamp.
    waiting: Vec<(TrackId, AnyFrame)>,
}

impl Default for Clock {
    fn default() -> Self {
        Self {
            unwrapper: Unwrapper::pes(),
            now: None,
            waiting: Vec::new(),
        }
    }
}

impl Clock {
    /// A 33-bit PES timestamp on the continuous program clock.
    fn stamp(&mut self, ticks: i64) -> Timestamp {
        Timestamp::new(self.unwrapper.extend(ticks as u64), Timescale::MPEG)
    }

    /// Advances the clock, releasing the frames waiting for it.
    fn tick(&mut self, now: Timestamp, out: &mut impl Emit<TrackEvent>) {
        self.now = Some(now);
        for (id, frame) in self.waiting.drain(..) {
            emit_at(id, frame, now, None, out);
        }
    }

    /// Stamps a frame without a timestamp of its own with the clock, or
    /// holds it until the clock starts.
    fn timeless(
        &mut self,
        id: TrackId,
        frame: AnyFrame,
        out: &mut impl Emit<TrackEvent>,
    ) {
        if let Some(now) = self.now {
            emit_at(id, frame, now, None, out);
            return;
        }
        if self.waiting.len() == MAX_WAITING {
            log::warn!("dropping a frame that waited too long for the program clock");
            self.waiting.remove(0);
        }
        self.waiting.push((id, frame));
    }
}

/// The track a PMT entry declares.
fn describe(es: &ElementaryStream) -> TrackInfo {
    let id = TrackId(u32::from(es.pid));
    let scale = Timescale::MPEG;
    let info = match es.stream_type.raw() {
        0x1B => TrackInfo::declared::<H264>(id, scale),
        0x24 => TrackInfo::declared::<H265>(id, scale),
        0x0F => TrackInfo::declared::<Aac>(id, scale),
        0x86 => TrackInfo::new::<Scte35>(id, (), scale),
        0x06 if registration(&es.descriptors) == Some(*b"AV01") => {
            TrackInfo::declared::<Av1>(id, scale)
        }
        stream_type => {
            let config = OpaqueConfig {
                kind: stream_kind(stream_type, &es.descriptors),
                format: OpaqueFormat::Ts {
                    stream_type,
                    // A copy, so the config does not keep the input alive.
                    descriptors: Bytes::copy_from_slice(&es.descriptors),
                },
            };
            TrackInfo::new::<Opaque>(id, config, scale)
        }
    };
    match language(&es.descriptors) {
        Some(language) => info.with_language(language),
        None => info,
    }
}

/// The kind of a TS stream carried verbatim, from its stream type and its
/// descriptors: AC-3 is audio and teletext is text, for example.
pub fn stream_kind(stream_type: u8, descriptors: &[u8]) -> Kind {
    match stream_type {
        // MPEG-1, MPEG-2, and MPEG-4 Visual; MVC, JPEG 2000, AVS, Dirac,
        // and VC-1.
        0x01 | 0x02 | 0x10 | 0x20 | 0x21 | 0x42 | 0xD1 | 0xEA => Kind::Video,
        // MPEG-1 and MPEG-2 audio, AAC in LATM, MPEG-4 audio, and ATSC's
        // AC-3 and E-AC-3.
        0x03 | 0x04 | 0x11 | 0x1C | 0x81 | 0x87 => Kind::Audio,
        0x06 => private_kind(descriptors),
        _ => Kind::Data,
    }
}

/// The kind of PES private data, from DVB descriptors or a registration.
fn private_kind(descriptors: &[u8]) -> Kind {
    for (tag, body) in descriptor_loop(descriptors) {
        match tag {
            // AC-3, E-AC-3, DTS, and AAC.
            0x6A | 0x7A | 0x7B | 0x7C => return Kind::Audio,
            // VBI teletext, teletext, and subtitles.
            0x46 | 0x56 | 0x59 => return Kind::Text,
            0x05 => {
                if let Some(
                    b"AC-3" | b"EAC3" | b"Opus" | b"BSSD" | b"DTS1" | b"DTS2" | b"DTS3",
                ) = body.first_chunk::<4>()
                {
                    return Kind::Audio;
                }
            }
            _ => {}
        }
    }
    Kind::Data
}

/// The `format_identifier` of the first registration descriptor.
fn registration(descriptors: &[u8]) -> Option<[u8; 4]> {
    descriptor_loop(descriptors)
        .find(|&(tag, _)| tag == 0x05)
        .and_then(|(_, body)| body.first_chunk::<4>().copied())
}

/// The ISO 639-2 code of the first `ISO_639_language_descriptor`, lowercase.
fn language(descriptors: &[u8]) -> Option<String> {
    let (_, body) = descriptor_loop(descriptors).find(|&(tag, _)| tag == 0x0A)?;
    let code = body.first_chunk::<3>()?;
    code.iter().all(u8::is_ascii_alphabetic).then(|| {
        code.iter()
            .map(|byte| char::from(byte.to_ascii_lowercase()))
            .collect()
    })
}

/// The `(tag, body)` pairs of a descriptor loop, until one runs past its end.
fn descriptor_loop(mut data: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        let [tag, length, rest @ ..] = data else {
            return None;
        };
        let (body, next) = rest.split_at_checked(usize::from(*length))?;
        data = next;
        Some((*tag, body))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptors_give_kinds_registrations_and_languages() {
        let ac3 = [0x6A, 0x01, 0x00];
        assert_eq!(stream_kind(0x06, &ac3), Kind::Audio);
        let teletext = [0x0A, 0x04, b'P', b'O', b'R', 0x00, 0x56, 0x00];
        assert_eq!(stream_kind(0x06, &teletext), Kind::Text);
        assert_eq!(language(&teletext).as_deref(), Some("por"));
        let opus = [0x05, 0x04, b'O', b'p', b'u', b's'];
        assert_eq!(stream_kind(0x06, &opus), Kind::Audio);
        assert_eq!(registration(&opus), Some(*b"Opus"));
        assert_eq!(stream_kind(0x06, &[]), Kind::Data);
        assert_eq!(stream_kind(0x15, &[]), Kind::Data, "KLV metadata");
        assert_eq!(stream_kind(0x02, &[]), Kind::Video);
        assert_eq!(stream_kind(0x81, &[]), Kind::Audio);
        // A descriptor that runs past the loop ends it.
        assert_eq!(language(&[0x0A, 0x09, b'e', b'n', b'g']), None);
        assert_eq!(language(&[0x0A, 0x04, b'e', b'1', b'g', 0x00]), None);
    }
}
