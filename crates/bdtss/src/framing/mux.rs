//! Lumen track events into MPEG-TS: the TS mux of a caustic output.

use std::time::Duration;

use bytes::{Bytes, BytesMut};
use cleave::aac::AdtsHeader;
use cleave::{av1, config, h264, h265};
use lumen::codec::{
    AacConfig, AnyFrame, CodecParams, Kind, NalUnits, OpaqueConfig, OpaqueFormat,
};
use lumen::stage::{Emit, Inline, Stage};
use lumen::time::Timescale;
use lumen::track::{TrackEvent, TrackId, TrackInfo};

use crate::mux::{AdaptationField, Packetizer, Pcr, PesHeader};
use crate::packet::NULL_PID;
use crate::pes::Timestamp;
use crate::psi::{ElementaryStream, PID_PAT, Pat, PatProgram, Pmt, StreamType};

/// The program the mux writes, and the PID of its PMT.
const PROGRAM: u16 = 1;
const PMT_PID: u16 = 0x1000;
/// The PIDs a stream may take: past the reserved ones, short of the null
/// PID.
const PIDS: std::ops::RangeInclusive<u16> = 0x0010..=0x1FFE;
/// Where PIDs for tracks whose ids are not PIDs start.
const FIRST_FREE_PID: u16 = 0x0100;
/// How often the PAT and PMT repeat: every 100 ms of media time.
const TABLE_INTERVAL: i64 = 9_000;
/// How often the PCR repeats: every 40 ms of media time.
const PCR_INTERVAL: i64 = 3_600;
/// A track that steps this far back, or a frame this far ahead of every
/// other, starts a new time base.
const STEP_BACK: i64 = 90_000;
const LEAP_AHEAD: i64 = 10 * 90_000;
/// Start codes: four bytes before an access unit's first NAL unit and its
/// parameter sets, three before the others.
const START_CODE: &[u8] = &[0, 0, 0, 1];
const SHORT_START_CODE: &[u8] = &[0, 0, 1];
/// Access unit delimiters, for access units without one: any slice types.
const H264_AUD: &[u8] = &[0x09, 0xF0];
/// AV1's carriage starts each temporal unit with a temporal delimiter, in
/// the start code format.
const AV1_TEMPORAL_DELIMITER: &[u8] = &[0, 0, 1, 0x12, 0x00, 0x03];

/// The [`TrackEvent`]s of one program in, MPEG-TS bytes out.
///
/// The tracks become the elementary streams of program 1, whose PMT is on
/// PID `0x1000`. Track changes produce a new PMT version, written before
/// the next frame, and the PAT and PMT repeat every 100 ms of media time. A
/// track keeps its PID while it lasts: its id, when the id is a PID, as it
/// is for tracks from a TS source, or else the first free PID from `0x100`.
/// A declared track is listed from its codec before its configuration is
/// known, so a TS-to-TS remux lists what the source PMT did, silent PIDs
/// included.
///
/// | Track | Stream type | Payload |
/// |---|---|---|
/// | `H264`, `H265` | `0x1B`, `0x24` | the NAL units, with start codes, an access unit delimiter, and the configuration's parameter sets before keyframes that lack them |
/// | `Av1` | private data (`0x06`) registered as `AV01` | the temporal unit in the start code format of AOM's carriage |
/// | `Aac` | ADTS (`0x0F`) | each frame behind an ADTS header built from its configuration |
/// | `Scte35` | `0x86` | each `splice_info_section` as it is, with `CUEI` registered for the program |
/// | `Opaque` from a TS source | its own, with its descriptors | each frame in a PES of its own |
///
/// The PCR rides on the first video track, or the first audio track when
/// there is no video, and moves in a new PMT version when that track
/// leaves. It runs [`pcr_delay`](Self::pcr_delay) behind the latest decode
/// time, or less for a stream that starts earlier than that, repeats every
/// 40 ms of media time, in packets of its own when its track has nothing to
/// send, and never goes back, late frames included. Only a new time base
/// moves it back: after a [`TrackEvent::Discontinuity`], or when a track
/// steps back by a second or a frame leaps ten seconds ahead of the rest.
/// It marks one with a `discontinuity_indicator`, and the tables repeat
/// there.
///
/// Each event's packets come out as one chunk of whole packets. Feed the
/// mux frames in decode order across tracks, as an interleave delivers
/// them.
///
/// ```
/// use bdtss::Bytes;
/// use bdtss::framing::{TsDemux, TsMux};
/// use lumen::stage::Stage;
/// use lumen::track::TrackEvent;
///
/// // A remux: the clip through the demux and back into TS, and out again.
/// let clip = Bytes::from_static(include_bytes!("../../testdata/bbb_clip.ts"));
/// let mut remux = TsDemux::new().then(TsMux::new());
/// let mut chunks = Vec::new();
/// remux.push(clip, &mut chunks);
/// remux.flush(&mut chunks);
///
/// let mut demux = TsDemux::new();
/// let mut events = Vec::new();
/// for chunk in chunks {
///     demux.push(chunk, &mut events);
/// }
/// demux.flush(&mut events);
/// let frames = events
///     .iter()
///     .filter(|event| matches!(event, TrackEvent::Frame(..)))
///     .count();
/// assert_eq!(frames, 16 + 25 + 1);
/// ```
#[derive(Debug)]
pub struct TsMux {
    packets: Packetizer,
    out: BytesMut,
    streams: Vec<Stream>,
    /// The PIDs tracks have taken, so a returning track takes its own back.
    assigned: Vec<(TrackId, u16)>,
    pcr_pid: u16,
    tables: Tables,
    clock: Clock,
}

impl TsMux {
    /// A mux whose PCR runs 700 ms behind the frames.
    pub fn new() -> Self {
        Self {
            packets: Packetizer::new(),
            out: BytesMut::new(),
            streams: Vec::new(),
            assigned: Vec::new(),
            pcr_pid: NULL_PID,
            tables: Tables::default(),
            clock: Clock::new(63_000),
        }
    }

    /// How far the PCR runs behind the decode time of the frames it
    /// precedes: how long receivers buffer a frame before decoding it. A
    /// shorter delay saves latency, a longer one absorbs bursts.
    pub fn pcr_delay(mut self, delay: Duration) -> Self {
        let ticks = lumen::time::Timestamp::from_duration(delay, Timescale::MPEG);
        self.clock = Clock::new(ticks.ticks());
        self
    }

    fn add(&mut self, info: TrackInfo) {
        let Some(format) = Format::of(&info.params) else {
            log::warn!(
                "TS cannot carry track {} ({}); leaving it out",
                info.id,
                info.params.name()
            );
            self.remove(info.id);
            return;
        };
        match self.streams.iter_mut().find(|stream| stream.id == info.id) {
            Some(stream) => {
                let entry = stream.entry();
                if stream.format.same_codec(&format) {
                    stream.format.update(format);
                } else {
                    log::debug!("track {} replaced by {}", info.id, info.params.name());
                    stream.format = format;
                }
                stream.language = info.language;
                if stream.entry() != entry {
                    self.tables.changed = true;
                }
            }
            None => {
                let pid = self.pid_for(info.id);
                log::debug!(
                    "track {} muxed as {} on pid {pid}",
                    info.id,
                    info.params.name()
                );
                self.streams.push(Stream {
                    id: info.id,
                    pid,
                    format,
                    language: info.language,
                    last_dts: None,
                });
                self.tables.changed = true;
            }
        }
        self.choose_pcr_pid();
    }

    fn remove(&mut self, id: TrackId) {
        let before = self.streams.len();
        self.streams.retain(|stream| stream.id != id);
        if self.streams.len() != before {
            self.tables.changed = true;
            self.choose_pcr_pid();
        }
    }

    /// The track's own PID, if it is one, or the one it had; else the first
    /// free PID.
    fn pid_for(&mut self, id: TrackId) -> u16 {
        let taken = |pid: u16| {
            pid == PMT_PID || self.streams.iter().any(|stream| stream.pid == pid)
        };
        let own = self
            .assigned
            .iter()
            .find(|(track, _)| *track == id)
            .map(|&(_, pid)| pid)
            .or_else(|| u16::try_from(id.0).ok().filter(|pid| PIDS.contains(pid)));
        let pid = own
            .filter(|&pid| !taken(pid))
            .or_else(|| {
                (FIRST_FREE_PID..=*PIDS.end())
                    .chain(*PIDS.start()..FIRST_FREE_PID)
                    .find(|&pid| !taken(pid))
            })
            .unwrap_or(NULL_PID);
        self.assigned.retain(|(track, _)| *track != id);
        self.assigned.push((id, pid));
        pid
    }

    /// The PCR goes with the first video stream, or else the first audio
    /// stream, or else the first stream.
    fn choose_pcr_pid(&mut self) {
        let first = |kind: Kind| self.streams.iter().find(|s| s.format.kind == kind);
        let pid = first(Kind::Video)
            .or_else(|| first(Kind::Audio))
            .or(self.streams.first())
            .map_or(NULL_PID, |stream| stream.pid);
        if pid != self.pcr_pid {
            self.pcr_pid = pid;
            self.tables.changed = true;
        }
    }

    fn frame(&mut self, id: TrackId, frame: AnyFrame) {
        let Some(index) = self.streams.iter().position(|stream| stream.id == id) else {
            log::trace!("dropping a frame of track {id}, which the mux does not list");
            return;
        };
        // A configuration the frame carries takes effect at it, and in the
        // tables written before it.
        if let Some(params) = frame.config_params() {
            self.reconfigure(index, &params);
        }
        let dts = frame.dts().rescale(Timescale::MPEG).ticks();
        let pts = frame.pts().rescale(Timescale::MPEG).ticks();
        let last = self.streams[index].last_dts.replace(dts);
        let jump = self.clock.tick(dts, last);
        if jump {
            log::debug!("the input's time base jumps at {dts}");
            for (n, stream) in self.streams.iter_mut().enumerate() {
                if n != index {
                    stream.last_dts = None;
                }
            }
            self.tables.at = None;
        }
        if self.tables.due(self.clock.now) {
            self.write_tables();
        }
        let pcr = self.clock.pcr(jump);
        let Self {
            packets,
            out,
            streams,
            pcr_pid,
            ..
        } = self;
        let stream = &mut streams[index];
        let mut field = AdaptationField::default();
        if let Some(pcr) = pcr {
            // A PES's first packet can carry the PCR; a section's cannot.
            if stream.pid == *pcr_pid && stream.format.payload != Payload::Cues {
                field.pcr = Some(pcr);
                field.discontinuity = jump;
            } else {
                packets.pcr(*pcr_pid, pcr, jump, out);
            }
        }
        let header = PesHeader {
            stream_id: stream.format.stream_id,
            pts: Some(Timestamp(pts)),
            dts: Some(Timestamp(dts)),
            data_alignment: true,
        };
        match (&mut stream.format.payload, frame) {
            (Payload::H264 { sets }, AnyFrame::H264(frame)) => {
                field.random_access = frame.is_key();
                let sets = keyframe_sets(frame.is_key(), sets);
                let parts = nal_parts(&frame.payload, Nal::H264, sets);
                packets.pes(stream.pid, &header, &parts, field, out);
            }
            (Payload::H265 { sets }, AnyFrame::H265(frame)) => {
                field.random_access = frame.is_key();
                let sets = keyframe_sets(frame.is_key(), sets);
                let parts = nal_parts(&frame.payload, Nal::H265, sets);
                packets.pes(stream.pid, &header, &parts, field, out);
            }
            (Payload::Av1 { .. }, AnyFrame::Av1(frame)) => {
                field.random_access = frame.is_key();
                let unit = av1::to_start_codes(&frame.payload);
                let parts = [AV1_TEMPORAL_DELIMITER, &unit[..]];
                packets.pes(stream.pid, &header, &parts, field, out);
            }
            (Payload::Aac { adts }, AnyFrame::Aac(frame)) => {
                let written = match *adts {
                    Adts::Header(template) => AdtsHeader {
                        frame_len: AdtsHeader::MIN_LEN + frame.payload.len(),
                        ..template
                    }
                    .encode(),
                    Adts::Unknown | Adts::Unsupported => None,
                };
                let Some(written) = written else {
                    log::warn!(
                        "dropping an AAC frame of track {id}: ADTS cannot carry it or its configuration"
                    );
                    pcr_only(packets, stream.pid, field, out);
                    return;
                };
                let header = PesHeader {
                    dts: None,
                    ..header
                };
                packets.pes(
                    stream.pid,
                    &header,
                    &[&written[..], &frame.payload[..]],
                    field,
                    out,
                );
            }
            (Payload::Cues, AnyFrame::Scte35(frame)) => {
                packets.section(stream.pid, &frame.payload, out);
            }
            (Payload::Verbatim, AnyFrame::Opaque(frame)) => {
                packets.pes(stream.pid, &header, &[&frame.payload[..]], field, out);
            }
            (_, frame) => {
                log::debug!(
                    "dropping a {} frame on track {id}, which the mux lists as another codec",
                    frame.codec()
                );
                pcr_only(packets, stream.pid, field, out);
            }
        }
    }

    /// Takes a configuration a frame of stream `index` carries.
    fn reconfigure(&mut self, index: usize, params: &CodecParams) {
        let stream = &mut self.streams[index];
        let Some(format) = Format::of(params) else {
            return;
        };
        if stream.format.same_codec(&format) {
            let entry = stream.entry();
            stream.format.update(format);
            if stream.entry() != entry {
                self.tables.changed = true;
            }
        }
    }

    /// The PAT and the PMT, a new version of it when the streams changed.
    fn write_tables(&mut self) {
        if std::mem::take(&mut self.tables.changed) || self.tables.pmt.is_empty() {
            let version = self
                .tables
                .version
                .map_or(0, |version| (version + 1) & 0x1F);
            let pmt = Pmt {
                program_number: PROGRAM,
                pcr_pid: self.pcr_pid,
                version,
                current_next_indicator: true,
                program_info: if self
                    .streams
                    .iter()
                    .any(|s| s.format.payload == Payload::Cues)
                {
                    Bytes::from_static(CUEI)
                } else {
                    Bytes::new()
                },
                elementary_streams: self.streams.iter().map(Stream::entry).collect(),
            };
            match pmt.to_section() {
                Some(section) => {
                    self.tables.pmt = section;
                    self.tables.version = Some(version);
                }
                None => log::error!(
                    "the PMT for {} streams does not fit in a section; keeping the last",
                    self.streams.len()
                ),
            }
        }
        if self.tables.pat.is_empty() {
            let pat = Pat {
                transport_stream_id: 1,
                version: 0,
                current_next_indicator: true,
                programs: vec![PatProgram {
                    program_number: PROGRAM,
                    pmt_pid: PMT_PID,
                }],
            };
            self.tables.pat = pat.to_section().unwrap_or_default();
        }
        self.packets
            .section(PID_PAT, &self.tables.pat, &mut self.out);
        if !self.tables.pmt.is_empty() {
            self.packets
                .section(PMT_PID, &self.tables.pmt, &mut self.out);
        }
    }
}

impl Default for TsMux {
    fn default() -> Self {
        Self::new()
    }
}

impl Stage for TsMux {
    type In = TrackEvent;
    type Out = Bytes;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "ts_mux", level = "trace", skip_all)
    )]
    fn push(&mut self, event: TrackEvent, out: &mut impl Emit<Bytes>) {
        match event {
            TrackEvent::Added(info) => self.add(info),
            TrackEvent::Removed(id) => self.remove(id),
            TrackEvent::Frame(id, frame) => self.frame(id, frame),
            // The source broke off: its clock may restart anywhere.
            TrackEvent::Discontinuity => self.clock.restart = true,
            other => log::debug!("ignoring an unknown track event: {other:?}"),
        }
        if !self.out.is_empty() {
            out.emit(self.out.split().freeze());
        }
    }
}

impl Inline for TsMux {}

/// Writes the PCR `field` holds for a frame that was dropped.
fn pcr_only(
    packets: &mut Packetizer,
    pid: u16,
    field: AdaptationField,
    out: &mut BytesMut,
) {
    if let Some(pcr) = field.pcr {
        packets.pcr(pid, pcr, field.discontinuity, out);
    }
}

/// `registration_descriptor` with SCTE 35's format identifier.
const CUEI: &[u8] = &[0x05, 0x04, b'C', b'U', b'E', b'I'];

/// The tables, as last written.
#[derive(Debug, Default)]
struct Tables {
    pat: Vec<u8>,
    pmt: Vec<u8>,
    /// The PMT's version, once one is written.
    version: Option<u8>,
    /// The streams changed since the PMT was written.
    changed: bool,
    /// When the tables were last written, in media time.
    at: Option<i64>,
}

impl Tables {
    /// Whether the tables go out at `now`, in media time, and if so, marks
    /// them written then.
    fn due(&mut self, now: i64) -> bool {
        let due = self.changed || self.at.is_none_or(|at| now - at >= TABLE_INTERVAL);
        if due {
            self.at = Some(now);
        }
        due
    }
}

/// The program clock, in ticks of 90 kHz.
#[derive(Debug)]
struct Clock {
    /// How far the PCR runs behind the decode times.
    delay: i64,
    /// The latest decode time in this time base: late frames never take it
    /// back.
    now: i64,
    /// How far the PCR runs behind `now` in this time base: the delay, or
    /// less for one that starts below it, so the PCR stays positive.
    lead: i64,
    /// The last PCR written.
    pcr: Option<i64>,
    /// Whether a frame started the time base yet.
    started: bool,
    /// The input broke off, as at a reconnect: the next frame starts a new
    /// time base.
    restart: bool,
}

impl Clock {
    fn new(delay: i64) -> Self {
        Self {
            delay,
            now: 0,
            lead: 0,
            pcr: None,
            started: false,
            restart: false,
        }
    }

    /// Takes in a frame decoded at `dts` on a track whose previous frame,
    /// in this time base, was decoded at `last`; whether it starts a new
    /// time base. Each track's decode times only go on, while a late one's
    /// lag behind the rest, so a track that steps back, or a frame that
    /// leaps ahead of every other, marks a new one.
    fn tick(&mut self, dts: i64, last: Option<i64>) -> bool {
        let restart = std::mem::take(&mut self.restart);
        let jump = self.started
            && (restart
                || last.is_some_and(|last| dts < last - STEP_BACK)
                || dts > self.now + LEAP_AHEAD);
        if jump || !self.started {
            self.started = true;
            self.now = dts;
            self.lead = self.delay.min(dts.max(0));
        } else {
            self.now = self.now.max(dts);
        }
        jump
    }

    /// The PCR due now, if one is: every 40 ms of media time, and at once
    /// in a new time base.
    fn pcr(&mut self, jump: bool) -> Option<Pcr> {
        let at = (self.now - self.lead).max(0);
        if !jump && self.pcr.is_some_and(|last| at - last < PCR_INTERVAL) {
            return None;
        }
        self.pcr = Some(at);
        Some(Pcr::from_90khz(at as u64))
    }
}

/// One elementary stream of the program.
#[derive(Debug)]
struct Stream {
    id: TrackId,
    pid: u16,
    format: Format,
    language: Option<String>,
    /// The previous frame's decode time, in this time base.
    last_dts: Option<i64>,
}

impl Stream {
    /// The stream's PMT entry.
    fn entry(&self) -> ElementaryStream {
        let mut descriptors = self.format.descriptors.to_vec();
        if let Payload::Av1 {
            config: Some(record),
        } = &self.format.payload
            && let Some(descriptor) = av1_descriptor(record)
        {
            descriptors.extend_from_slice(&descriptor);
        }
        if self.format.payload != Payload::Verbatim
            && let Some(code) = self.language.as_deref().and_then(iso_639)
        {
            descriptors.extend_from_slice(&[0x0A, 0x04, code[0], code[1], code[2], 0x00]);
        }
        ElementaryStream {
            stream_type: StreamType::from(self.format.stream_type),
            pid: self.pid,
            descriptors: Bytes::from(descriptors),
        }
    }
}

/// How a track is carried.
#[derive(Debug)]
struct Format {
    kind: Kind,
    stream_type: u8,
    stream_id: u8,
    /// The descriptors the codec needs, before the language.
    descriptors: Bytes,
    payload: Payload,
}

/// How a track's frames become payloads.
#[derive(Debug, PartialEq)]
enum Payload {
    /// The parameter sets of the track's configuration record, once known,
    /// for keyframes that lack them, as frames from sources that carry them
    /// out of band do.
    H264 {
        sets: Option<Vec<Bytes>>,
    },
    H265 {
        sets: Option<Vec<Bytes>>,
    },
    /// The `av1C` record, for the AV1 video descriptor.
    Av1 {
        config: Option<Bytes>,
    },
    Aac {
        adts: Adts,
    },
    Cues,
    Verbatim,
}

/// How AAC frames get their ADTS headers.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Adts {
    /// No configuration says yet.
    Unknown,
    /// Built from this header, with each frame's length.
    Header(AdtsHeader),
    /// ADTS cannot carry the configuration, so the frames are dropped.
    Unsupported,
}

impl Format {
    /// How a track of `params` is carried; `None` when TS cannot carry it.
    fn of(params: &CodecParams) -> Option<Self> {
        let format = |stream_type, stream_id, descriptors, payload| {
            Some(Self {
                kind: params.kind(),
                stream_type,
                stream_id,
                descriptors,
                payload,
            })
        };
        match params {
            CodecParams::H264(config) => format(
                0x1B,
                0xE0,
                Bytes::new(),
                Payload::H264 {
                    sets: config.as_ref().map(|config| {
                        parameter_sets(&config.record, config::avc_parameter_sets)
                    }),
                },
            ),
            CodecParams::H265(config) => format(
                0x24,
                0xE0,
                Bytes::new(),
                Payload::H265 {
                    sets: config.as_ref().map(|config| {
                        parameter_sets(&config.record, config::hevc_parameter_sets)
                    }),
                },
            ),
            CodecParams::Av1(config) => format(
                0x06,
                0xBD,
                Bytes::from_static(&[0x05, 0x04, b'A', b'V', b'0', b'1']),
                Payload::Av1 {
                    config: config.as_ref().map(|config| config.record.clone()),
                },
            ),
            CodecParams::Aac(config) => format(
                0x0F,
                0xC0,
                Bytes::new(),
                Payload::Aac {
                    adts: match config {
                        Some(config) => {
                            adts_template(config).map_or(Adts::Unsupported, Adts::Header)
                        }
                        None => Adts::Unknown,
                    },
                },
            ),
            CodecParams::Scte35(_) => format(0x86, 0xBD, Bytes::new(), Payload::Cues),
            CodecParams::Opaque(Some(OpaqueConfig {
                format:
                    OpaqueFormat::Ts {
                        stream_type,
                        descriptors,
                    },
                ..
            })) => format(
                *stream_type,
                opaque_stream_id(*stream_type),
                descriptors.clone(),
                Payload::Verbatim,
            ),
            _ => None,
        }
    }

    fn same_codec(&self, other: &Self) -> bool {
        std::mem::discriminant(&self.payload) == std::mem::discriminant(&other.payload)
            && self.stream_type == other.stream_type
    }

    /// Takes `newer`'s description of the same codec, keeping the
    /// configuration frames revealed when `newer` declares none.
    fn update(&mut self, newer: Self) {
        let payload = match (&self.payload, newer.payload) {
            (Payload::H264 { sets }, Payload::H264 { sets: None }) => {
                Payload::H264 { sets: sets.clone() }
            }
            (Payload::H265 { sets }, Payload::H265 { sets: None }) => {
                Payload::H265 { sets: sets.clone() }
            }
            (Payload::Av1 { config }, Payload::Av1 { config: None }) => Payload::Av1 {
                config: config.clone(),
            },
            (
                Payload::Aac { adts },
                Payload::Aac {
                    adts: Adts::Unknown,
                },
            ) => Payload::Aac { adts: *adts },
            (_, payload) => payload,
        };
        *self = Self { payload, ..newer };
    }
}

/// The parameter sets a configuration record lists, as slices of it.
fn parameter_sets(record: &Bytes, list: fn(&[u8]) -> Option<Vec<&[u8]>>) -> Vec<Bytes> {
    list(record).map_or_else(Vec::new, |sets| {
        sets.into_iter().map(|set| record.slice_ref(set)).collect()
    })
}

/// The parameter sets a keyframe may need.
fn keyframe_sets(key: bool, sets: &Option<Vec<Bytes>>) -> &[Bytes] {
    match sets {
        Some(sets) if key => sets,
        _ => &[],
    }
}

/// The ADTS header `config` describes, with its frames' sample count.
fn adts_template(config: &AacConfig) -> Option<AdtsHeader> {
    let mut header =
        AdtsHeader::from_audio_specific_config(&config.audio_specific_config)?;
    if let Some(samples) = config
        .audio
        .frame_samples
        .filter(|&n| n.is_multiple_of(1024) && (1024..=4096).contains(&n))
    {
        header.samples = samples;
    }
    Some(header)
}

/// The PES `stream_id` for a stream carried verbatim, from its stream type.
fn opaque_stream_id(stream_type: u8) -> u8 {
    match stream_type {
        // Video: MPEG-1, MPEG-2, MPEG-4 Visual, H.264, MVC, H.265, and
        // others.
        0x01 | 0x02 | 0x10 | 0x1B | 0x20 | 0x24 | 0x42 | 0xD1 | 0xEA => 0xE0,
        // MPEG-1 and MPEG-2 audio, and AAC.
        0x03 | 0x04 | 0x0F | 0x11 | 0x1C => 0xC0,
        // Metadata in PES, such as KLV.
        0x15 => 0xFC,
        // Private data: AC-3, E-AC-3, teletext, subtitles.
        _ => 0xBD,
    }
}

/// AOM's AV1 video descriptor, from an `av1C` record: its first three
/// fields, then no HDR or WCG indication and the initial presentation
/// delay.
fn av1_descriptor(record: &[u8]) -> Option<[u8; 6]> {
    let &[marker, profile_level, flags, delay, ..] = record else {
        return None;
    };
    Some([
        0x80,
        0x04,
        marker,
        profile_level,
        flags,
        (0b11 << 6) | (delay & 0x1F),
    ])
}

/// An ISO 639-2 code for the language descriptor: three ASCII letters.
fn iso_639(language: &str) -> Option<[u8; 3]> {
    let code: [u8; 3] = language.as_bytes().try_into().ok()?;
    code.iter()
        .all(u8::is_ascii_alphabetic)
        .then(|| code.map(|byte| byte.to_ascii_lowercase()))
}

/// The NAL-based codecs.
#[derive(Clone, Copy)]
enum Nal {
    H264,
    H265,
}

impl Nal {
    fn is_aud(self, unit: &[u8]) -> bool {
        match self {
            Self::H264 => h264::nal_type(unit[0]) == h264::NAL_AUD,
            Self::H265 => h265::nal_type(unit[0]) == h265::NAL_AUD,
        }
    }

    /// Whether `unit` describes the sequence: an SPS, or for H.265 a VPS.
    fn is_sequence_set(self, unit: &[u8]) -> bool {
        match self {
            Self::H264 => h264::nal_type(unit[0]) == h264::NAL_SPS,
            Self::H265 => {
                matches!(h265::nal_type(unit[0]), h265::NAL_VPS | h265::NAL_SPS)
            }
        }
    }

    fn is_parameter_set(self, unit: &[u8]) -> bool {
        match self {
            Self::H264 => {
                matches!(h264::nal_type(unit[0]), h264::NAL_SPS | h264::NAL_PPS)
            }
            Self::H265 => matches!(
                h265::nal_type(unit[0]),
                h265::NAL_VPS | h265::NAL_SPS | h265::NAL_PPS
            ),
        }
    }
}

/// An access unit's NAL units in the Annex B format, behind an access unit
/// delimiter when it has none, as TS carriage requires, and then `sets`
/// when it carries no parameter sets of its own.
fn nal_parts<'a>(units: &'a NalUnits, nal: Nal, sets: &'a [Bytes]) -> Vec<&'a [u8]> {
    let units: Vec<&[u8]> = units
        .units()
        .iter()
        .map(|unit| &unit[..])
        .filter(|unit| !unit.is_empty())
        .collect();
    let mut parts = Vec::with_capacity(2 * (units.len() + sets.len()) + 2);
    let rest = match units.split_first() {
        Some((&first, rest)) if nal.is_aud(first) => {
            parts.extend([START_CODE, first]);
            rest
        }
        _ => {
            let aud = match nal {
                Nal::H264 => H264_AUD,
                Nal::H265 => h265_aud(&units),
            };
            parts.extend([START_CODE, aud]);
            &units[..]
        }
    };
    if !rest.iter().any(|unit| nal.is_sequence_set(unit)) {
        for set in sets {
            parts.extend([START_CODE, &set[..]]);
        }
    }
    for &unit in rest {
        let start = if nal.is_parameter_set(unit) {
            START_CODE
        } else {
            SHORT_START_CODE
        };
        parts.extend([start, unit]);
    }
    parts
}

/// An H.265 access unit delimiter in the temporal sub-layer of `units`'
/// first picture, for any slice types.
fn h265_aud(units: &[&[u8]]) -> &'static [u8] {
    static AUDS: [[u8; 3]; 7] = [
        [0x46, 0x01, 0x50],
        [0x46, 0x02, 0x50],
        [0x46, 0x03, 0x50],
        [0x46, 0x04, 0x50],
        [0x46, 0x05, 0x50],
        [0x46, 0x06, 0x50],
        [0x46, 0x07, 0x50],
    ];
    let temporal_id_plus1 = units
        .iter()
        .find(|unit| unit.len() >= 2 && h265::is_vcl(h265::nal_type(unit[0])))
        .map_or(1, |unit| unit[1] & 0x07)
        .max(1);
    &AUDS[usize::from(temporal_id_plus1 - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_take_iso_639_codes() {
        assert_eq!(iso_639("eng"), Some(*b"eng"));
        assert_eq!(iso_639("POR"), Some(*b"por"));
        assert_eq!(iso_639("en"), None);
        assert_eq!(iso_639("en-US"), None);
        assert_eq!(iso_639("e1g"), None);
    }

    #[test]
    fn av1_descriptors_come_from_the_record() {
        let record = [0x81, 0x08, 0x0C, 0x00, 0x0A];
        assert_eq!(
            av1_descriptor(&record),
            Some([0x80, 0x04, 0x81, 0x08, 0x0C, 0xC0])
        );
        assert_eq!(av1_descriptor(&record[..3]), None);
    }

    #[test]
    fn access_units_get_a_delimiter_and_start_codes() {
        let sps = Bytes::from_static(&[0x67, 0x42]);
        let pps = Bytes::from_static(&[0x68, 0xCE]);
        let idr = Bytes::from_static(&[0x65, 0x88]);
        let units = NalUnits::new(vec![sps, pps, idr]);
        assert_eq!(
            nal_parts(&units, Nal::H264, &[]).concat(),
            [
                0, 0, 0, 1, 0x09, 0xF0, 0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xCE,
                0, 0, 1, 0x65, 0x88
            ]
        );
        let aud = Bytes::from_static(&[0x09, 0x10]);
        let units = NalUnits::new(vec![aud, Bytes::from_static(&[0x41, 0x9A])]);
        assert_eq!(
            nal_parts(&units, Nal::H264, &[]).concat(),
            [0, 0, 0, 1, 0x09, 0x10, 0, 0, 1, 0x41, 0x9A]
        );
        // H.265: the delimiter takes the picture's temporal sub-layer.
        let trail = Bytes::from_static(&[0x02, 0x03, 0xAF]);
        let units = NalUnits::new(vec![trail]);
        assert_eq!(nal_parts(&units, Nal::H265, &[])[1], &[0x46, 0x03, 0x50]);

        // A keyframe without parameter sets gets the configuration's, after
        // the delimiter; one with its own keeps them.
        let sets = [
            Bytes::from_static(&[0x67, 0x42]),
            Bytes::from_static(&[0x68, 0xCE]),
        ];
        let idr = NalUnits::new(vec![Bytes::from_static(&[0x65, 0x88])]);
        assert_eq!(
            nal_parts(&idr, Nal::H264, &sets).concat(),
            [
                0, 0, 0, 1, 0x09, 0xF0, 0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xCE,
                0, 0, 1, 0x65, 0x88
            ]
        );
        let own = NalUnits::new(vec![
            Bytes::from_static(&[0x67, 0x4D]),
            Bytes::from_static(&[0x65, 0x88]),
        ]);
        assert_eq!(
            nal_parts(&own, Nal::H264, &sets).concat(),
            [
                0, 0, 0, 1, 0x09, 0xF0, 0, 0, 0, 1, 0x67, 0x4D, 0, 0, 1, 0x65, 0x88
            ]
        );
    }
}
