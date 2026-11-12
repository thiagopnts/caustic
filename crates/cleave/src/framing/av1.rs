//! The AV1 parser: low-overhead OBUs grouped into temporal units.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use lumen::codec::{Av1, Av1Config, VideoParams};
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::Metadata;
use lumen::stage::{Emit, Inline, Stage};
use lumen::time::FrameRate;

use super::{Chunk, Clock, Extract, Payload, Timing, add_captions, to_timecode};
use crate::av1::{self, Extent, SequenceHeader};
use crate::config;
use crate::sei::{self, ClockTimestamp};

/// The longest OBU the parser assembles across chunks: 64 MiB.
const MAX_JOINED: usize = 64 << 20;

/// Frames an AV1 low-overhead bitstream into temporal units, following the
/// rules of the [`framing`](crate::framing) module.
///
/// A temporal unit ends at the next temporal delimiter, or with a chunk that
/// is [`complete`](Chunk::complete). Its payload keeps every OBU but
/// temporal delimiters and padding. The frame rate comes from the sequence
/// header's timing information; timecode and captions from metadata OBUs.
#[derive(Debug)]
pub struct Av1Parser {
    /// The start of an OBU that continues in the next chunk.
    partial: BytesMut,
    unit: TemporalUnit,
    clock: Clock,
    extract: Extract,
    /// The rate to place frames at when the stream signals none.
    rate: FrameRate,
    /// The latest sequence header.
    sequence: Option<Sequence>,
    /// The sequence header OBU of the last configuration.
    configured: Option<Bytes>,
    /// The last complete clock timestamp, which partial ones build on.
    timecode: Option<ClockTimestamp>,
}

#[derive(Debug)]
struct Sequence {
    obu: Bytes,
    header: SequenceHeader,
}

/// The temporal unit being gathered.
#[derive(Debug, Default)]
struct TemporalUnit {
    payload: Payload,
    /// Set by the first frame header.
    timing: Option<(Timing, FrameFlags)>,
    /// Whether the first frame is a key frame.
    key_frame: bool,
    sequence_header: bool,
    meta: Metadata,
}

impl Default for Av1Parser {
    fn default() -> Self {
        Self {
            partial: BytesMut::new(),
            unit: TemporalUnit::default(),
            clock: Clock::default(),
            extract: Extract::NONE,
            rate: FrameRate::FPS_25,
            sequence: None,
            configured: None,
            timecode: None,
        }
    }
}

impl Av1Parser {
    /// A parser at the start of a stream, extracting no metadata.
    pub fn new() -> Self {
        Self::default()
    }

    /// Extracts `extract` into frame metadata.
    pub fn extract(mut self, extract: Extract) -> Self {
        self.extract = extract;
        self
    }

    /// The frame rate to place unstamped frames at when the stream signals
    /// none: 25 fps unless set.
    pub fn with_frame_rate(mut self, rate: FrameRate) -> Self {
        self.rate = rate;
        self
    }

    fn frame_rate(&self) -> FrameRate {
        self.sequence
            .as_ref()
            .and_then(|sequence| sequence.header.frame_rate())
            .and_then(|(frames, seconds)| FrameRate::new(frames, seconds))
            .unwrap_or(self.rate)
    }

    /// Continues the OBU carried from the previous chunk into `data`.
    /// Returns how many bytes of `data` it took.
    fn resume(&mut self, data: &Bytes, out: &mut impl Emit<Frame<Av1>>) -> usize {
        let mut taken = 0;
        // The header and size field first, a byte at a time: ten at most.
        let len = loop {
            match av1::extent(&self.partial) {
                Extent::Whole { len, .. } | Extent::Partial { len: Some(len) } => {
                    break len;
                }
                Extent::Partial { len: None } if taken < data.len() => {
                    self.partial.extend_from_slice(&data[taken..=taken]);
                    taken += 1;
                }
                Extent::Partial { len: None } => return taken,
                Extent::Invalid => {
                    log::debug!("av1: dropping a malformed OBU");
                    self.partial.clear();
                    return 0;
                }
            }
        };
        if len > MAX_JOINED {
            log::warn!("av1: dropping an OBU longer than {MAX_JOINED} bytes");
            self.partial.clear();
            return data.len();
        }
        let wanted = len
            .saturating_sub(self.partial.len())
            .min(data.len() - taken);
        self.partial.extend_from_slice(&data[taken..taken + wanted]);
        taken += wanted;
        if self.partial.len() == len {
            let obu = self.partial.split().freeze();
            self.obu(&obu, 0, len, out);
        }
        taken
    }

    /// Takes in the OBU at `source[start..end]`.
    fn obu(
        &mut self,
        source: &Bytes,
        start: usize,
        end: usize,
        out: &mut impl Emit<Frame<Av1>>,
    ) {
        let Some(obu) = av1::parse_obu(&source[start..end]) else {
            return;
        };
        match obu.obu_type {
            av1::OBU_TEMPORAL_DELIMITER => {
                self.flush_unit(out);
                return;
            }
            av1::OBU_PADDING => return,
            av1::OBU_SEQUENCE_HEADER => {
                if let Some(header) = SequenceHeader::parse(obu.payload) {
                    let obu = source.slice(start..end);
                    self.sequence = Some(Sequence { obu, header });
                }
                self.unit.sequence_header = true;
            }
            av1::OBU_FRAME_HEADER | av1::OBU_FRAME if self.unit.timing.is_none() => {
                let rate = self.frame_rate();
                self.unit.timing = Some(self.clock.stamp_frame(rate));
                self.unit.key_frame = self
                    .sequence
                    .as_ref()
                    .and_then(|sequence| av1::is_key_frame(obu.payload, &sequence.header))
                    .unwrap_or(false);
            }
            av1::OBU_METADATA if self.extract != Extract::NONE => {
                self.metadata(source, obu.payload);
            }
            _ => {}
        }
        self.unit.payload.append(source, start, end);
    }

    fn metadata(&mut self, source: &Bytes, payload: &[u8]) {
        match av1::metadata(payload) {
            Some(av1::Metadata::Timecode(stamp))
                if self.extract.contains(Extract::TIMECODE) =>
            {
                let rate = self.frame_rate();
                if let Some(timecode) = to_timecode(stamp, &mut self.timecode, rate) {
                    self.unit.meta.insert(timecode);
                }
            }
            Some(av1::Metadata::ItuTT35(t35))
                if self.extract.contains(Extract::CAPTIONS) =>
            {
                if let Some(cc_data) = sei::a53_cc_data(t35) {
                    add_captions(&mut self.unit.meta, source.slice_ref(cc_data));
                }
            }
            _ => {}
        }
    }

    /// Emits the gathered temporal unit, if it holds a frame.
    fn flush_unit(&mut self, out: &mut impl Emit<Frame<Av1>>) {
        let unit = std::mem::take(&mut self.unit);
        let Some((timing, mut flags)) = unit.timing else {
            if !matches!(unit.payload, Payload::Empty) {
                log::trace!("av1: dropping OBUs outside any frame");
            }
            return;
        };
        // A key frame is a sync point once a sequence header is known.
        if unit.key_frame && self.sequence.is_some() {
            flags |= FrameFlags::KEY;
        }
        let mut frame =
            Frame::<Av1>::new(timing.pts, unit.payload.finish()).with_flags(flags);
        frame.dts = timing.dts;
        frame.meta = unit.meta;
        frame.config = if unit.sequence_header {
            self.configure()
        } else {
            None
        };
        out.emit(frame);
    }

    /// A new configuration, if the sequence header changed since the last.
    fn configure(&mut self) -> Option<Arc<Av1Config>> {
        let sequence = self.sequence.as_ref()?;
        if self.configured.as_ref() == Some(&sequence.obu) {
            return None;
        }
        self.configured = Some(sequence.obu.clone());
        let header = &sequence.header;
        let video = VideoParams {
            width: header.max_frame_width,
            height: header.max_frame_height,
            frame_rate: header
                .frame_rate()
                .and_then(|(frames, seconds)| FrameRate::new(frames, seconds)),
        };
        log::debug!(
            "av1: {}x{} at {:?}, {}",
            video.width,
            video.height,
            video.frame_rate,
            header.codec_string()
        );
        Some(Arc::new(Av1Config {
            record: config::av1_codec_config(header, &sequence.obu),
            video,
        }))
    }
}

impl Stage for Av1Parser {
    type In = Chunk;
    type Out = Frame<Av1>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "parse",
            level = "trace",
            skip_all,
            fields(codec = <Av1 as lumen::codec::Codec>::NAME, bytes = chunk.data.len())
        )
    )]
    fn push(&mut self, chunk: Chunk, out: &mut impl Emit<Frame<Av1>>) {
        let data = &chunk.data;
        let mut pos = 0;
        if !self.partial.is_empty() {
            pos = self.resume(data, out);
        }
        if pos < data.len() {
            self.clock.chunk(&chunk); // an OBU begins in this chunk
        }
        while pos < data.len() {
            match av1::extent(&data[pos..]) {
                Extent::Whole { len, .. } => {
                    self.obu(data, pos, pos + len, out);
                    pos += len;
                }
                Extent::Partial { len } => {
                    if len.is_some_and(|len| len > MAX_JOINED) {
                        log::warn!("av1: dropping an OBU longer than {MAX_JOINED} bytes");
                    } else {
                        self.partial.extend_from_slice(&data[pos..]);
                    }
                    break;
                }
                Extent::Invalid => {
                    log::debug!(
                        "av1: dropping {} bytes at a malformed OBU",
                        data.len() - pos
                    );
                    break;
                }
            }
        }
        if chunk.complete {
            if !self.partial.is_empty() {
                log::debug!("av1: dropping a truncated OBU");
                self.partial.clear();
            }
            self.flush_unit(out);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<Frame<Av1>>) {
        if !self.partial.is_empty() {
            log::debug!("av1: dropping a truncated OBU at the end of the stream");
            self.partial.clear();
        }
        self.flush_unit(out);
    }
}

impl Inline for Av1Parser {}
