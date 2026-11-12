//! The Annex B parsers. H.264 and H.265 share everything but NAL syntax: a
//! [`Syntax`] supplies that, and [`NalParser`] does the rest.

use std::borrow::Cow;
use std::fmt;
use std::sync::Arc;

use bytes::Bytes;
use lumen::codec::{
    AvcConfig, Codec, CodecConfig, H264, H265, HevcConfig, NalUnits, VideoParams,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::Metadata;
use lumen::stage::{Emit, Inline, Stage};
use lumen::time::FrameRate;

use super::{Chunk, Clock, Extract, Timing, add_captions, to_timecode};
use crate::annexb::Splitter;
use crate::au::{H264Detector, H265Detector};
use crate::bits::remove_emulation_prevention;
use crate::sei::{self, ClockTimestamp, Message};
use crate::{config, h264, h265};

/// What a NAL unit is to the parser.
enum Unit {
    /// A coded slice of a picture.
    Slice(Slice),
    /// A parameter set: its NAL type and id.
    ParameterSet { kind: u8, id: u32 },
    /// SEI messages.
    Sei,
    /// Carries nothing worth keeping: an AUD or filler.
    Skip,
    /// Kept as it is.
    Other,
}

/// What a slice says about its picture.
#[derive(Clone, Copy)]
struct Slice {
    /// An IDR or IRAP picture.
    random_access: bool,
    /// An I or SI slice.
    intra: bool,
    /// Nothing references the picture.
    discardable: bool,
}

/// A parameter set NAL unit and its identity.
#[derive(Clone, PartialEq, Eq, Debug)]
struct ParameterSet {
    kind: u8,
    id: u32,
    nal: Bytes,
}

/// The codec-specific half of an Annex B parser.
trait Syntax: Default + fmt::Debug {
    type Codec: Codec<Payload = NalUnits>;
    /// The NAL header length.
    const HEADER_LEN: usize;
    /// The parameter-set NAL types a configuration needs.
    const SETS: &'static [u8];

    /// Whether `nal` begins a new access unit.
    fn is_boundary(&mut self, nal: &[u8]) -> bool;
    /// Classifies `nal`, keeping the parameter sets later parsing needs.
    fn classify(&mut self, nal: &[u8]) -> Unit;
    /// The clock timestamp an SEI message carries, if any.
    fn timecode(&self, message: &Message<'_>) -> Option<ClockTimestamp>;
    /// The frame rate the latest parameter sets signal.
    fn frame_rate(&self) -> Option<FrameRate>;
    /// The configuration that `sets` describe.
    fn config(sets: &[ParameterSet]) -> Option<<Self::Codec as Codec>::Config>;
}

#[derive(Debug)]
struct NalParser<S: Syntax> {
    splitter: Splitter,
    framer: Framer<S>,
}

/// Groups NAL units into access units.
#[derive(Debug)]
struct Framer<S: Syntax> {
    syntax: S,
    access: Access,
    clock: Clock,
    extract: Extract,
    /// The rate to place frames at when the stream signals none.
    rate: FrameRate,
    /// The stream's parameter sets, as of the last access unit.
    sets: Vec<ParameterSet>,
    /// The parameter sets the last configuration was built from.
    configured: Option<Vec<ParameterSet>>,
    /// The last complete clock timestamp, which partial ones build on.
    timecode: Option<ClockTimestamp>,
}

/// The access unit being gathered.
#[derive(Debug, Default)]
struct Access {
    units: Vec<Bytes>,
    /// Set by the first slice.
    timing: Option<(Timing, FrameFlags)>,
    random_access: bool,
    /// Whether the first slice is intra.
    intra: bool,
    recovery_point: bool,
    referenced: bool,
    sets: Vec<ParameterSet>,
    meta: Metadata,
}

impl<S: Syntax> Default for NalParser<S> {
    fn default() -> Self {
        Self {
            splitter: Splitter::new(),
            framer: Framer {
                syntax: S::default(),
                access: Access::default(),
                clock: Clock::default(),
                extract: Extract::NONE,
                rate: FrameRate::FPS_25,
                sets: Vec::new(),
                configured: None,
                timecode: None,
            },
        }
    }
}

impl<S: Syntax> NalParser<S> {
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "parse",
            level = "trace",
            skip_all,
            fields(codec = <S::Codec as Codec>::NAME, bytes = chunk.data.len())
        )
    )]
    fn push(&mut self, chunk: Chunk, out: &mut impl Emit<Frame<S::Codec>>) {
        let framer = &mut self.framer;
        let mut timed = false;
        let began =
            self.splitter
                .push(chunk.data.clone(), chunk.complete, |nal, carried| {
                    // Units carried from earlier chunks come first and keep their
                    // timing; the chunk's goes to the units that begin in it.
                    if !carried && !timed {
                        framer.clock.chunk(&chunk);
                        timed = true;
                    }
                    framer.nal(nal, out);
                });
        if began && !timed {
            framer.clock.chunk(&chunk);
        }
        if chunk.complete {
            framer.flush(out);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<Frame<S::Codec>>) {
        if let Some(nal) = self.splitter.finish() {
            self.framer.nal(nal, out);
        }
        self.framer.flush(out);
    }
}

impl<S: Syntax> Framer<S> {
    fn nal(&mut self, nal: Bytes, out: &mut impl Emit<Frame<S::Codec>>) {
        if self.syntax.is_boundary(&nal) {
            self.flush(out);
        }
        match self.syntax.classify(&nal) {
            Unit::Slice(slice) => self.slice(slice),
            Unit::ParameterSet { kind, id } => upsert(
                &mut self.access.sets,
                ParameterSet {
                    kind,
                    id,
                    nal: nal.clone(),
                },
            ),
            Unit::Sei => self.sei(&nal),
            Unit::Skip => return,
            Unit::Other => {}
        }
        self.access.units.push(nal);
    }

    fn slice(&mut self, slice: Slice) {
        if self.access.timing.is_none() {
            let rate = self.frame_rate();
            self.access.timing = Some(self.clock.stamp_frame(rate));
            self.access.intra = slice.intra;
        }
        self.access.random_access |= slice.random_access;
        self.access.referenced |= !slice.discardable;
    }

    fn frame_rate(&self) -> FrameRate {
        self.syntax.frame_rate().unwrap_or(self.rate)
    }

    fn sei(&mut self, nal: &Bytes) {
        let Some(body) = nal.get(S::HEADER_LEN..) else {
            return;
        };
        let rbsp = remove_emulation_prevention(body);
        for message in sei::messages(&rbsp) {
            match message.payload_type {
                sei::RECOVERY_POINT => self.access.recovery_point = true,
                sei::USER_DATA_REGISTERED if self.extract.contains(Extract::CAPTIONS) => {
                    if let Some(cc_data) = sei::a53_cc_data(message.payload) {
                        // Shared with the NAL unit unless unescaping copied it.
                        let cc_data = match &rbsp {
                            Cow::Borrowed(_) => nal.slice_ref(cc_data),
                            Cow::Owned(_) => Bytes::copy_from_slice(cc_data),
                        };
                        add_captions(&mut self.access.meta, cc_data);
                    }
                }
                _ if self.extract.contains(Extract::TIMECODE) => {
                    let rate = self.frame_rate();
                    if let Some(stamp) = self.syntax.timecode(&message)
                        && let Some(timecode) =
                            to_timecode(stamp, &mut self.timecode, rate)
                    {
                        self.access.meta.insert(timecode);
                    }
                }
                _ => {}
            }
        }
    }

    /// Emits the gathered access unit, if it holds a picture.
    fn flush(&mut self, out: &mut impl Emit<Frame<S::Codec>>) {
        let access = std::mem::take(&mut self.access);
        let key = access.random_access || (access.recovery_point && access.intra);
        self.record(access.sets, key);
        let Some((timing, mut flags)) = access.timing else {
            if !access.units.is_empty() {
                log::trace!(
                    "{}: dropping {} NAL units outside any picture",
                    <S::Codec as Codec>::NAME,
                    access.units.len()
                );
            }
            return;
        };
        if key {
            flags |= FrameFlags::KEY;
        }
        if !access.referenced {
            flags |= FrameFlags::DISCARDABLE;
        }
        let mut frame = Frame::<S::Codec>::new(timing.pts, NalUnits::new(access.units))
            .with_flags(flags);
        frame.dts = timing.dts;
        frame.meta = access.meta;
        frame.config = if key { self.configure() } else { None };
        out.emit(frame);
    }

    /// Takes in an access unit's parameter sets. A keyframe that carries a
    /// whole group replaces the stream's, dropping ids that fell out of use;
    /// anything else updates them by id.
    fn record(&mut self, sets: Vec<ParameterSet>, key: bool) {
        if sets.is_empty() {
            return;
        }
        let whole = S::SETS
            .iter()
            .all(|&kind| sets.iter().any(|set| set.kind == kind));
        if key && whole {
            self.sets = sets;
        } else {
            for set in sets {
                upsert(&mut self.sets, set);
            }
        }
    }

    /// A new configuration, if the parameter sets changed since the last.
    fn configure(&mut self) -> Option<Arc<<S::Codec as Codec>::Config>> {
        if self.configured.as_ref() == Some(&self.sets) {
            return None;
        }
        self.configured = Some(self.sets.clone());
        let config = S::config(&self.sets)?;
        if let Some(video) = config.video() {
            log::debug!(
                "{}: {}x{} at {:?}",
                <S::Codec as Codec>::NAME,
                video.width,
                video.height,
                video.frame_rate
            );
        }
        Some(Arc::new(config))
    }
}

/// Inserts `set`, replacing the one of the same type and id.
fn upsert(sets: &mut Vec<ParameterSet>, set: ParameterSet) {
    match sets
        .iter_mut()
        .find(|existing| (existing.kind, existing.id) == (set.kind, set.id))
    {
        Some(existing) => *existing = set,
        None => sets.push(set),
    }
}

/// The NAL units of `kind` among `sets`.
fn nals(sets: &[ParameterSet], kind: u8) -> Vec<&[u8]> {
    sets.iter()
        .filter(|set| set.kind == kind)
        .map(|set| &set.nal[..])
        .collect()
}

fn rate(ratio: Option<(u32, u32)>) -> Option<FrameRate> {
    ratio.and_then(|(frames, seconds)| FrameRate::new(frames, seconds))
}

#[derive(Debug, Default)]
struct Avc {
    detector: H264Detector,
    sps: Option<h264::Sps>,
}

impl Syntax for Avc {
    type Codec = H264;
    const HEADER_LEN: usize = 1;
    const SETS: &'static [u8] = &[h264::NAL_SPS, h264::NAL_PPS];

    fn is_boundary(&mut self, nal: &[u8]) -> bool {
        self.detector.is_boundary(nal)
    }

    fn classify(&mut self, nal: &[u8]) -> Unit {
        let header = nal[0];
        let discardable = header & 0x60 == 0; // nal_ref_idc
        match h264::nal_type(header) {
            nal_type @ (h264::NAL_SLICE | h264::NAL_DPA | h264::NAL_IDR) => {
                Unit::Slice(Slice {
                    random_access: h264::is_idr(nal_type),
                    intra: h264::is_intra_slice(nal),
                    discardable,
                })
            }
            // Data partitions B and C, which have no slice header.
            3 | 4 => Unit::Slice(Slice {
                random_access: false,
                intra: false,
                discardable,
            }),
            h264::NAL_SPS => {
                let sps = h264::Sps::parse(nal);
                if sps.is_some() {
                    self.sps = sps;
                }
                Unit::ParameterSet {
                    kind: h264::NAL_SPS,
                    id: sps.map_or(0, |sps| sps.id),
                }
            }
            h264::NAL_PPS => Unit::ParameterSet {
                kind: h264::NAL_PPS,
                id: h264::pps_id(nal).unwrap_or(0),
            },
            h264::NAL_SEI => Unit::Sei,
            h264::NAL_AUD | h264::NAL_FILLER => Unit::Skip,
            _ => Unit::Other,
        }
    }

    fn timecode(&self, message: &Message<'_>) -> Option<ClockTimestamp> {
        if message.payload_type != sei::PIC_TIMING {
            return None;
        }
        h264::pic_timing(message.payload, self.sps.as_ref()?)
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        rate(self.sps?.frame_rate())
    }

    fn config(sets: &[ParameterSet]) -> Option<AvcConfig> {
        let (sps_nals, pps_nals) = (nals(sets, h264::NAL_SPS), nals(sets, h264::NAL_PPS));
        let sps = h264::Sps::parse(sps_nals.first()?)?;
        if pps_nals.is_empty() {
            return None;
        }
        Some(AvcConfig {
            record: config::avc_decoder_config(&sps, &sps_nals, &pps_nals),
            video: VideoParams {
                width: sps.width,
                height: sps.height,
                frame_rate: rate(sps.frame_rate()),
            },
        })
    }
}

#[derive(Debug, Default)]
struct Hevc {
    detector: H265Detector,
    sps: Option<h265::Sps>,
    vps: Option<h265::Vps>,
}

impl Syntax for Hevc {
    type Codec = H265;
    const HEADER_LEN: usize = 2;
    const SETS: &'static [u8] = &[h265::NAL_VPS, h265::NAL_SPS, h265::NAL_PPS];

    fn is_boundary(&mut self, nal: &[u8]) -> bool {
        self.detector.is_boundary(nal)
    }

    fn classify(&mut self, nal: &[u8]) -> Unit {
        let [header0, header1, ..] = *nal else {
            return Unit::Other;
        };
        // Enhancement layers ride along with the base layer's pictures.
        if h265::layer_id(header0, header1) > 0 {
            return Unit::Other;
        }
        match h265::nal_type(header0) {
            nal_type if h265::is_vcl(nal_type) => Unit::Slice(Slice {
                random_access: h265::is_irap(nal_type),
                intra: false,
                // A sub-layer non-reference picture in the highest sub-layer
                // is referenced by nothing.
                discardable: h265::is_sub_layer_non_reference(nal_type)
                    && self.sps.is_some_and(|sps| {
                        h265::temporal_id(header1) == sps.max_sub_layers_minus1
                    }),
            }),
            h265::NAL_VPS => {
                if let Some(vps) = h265::Vps::parse(nal) {
                    self.vps = Some(vps);
                }
                Unit::ParameterSet {
                    kind: h265::NAL_VPS,
                    id: h265::vps_id(nal).map_or(0, u32::from),
                }
            }
            h265::NAL_SPS => {
                let sps = h265::Sps::parse(nal);
                if sps.is_some() {
                    self.sps = sps;
                }
                Unit::ParameterSet {
                    kind: h265::NAL_SPS,
                    id: sps.map_or(0, |sps| sps.id),
                }
            }
            h265::NAL_PPS => Unit::ParameterSet {
                kind: h265::NAL_PPS,
                id: h265::pps_id(nal).unwrap_or(0),
            },
            h265::NAL_SEI_PREFIX | h265::NAL_SEI_SUFFIX => Unit::Sei,
            h265::NAL_AUD | h265::NAL_FILLER => Unit::Skip,
            _ => Unit::Other,
        }
    }

    fn timecode(&self, message: &Message<'_>) -> Option<ClockTimestamp> {
        (message.payload_type == sei::TIME_CODE)
            .then(|| sei::time_code(message.payload))
            .flatten()
    }

    fn frame_rate(&self) -> Option<FrameRate> {
        let sps = self.sps.and_then(|sps| sps.frame_rate());
        rate(sps.or_else(|| self.vps?.frame_rate()))
    }

    fn config(sets: &[ParameterSet]) -> Option<HevcConfig> {
        let vps_nals = nals(sets, h265::NAL_VPS);
        let (sps_nals, pps_nals) = (nals(sets, h265::NAL_SPS), nals(sets, h265::NAL_PPS));
        let sps = h265::Sps::parse(sps_nals.first()?)?;
        if vps_nals.is_empty() || pps_nals.is_empty() {
            return None;
        }
        let vps_rate = || h265::Vps::parse(vps_nals.first()?)?.frame_rate();
        Some(HevcConfig {
            record: config::hevc_decoder_config(&sps, &vps_nals, &sps_nals, &pps_nals),
            video: VideoParams {
                width: sps.width,
                height: sps.height,
                frame_rate: rate(sps.frame_rate().or_else(vps_rate)),
            },
        })
    }
}

macro_rules! parser {
    ($(#[$doc:meta])* $name:ident, $syntax:ty, $codec:ty) => {
        $(#[$doc])*
        #[derive(Debug, Default)]
        pub struct $name(NalParser<$syntax>);

        impl $name {
            /// A parser at the start of a stream, extracting no metadata.
            pub fn new() -> Self {
                Self::default()
            }

            /// Extracts `extract` into frame metadata.
            pub fn extract(mut self, extract: Extract) -> Self {
                self.0.framer.extract = extract;
                self
            }

            /// The frame rate to place unstamped frames at when the stream
            /// signals none: 25 fps unless set.
            pub fn with_frame_rate(mut self, rate: FrameRate) -> Self {
                self.0.framer.rate = rate;
                self
            }
        }

        impl Stage for $name {
            type In = Chunk;
            type Out = Frame<$codec>;

            fn push(&mut self, chunk: Chunk, out: &mut impl Emit<Frame<$codec>>) {
                self.0.push(chunk, out);
            }

            fn flush(&mut self, out: &mut impl Emit<Frame<$codec>>) {
                self.0.flush(out);
            }
        }

        impl Inline for $name {}
    };
}

parser! {
    /// Frames an H.264 Annex B stream into access units, following the
    /// rules of the [`framing`](crate::framing) module.
    ///
    /// Timecode comes from `pic_timing` SEI, which the SPS must announce
    /// with `pic_struct_present_flag` and HRD parameters.
    H264Parser, Avc, H264
}

parser! {
    /// Frames an H.265 Annex B stream into access units, following the
    /// rules of the [`framing`](crate::framing) module.
    ///
    /// Timecode comes from `time_code` SEI. The frame rate comes from the
    /// SPS VUI, or else from the VPS.
    H265Parser, Hevc, H265
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264::tests::BitWriter;
    use lumen::meta::CaptionData;
    use lumen::timecode::Timecode;

    fn annexb(nals: &[&[u8]]) -> Bytes {
        let mut stream = Vec::new();
        for nal in nals {
            stream.extend_from_slice(&[0, 0, 0, 1]);
            stream.extend_from_slice(nal);
        }
        Bytes::from(stream)
    }

    fn parse<P: Stage<In = Chunk>>(mut parser: P, stream: Bytes) -> Vec<P::Out> {
        let mut frames = Vec::new();
        parser.push(Chunk::new(stream), &mut frames);
        parser.flush(&mut frames);
        frames
    }

    /// An escaped SEI NAL unit holding one message.
    fn sei(payload_type: u8, payload: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(u64::from(payload_type), 8);
        w.bits(payload.len() as u64, 8);
        for &byte in payload {
            w.bits(u64::from(byte), 8);
        }
        w.bits(0x80, 8);
        let mut nal = vec![0x06];
        nal.extend_from_slice(&w.finish_escaped());
        nal
    }

    /// A 320x240 baseline SPS at 29.97 fps whose `pic_timing` carries
    /// 24-bit delays and clock timestamps.
    fn timed_sps() -> Vec<u8> {
        let mut w = BitWriter::default();
        for value in [0, 0, 2, 1] {
            w.ue(value); // id, log2_max_frame_num_minus4, poc type 2, ref frames
        }
        w.bit(0);
        w.ue(19);
        w.ue(14);
        w.bits(0b110, 3); // frame_mbs_only, direct_8x8_inference, no cropping
        w.bit(1); // vui_parameters_present_flag
        w.bits(0, 4); // no aspect ratio, overscan, signal type, chroma location
        w.bit(1); // timing_info_present_flag
        w.bits(1_001, 32);
        w.bits(60_000, 32);
        w.bit(1); // fixed_frame_rate_flag
        w.bit(1); // nal_hrd_parameters_present_flag
        w.ue(0); // cpb_cnt_minus1
        w.bits(0, 8);
        w.ue(0);
        w.ue(0);
        w.bit(0);
        for len_minus1 in [23, 23, 23] {
            w.bits(len_minus1, 5);
        }
        w.bits(24, 5); // time_offset_length
        w.bit(0); // vcl_hrd_parameters_present_flag
        w.bit(1); // low_delay_hrd_flag
        w.bit(1); // pic_struct_present_flag
        w.bit(0); // bitstream_restriction_flag
        w.bit(1); // rbsp_stop_one_bit
        let mut nal = vec![0x67, 66, 0, 30];
        nal.extend_from_slice(&w.finish_escaped());
        nal
    }

    /// A `pic_timing` payload for [`timed_sps`]: a full drop-frame timestamp,
    /// or only its frame number.
    fn pic_timing(frames: u64, full: Option<(u64, u64, u64)>) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(0, 24 + 24); // cpb_removal_delay, dpb_output_delay
        w.bits(0, 4); // pic_struct: frame
        w.bit(1); // clock_timestamp_flag
        w.bits(0, 3); // ct_type, nuit_field_based_flag
        w.bits(4, 5); // counting_type: drop-frame
        w.bit(u32::from(full.is_some()));
        w.bit(0); // discontinuity_flag
        w.bit(1); // cnt_dropped_flag
        w.bits(frames, 8);
        match full {
            Some((hours, minutes, seconds)) => {
                w.bits(seconds, 6);
                w.bits(minutes, 6);
                w.bits(hours, 5);
            }
            None => w.bit(0), // seconds_flag
        }
        w.bits(0, 24); // time_offset
        w.finish()
    }

    const PPS: &[u8] = &[0x68, 0xCE, 0x38, 0x80];
    const IDR: &[u8] = &[0x65, 0x88, 0x80]; // first_mb 0, slice_type 7 (I)
    const I_SLICE: &[u8] = &[0x61, 0x88, 0x80]; // non-IDR, slice_type 7
    const P_SLICE: &[u8] = &[0x41, 0x98, 0x80]; // slice_type 5 (P)
    const B_SLICE: &[u8] = &[0x01, 0x98, 0x80]; // nal_ref_idc 0

    #[test]
    fn pic_timing_becomes_drop_frame_timecode() {
        let sps = timed_sps();
        let first = sei(1, &pic_timing(28, Some((1, 0, 59))));
        let second = sei(1, &pic_timing(29, None));
        let stream = annexb(&[&sps, PPS, &first, IDR, &second, P_SLICE]);
        let frames = parse(H264Parser::new().extract(Extract::TIMECODE), stream.clone());
        let labels: Vec<String> = frames
            .iter()
            .map(|frame| frame.meta.get::<Timecode>().unwrap().to_string())
            .collect();
        assert_eq!(labels, ["01:00:59;28", "01:00:59;29"]);
        let video = frames[0].config.as_ref().unwrap().video;
        assert_eq!(video.frame_rate, Some(FrameRate::FPS_29_97));

        let plain = parse(H264Parser::new(), stream);
        assert!(
            plain.iter().all(|frame| frame.meta.is_empty()),
            "not asked for"
        );
    }

    #[test]
    fn recovery_points_make_intra_pictures_keys() {
        let recovery = sei(6, &[0x84]); // recovery_frame_cnt 0, exact match
        let stream = annexb(&[
            &timed_sps(),
            PPS,
            &recovery,
            I_SLICE,
            P_SLICE,
            &recovery,
            P_SLICE, // a recovery point without an intra slice
            B_SLICE,
        ]);
        let frames = parse(H264Parser::new(), stream);
        let flags: Vec<FrameFlags> = frames.iter().map(|frame| frame.flags).collect();
        assert_eq!(
            flags,
            [
                FrameFlags::KEY,
                FrameFlags::NONE,
                FrameFlags::NONE,
                FrameFlags::DISCARDABLE
            ]
        );
        assert!(
            frames[0].config.is_some(),
            "the first key carries the configuration"
        );
    }

    #[test]
    fn configurations_follow_parameter_set_changes() {
        let sps = timed_sps();
        let other_pps: &[u8] = &[0x68, 0x53, 0x88, 0x80]; // pic_parameter_set_id 1
        let mut changed = sps.clone();
        changed[4] ^= 0x01; // max_num_ref_frames 2
        let stream = annexb(&[
            &sps, PPS, other_pps, IDR, P_SLICE, // both PPS ids
            &sps, PPS, other_pps, IDR, // the same sets again
            &changed, PPS, IDR, // a new SPS
        ]);
        let frames = parse(H264Parser::new(), stream);
        let configs: Vec<bool> =
            frames.iter().map(|frame| frame.config.is_some()).collect();
        assert_eq!(configs, [true, false, false, true]);
        let record = &frames[0].config.as_ref().unwrap().record;
        assert_eq!(record[5] & 0x1F, 1, "one SPS");
        let pps_count = record[6 + 2 + sps.len()];
        assert_eq!(pps_count, 2, "both PPS ids");
    }

    #[test]
    fn escaped_captions_are_unescaped() {
        let mut payload = vec![0xB5, 0x00, 0x31];
        payload.extend_from_slice(b"GA94");
        // Two triplets whose bytes run 00 00 01, which the NAL must escape.
        payload
            .extend_from_slice(&[0x03, 0x42, 0xFF, 0xFC, 0x00, 0x00, 0x01, 0x02, 0x03]);
        let captions = sei(4, &payload);
        assert!(
            captions.windows(4).any(|w| w == [0, 0, 3, 1]),
            "the SEI is escaped"
        );
        let stream = annexb(&[&captions, IDR]);
        let frames = parse(H264Parser::new().extract(Extract::CAPTIONS), stream);
        let cc = frames[0].meta.get::<CaptionData>().unwrap();
        assert_eq!(&cc.cc_data[..], &[0xFC, 0x00, 0x00, 0x01, 0x02, 0x03]);
    }

    #[test]
    fn chunks_that_end_a_frame_emit_it_at_once() {
        let mut parser = H264Parser::new();
        let mut frames = Vec::new();
        parser.push(
            Chunk::new(annexb(&[&timed_sps(), PPS, IDR])).complete(),
            &mut frames,
        );
        assert_eq!(frames.len(), 1);
        parser.push(Chunk::new(annexb(&[P_SLICE])), &mut frames);
        assert_eq!(
            frames.len(),
            1,
            "without complete, the frame waits for the next"
        );
        parser.flush(&mut frames);
        assert_eq!(frames.len(), 2);
    }
}
