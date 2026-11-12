//! Tracks as hang renditions and entries of moq-mux's `mpegts` catalog
//! section, and back.

use bytes::{BufMut, Bytes, BytesMut};
use hang::catalog::{
    AAC, AV1, AudioCodec, AudioConfig, Container, H264 as HangH264, H265 as HangH265,
    VideoCodec, VideoConfig,
};
use lumen::codec::{
    Aac, AacConfig, AudioParams, Av1, Av1Config, AvcConfig, Codec, CodecParams, H264,
    H265, HevcConfig, Kind, Opaque, OpaqueConfig, OpaqueFormat, Scte35, VideoParams,
};
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::track::{TrackId, TrackInfo};
use moq_mux::container::ts;

/// The PIDs a track id can stand for.
const PIDS: std::ops::RangeInclusive<u32> = 0x0010..=0x1FFE;
/// Where track ids for renditions that name no PID start.
const FIRST_NAMED_ID: u32 = 0x2000;
/// The descriptor tag of an ISO 639 language.
const LANGUAGE: u8 = 0x0A;
/// SCTE-35's stream type.
const SCTE35: u8 = 0x86;

/// How a track goes out on MoQ.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Carriage {
    /// A video rendition, and the suffix of its track's name.
    Video(&'static str),
    /// An audio rendition.
    Audio(&'static str),
    /// A TS stream carried as it is, which only the `mpegts` section lists.
    Verbatim(ts::Verbatim),
}

impl Carriage {
    /// How `info` goes out; `None` for a track MoQ cannot carry.
    pub(crate) fn of(info: &TrackInfo) -> Option<Self> {
        Some(match &info.params {
            CodecParams::H264(_) => Self::Video("avc1"),
            CodecParams::H265(_) => Self::Video("hvc1"),
            CodecParams::Av1(_) => Self::Video("av01"),
            CodecParams::Aac(_) => Self::Audio("aac"),
            CodecParams::Scte35(_) => {
                Self::Verbatim(ts::Verbatim::new(SCTE35, ts::Framing::Section))
            }
            CodecParams::Opaque(Some(OpaqueConfig {
                format: OpaqueFormat::Ts { stream_type, .. },
                ..
            })) => Self::Verbatim(ts::Verbatim::new(*stream_type, ts::Framing::Pes)),
            _ => return None,
        })
    }

    /// The suffix of the track's name.
    pub(crate) fn suffix(&self) -> &'static str {
        match self {
            Self::Video(suffix) | Self::Audio(suffix) => suffix,
            Self::Verbatim(_) => "ts",
        }
    }
}

/// The video rendition a configured track describes.
pub(crate) fn video_config(params: &CodecParams) -> Option<VideoConfig> {
    let (codec, record, video) = match params {
        CodecParams::H264(Some(config)) => (
            VideoCodec::H264(avc_codec(&config.record)?),
            &config.record,
            &config.video,
        ),
        CodecParams::H265(Some(config)) => (
            VideoCodec::H265(hevc_codec(&config.record)?),
            &config.record,
            &config.video,
        ),
        CodecParams::Av1(Some(config)) => (
            VideoCodec::AV1(av1_codec(&config.record)?),
            &config.record,
            &config.video,
        ),
        _ => return None,
    };
    let mut rendition = VideoConfig::new(codec);
    rendition.description = Some(record.clone());
    rendition.coded_width = Some(video.width);
    rendition.coded_height = Some(video.height);
    rendition.framerate = video.frame_rate.map(FrameRate::as_f64);
    rendition.container = Container::Legacy;
    Some(rendition)
}

/// The audio rendition a configured track describes.
pub(crate) fn audio_config(params: &CodecParams) -> Option<AudioConfig> {
    let CodecParams::Aac(Some(config)) = params else {
        return None;
    };
    let profile = config.audio_specific_config.first()? >> 3;
    let mut rendition = AudioConfig::new(
        AAC { profile },
        config.audio.sample_rate,
        u32::from(config.audio.channels),
    );
    rendition.description = Some(config.audio_specific_config.clone());
    rendition.container = Container::Legacy;
    Some(rendition)
}

/// `avc1` from an avcC record: its profile, compatibility, and level.
fn avc_codec(record: &[u8]) -> Option<HangH264> {
    let &[1, profile, constraints, level, ..] = record else {
        return None;
    };
    Some(HangH264 {
        inline: false,
        profile,
        constraints,
        level,
    })
}

/// `hvc1` from an hvcC record's profile, tier, and level fields.
fn hevc_codec(record: &[u8]) -> Option<HangH265> {
    let header = record.get(..13).filter(|header| header[0] == 1)?;
    Some(HangH265 {
        in_band: false,
        profile_space: header[1] >> 6,
        tier_flag: header[1] & 0x20 != 0,
        profile_idc: header[1] & 0x1F,
        profile_compatibility_flags: header[2..6].try_into().ok()?,
        constraint_flags: header[6..12].try_into().ok()?,
        level_idc: header[12],
    })
}

/// `av01` from an av1C record. The record carries no color description, so
/// that keeps hang's defaults.
fn av1_codec(record: &[u8]) -> Option<AV1> {
    let &[0x81, profile_level, flags, ..] = record else {
        return None;
    };
    let bitdepth = match (flags & 0x40 != 0, flags & 0x20 != 0) {
        (true, true) => 12,
        (true, false) => 10,
        _ => 8,
    };
    Some(AV1 {
        profile: profile_level >> 5,
        level: profile_level & 0x1F,
        tier: if flags & 0x80 != 0 { 'H' } else { 'M' },
        bitdepth,
        mono_chrome: flags & 0x10 != 0,
        chroma_subsampling_x: flags & 0x08 != 0,
        chroma_subsampling_y: flags & 0x04 != 0,
        chroma_sample_position: flags & 0x03,
        ..AV1::default()
    })
}

/// The track's `mpegts` entry: its PID, when its id is one, its descriptors,
/// and its verbatim carriage. `None` for a track with no PID, which a
/// verbatim stream cannot do without.
pub(crate) fn mpegts_track(info: &TrackInfo, carriage: &Carriage) -> Option<ts::Track> {
    let pid = u16::try_from(info.id.0)
        .ok()
        .filter(|&pid| PIDS.contains(&u32::from(pid)))?;
    let mut track = ts::Track::new(pid);
    track.descriptors = match &info.params {
        CodecParams::Opaque(Some(OpaqueConfig {
            format: OpaqueFormat::Ts { descriptors, .. },
            ..
        })) => parse_descriptors(descriptors),
        _ => info
            .language
            .as_deref()
            .and_then(iso_639)
            .map(|code| ts::Descriptor {
                tag: LANGUAGE,
                data: Bytes::copy_from_slice(&[code[0], code[1], code[2], 0]),
            })
            .into_iter()
            .collect(),
    };
    if let Carriage::Verbatim(verbatim) = carriage {
        track.verbatim = Some(verbatim.clone());
    }
    Some(track)
}

/// A rendition of an incoming catalog, as a track of the broadcast it feeds.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Incoming {
    /// The MoQ track's name.
    pub(crate) name: String,
    pub(crate) info: TrackInfo,
    /// How its frames are built.
    pub(crate) shape: Shape,
    /// Its container, and how that container frames it.
    pub(crate) container: Container,
    pub(crate) kind: moq_mux::container::Kind,
    /// How a video rendition reorders its frames.
    pub(crate) reordering: Option<Reordering>,
}

/// How a video rendition reorders its frames, which decode times are
/// rebuilt from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reordering {
    /// How many frames can precede a frame in decode order and follow it in
    /// presentation order: as its SPS declares, or else as many as its
    /// catalog `jitter` spans.
    pub(crate) depth: Option<usize>,
    pub(crate) frame_rate: Option<FrameRate>,
}

/// How a track's MoQ frames become frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Shape {
    /// H.264 or H.265 NAL units behind lengths of this many bytes, as with
    /// an avcC or hvcC description, or in Annex B, as `avc3` and `hev1`
    /// streams carry them.
    Nal { length: Option<usize> },
    /// The payload as it is.
    Bytes,
}

/// The renditions of `catalog` as tracks, in the catalog's order: video,
/// audio, then the verbatim streams of its `mpegts` section.
pub(crate) fn incoming(catalog: &hang::Catalog<ts::Ext>) -> Vec<Incoming> {
    let mpegts = &catalog.ext.mpegts.tracks;
    let video = catalog
        .video
        .renditions
        .iter()
        .filter_map(|(name, config)| video_track(name, config, mpegts.get(name)));
    let audio = catalog
        .audio
        .renditions
        .iter()
        .filter_map(|(name, config)| audio_track(name, config, mpegts.get(name)));
    let verbatim = mpegts
        .iter()
        .filter_map(|(name, track)| verbatim_track(name, track));
    video.chain(audio).chain(verbatim).collect()
}

fn video_track(
    name: &str,
    config: &VideoConfig,
    mpegts: Option<&ts::Track>,
) -> Option<Incoming> {
    let frame_rate = config.framerate.and_then(FrameRate::from_f64);
    let video = |record: &[u8], codec: Nal| VideoParams {
        width: config
            .coded_width
            .unwrap_or_else(|| sps_size(record, codec).0),
        height: config
            .coded_height
            .unwrap_or_else(|| sps_size(record, codec).1),
        frame_rate,
    };
    let (params, shape) = match (&config.codec, &config.description) {
        (VideoCodec::H264(_), Some(record)) => (
            H264::params(Some(AvcConfig {
                record: record.clone(),
                video: video(record, Nal::H264),
            })),
            Shape::Nal {
                length: Some(length_size(record.get(4)?)),
            },
        ),
        (VideoCodec::H265(_), Some(record)) => (
            H265::params(Some(HevcConfig {
                record: record.clone(),
                video: video(record, Nal::H265),
            })),
            Shape::Nal {
                length: Some(length_size(record.get(21)?)),
            },
        ),
        (VideoCodec::H264(_), None) => (H264::params(None), Shape::Nal { length: None }),
        (VideoCodec::H265(_), None) => (H265::params(None), Shape::Nal { length: None }),
        (VideoCodec::AV1(_), Some(record)) => (
            Av1::params(Some(Av1Config {
                record: record.clone(),
                video: video(record, Nal::None),
            })),
            Shape::Bytes,
        ),
        (VideoCodec::AV1(_), None) => (Av1::params(None), Shape::Bytes),
        (codec, _) => (opaque(Kind::Video, codec.to_string()), Shape::Bytes),
    };
    // The jitter is the publisher's largest reorder delay, by moq-mux's
    // convention.
    let spanned = || {
        let jitter = i64::try_from(config.jitter?.as_micros()).ok()?;
        usize::try_from(frame_rate?.frame_at(Timestamp::new(jitter, Timescale::MICROS)))
            .ok()
    };
    let reordering = Reordering {
        depth: declared_depth(&params).or_else(spanned),
        frame_rate,
    };
    Some(Incoming {
        name: name.to_string(),
        info: track_info(name, params, mpegts),
        shape,
        container: config.container.clone(),
        kind: moq_mux::container::Kind::Video,
        reordering: Some(reordering),
    })
}

fn audio_track(
    name: &str,
    config: &AudioConfig,
    mpegts: Option<&ts::Track>,
) -> Option<Incoming> {
    let params = match &config.codec {
        AudioCodec::AAC(aac) => {
            let audio_specific_config = match &config.description {
                Some(description) => description.clone(),
                None => audio_specific_config(aac.profile, config)?,
            };
            Aac::params(Some(AacConfig {
                audio_specific_config,
                audio: AudioParams {
                    sample_rate: config.sample_rate,
                    channels: u8::try_from(config.channel_count).unwrap_or(u8::MAX),
                    frame_samples: Some(1_024),
                },
            }))
        }
        codec => opaque(Kind::Audio, codec.to_string()),
    };
    Some(Incoming {
        name: name.to_string(),
        info: track_info(name, params, mpegts),
        shape: Shape::Bytes,
        container: config.container.clone(),
        kind: moq_mux::container::Kind::Audio,
        reordering: None,
    })
}

fn verbatim_track(name: &str, track: &ts::Track) -> Option<Incoming> {
    let verbatim = track.verbatim.as_ref()?;
    let descriptors = descriptor_loop(&track.descriptors);
    let params =
        if verbatim.stream_type == SCTE35 && verbatim.framing == ts::Framing::Section {
            Scte35::params(Some(()))
        } else {
            Opaque::params(Some(OpaqueConfig {
                kind: bdtss::framing::stream_kind(verbatim.stream_type, &descriptors),
                format: OpaqueFormat::Ts {
                    stream_type: verbatim.stream_type,
                    descriptors,
                },
            }))
        };
    Some(Incoming {
        name: name.to_string(),
        info: track_info(name, params, Some(track)),
        shape: Shape::Bytes,
        container: Container::Legacy,
        kind: moq_mux::container::Kind::Data,
        reordering: None,
    })
}

/// A track carried verbatim without a TS identity: a codec string.
fn opaque(kind: Kind, codec: String) -> CodecParams {
    Opaque::params(Some(OpaqueConfig {
        kind,
        format: OpaqueFormat::Codec(codec),
    }))
}

/// A track named `name`, its id the PID its `mpegts` entry gives it, if it
/// gives one, and its language the one its descriptors name.
fn track_info(name: &str, params: CodecParams, mpegts: Option<&ts::Track>) -> TrackInfo {
    TrackInfo {
        id: track_id(name, mpegts),
        params,
        timescale: Timescale::MICROS,
        parent: None,
        language: mpegts.and_then(|track| language(&track.descriptors)),
    }
}

/// Whether a track id is a PID, rather than one derived from a name.
pub(crate) fn is_pid(id: TrackId) -> bool {
    PIDS.contains(&id.0)
}

/// The PID the rendition's `mpegts` entry names, or else a stable id derived
/// from its name, above every PID.
pub(crate) fn track_id(name: &str, mpegts: Option<&ts::Track>) -> TrackId {
    match mpegts
        .map(|track| u32::from(track.pid))
        .filter(|pid| PIDS.contains(pid))
    {
        Some(pid) => TrackId(pid),
        None => {
            // FNV-1a.
            let hash = name.bytes().fold(0x811C_9DC5u32, |hash, byte| {
                (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)
            });
            TrackId(FIRST_NAMED_ID + hash % (u32::MAX - FIRST_NAMED_ID))
        }
    }
}

/// An `AudioSpecificConfig` for AAC of `profile` at the rendition's rate and
/// channel count; `None` for a rate or layout it cannot index.
fn audio_specific_config(profile: u8, config: &AudioConfig) -> Option<Bytes> {
    let index = cleave::aac::SAMPLE_RATES
        .iter()
        .position(|&rate| rate == config.sample_rate && rate != 0)? as u8;
    let channels = u8::try_from(config.channel_count)
        .ok()
        .filter(|&n| (1..=6).contains(&n) || n == 8)?;
    let layout = if channels == 8 { 7 } else { channels };
    Some(Bytes::copy_from_slice(&[
        (profile << 3) | (index >> 1),
        ((index & 1) << 7) | (layout << 3),
    ]))
}

/// The NAL-based codecs, for what their SPS declares.
#[derive(Clone, Copy)]
pub(crate) enum Nal {
    H264,
    H265,
    None,
}

/// What a video track takes from an SPS.
struct Sps {
    width: u32,
    height: u32,
    /// Its reorder depth, if it declares one.
    depth: Option<u32>,
}

impl Nal {
    /// What `nal` declares, if it is an SPS that parses.
    fn sps(self, nal: &[u8]) -> Option<Sps> {
        let header = *nal.first()?;
        match self {
            Self::H264 if cleave::h264::nal_type(header) == cleave::h264::NAL_SPS => {
                let sps = cleave::h264::Sps::parse(nal)?;
                Some(Sps {
                    width: sps.width,
                    height: sps.height,
                    depth: sps.max_num_reorder_frames,
                })
            }
            Self::H265 if cleave::h265::nal_type(header) == cleave::h265::NAL_SPS => {
                let sps = cleave::h265::Sps::parse(nal)?;
                Some(Sps {
                    width: sps.width,
                    height: sps.height,
                    depth: sps.max_num_reorder_pics,
                })
            }
            _ => None,
        }
    }

    /// What the first SPS of a configuration record declares.
    fn record_sps(self, record: &[u8]) -> Option<Sps> {
        let sets = match self {
            Self::H264 => cleave::config::avc_parameter_sets(record)?,
            Self::H265 => cleave::config::hevc_parameter_sets(record)?,
            Self::None => return None,
        };
        sets.into_iter().find_map(|nal| self.sps(nal))
    }

    /// The reorder depth the first SPS among an access unit's NAL units
    /// declares.
    pub(crate) fn in_band_depth(self, units: &[Bytes]) -> Option<usize> {
        let depth = units.iter().find_map(|unit| self.sps(unit))?.depth?;
        usize::try_from(depth).ok()
    }
}

/// The picture size the first SPS of a record declares, or zeros.
fn sps_size(record: &[u8], codec: Nal) -> (u32, u32) {
    codec
        .record_sps(record)
        .map_or((0, 0), |sps| (sps.width, sps.height))
}

/// The reorder depth a track's configuration declares: its first SPS's, or
/// none for AV1, whose temporal units come in presentation order.
pub(crate) fn declared_depth(params: &CodecParams) -> Option<usize> {
    let depth = match params {
        CodecParams::H264(Some(config)) => Nal::H264.record_sps(&config.record)?.depth?,
        CodecParams::H265(Some(config)) => Nal::H265.record_sps(&config.record)?.depth?,
        CodecParams::Av1(_) => 0,
        _ => return None,
    };
    usize::try_from(depth).ok()
}

/// The NAL unit length a record's `lengthSizeMinusOne` byte declares.
fn length_size(byte: &u8) -> usize {
    usize::from(byte & 0x03) + 1
}

/// A descriptor loop as the `mpegts` section's descriptors.
fn parse_descriptors(mut data: &[u8]) -> Vec<ts::Descriptor> {
    let mut descriptors = Vec::new();
    while let [tag, length, rest @ ..] = data {
        let Some((body, next)) = rest.split_at_checked(usize::from(*length)) else {
            break;
        };
        descriptors.push(ts::Descriptor {
            tag: *tag,
            data: Bytes::copy_from_slice(body),
        });
        data = next;
    }
    descriptors
}

/// The `mpegts` section's descriptors as a descriptor loop.
fn descriptor_loop(descriptors: &[ts::Descriptor]) -> Bytes {
    let mut data = BytesMut::new();
    for descriptor in descriptors {
        let Ok(length) = u8::try_from(descriptor.data.len()) else {
            continue;
        };
        data.put_u8(descriptor.tag);
        data.put_u8(length);
        data.put_slice(&descriptor.data);
    }
    data.freeze()
}

/// The language the first ISO 639 descriptor names, lowercase.
fn language(descriptors: &[ts::Descriptor]) -> Option<String> {
    let descriptor = descriptors.iter().find(|d| d.tag == LANGUAGE)?;
    let code = descriptor.data.first_chunk::<3>()?;
    code.iter().all(u8::is_ascii_alphabetic).then(|| {
        code.iter()
            .map(|byte| char::from(byte.to_ascii_lowercase()))
            .collect()
    })
}

/// An ISO 639-2 code: three ASCII letters.
fn iso_639(language: &str) -> Option<[u8; 3]> {
    let code: [u8; 3] = language.as_bytes().try_into().ok()?;
    code.iter()
        .all(u8::is_ascii_alphabetic)
        .then(|| code.map(|byte| byte.to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn aac(channels: u8) -> CodecParams {
        Aac::params(Some(AacConfig {
            audio_specific_config: Bytes::from_static(&[0x11, 0x90]),
            audio: AudioParams {
                sample_rate: 48_000,
                channels,
                frame_samples: Some(1_024),
            },
        }))
    }

    #[test]
    fn records_name_their_codecs() {
        let avc = avc_codec(&[1, 0x64, 0x00, 0x28, 0xFF, 0xE1]).unwrap();
        assert_eq!(VideoCodec::H264(avc).to_string(), "avc1.640028");
        let hevc =
            hevc_codec(&[1, 0x01, 0x60, 0, 0, 0, 0x90, 0, 0, 0, 0, 0, 93, 0xF0, 0])
                .unwrap();
        assert_eq!(VideoCodec::H265(hevc).to_string(), "hvc1.1.6.L93.90");
        let av1 = av1_codec(&[0x81, 0x08, 0x0C, 0x00]).unwrap();
        assert!(
            VideoCodec::AV1(av1)
                .to_string()
                .starts_with("av01.0.08M.08")
        );
        assert_eq!(avc_codec(&[2, 0x64, 0, 0x28]), None);
        let audio = audio_config(&aac(2)).unwrap();
        assert_eq!(audio.codec.to_string(), "mp4a.40.2");
        assert_eq!((audio.sample_rate, audio.channel_count), (48_000, 2));
    }

    #[test]
    fn tracks_with_pid_ids_carry_their_pid_and_language() {
        let info = TrackInfo::new::<Aac>(TrackId(0x101), aac2(), Timescale::MPEG)
            .with_language("eng");
        let track = mpegts_track(&info, &Carriage::of(&info).unwrap()).unwrap();
        assert_eq!(track.pid, 0x101);
        assert_eq!(language(&track.descriptors).as_deref(), Some("eng"));
        assert!(track.verbatim.is_none());
        let named = TrackInfo {
            id: TrackId(70_000),
            ..info
        };
        assert_eq!(mpegts_track(&named, &Carriage::Audio("aac")), None);
    }

    fn aac2() -> AacConfig {
        match aac(2) {
            CodecParams::Aac(Some(config)) => config,
            _ => unreachable!(),
        }
    }

    #[test]
    fn ids_come_from_pids_or_from_names() {
        let track = ts::Track::new(0x100);
        assert_eq!(track_id("0.avc1", Some(&track)), TrackId(0x100));
        let named = track_id("0.avc1", None);
        assert!(named.0 >= FIRST_NAMED_ID);
        assert_eq!(named, track_id("0.avc1", None), "stable");
        assert_ne!(named, track_id("1.aac", None));
    }

    #[test]
    fn descriptors_round_trip_through_the_section() {
        let loop_ = Bytes::from_static(&[
            0x05, 0x04, b'A', b'C', b'-', b'3', 0x0A, 0x04, b'p', b'o', b'r', 0,
        ]);
        let parsed = parse_descriptors(&loop_);
        assert_eq!(parsed.len(), 2);
        assert_eq!(descriptor_loop(&parsed), loop_);
        assert_eq!(language(&parsed).as_deref(), Some("por"));
    }

    #[test]
    fn audio_specific_configs_are_built_when_missing() {
        let config = AudioConfig::new(AAC { profile: 2 }, 48_000, 2);
        assert_eq!(audio_specific_config(2, &config).unwrap()[..], [0x11, 0x90]);
        let odd = AudioConfig::new(AAC { profile: 2 }, 47_000, 2);
        assert_eq!(audio_specific_config(2, &odd), None);
    }
}
