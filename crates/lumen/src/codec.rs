//! Codec markers, their configurations, and the dynamic views over them.
//!
//! A codec is an uninhabited marker type implementing [`Codec`]. It ties a
//! media [`Kind`], a payload representation, and a configuration type
//! together, so `Frame<H264>` and `Frame<Aac>` are different types.
//!
//! The dynamic side, [`CodecParams`] in track descriptions and [`AnyFrame`]
//! in a multiplexed event stream, is generated from the same list, so the
//! typed and dynamic views cannot drift apart. [`ParamsVisitor`] and
//! [`FrameVisitor`] bridge back from dynamic to typed code with static
//! dispatch.
//!
//! The list is closed: H.264, H.265, and AV1 video, AAC audio, SCTE-35 cues,
//! and [`Opaque`] for any stream carried verbatim without being understood,
//! such as AC-3 audio or KLV data.

use std::fmt;
use std::sync::OnceLock;

use bytes::{BufMut, Bytes, BytesMut};

use crate::frame::{Frame, FrameFlags};
use crate::meta::Metadata;
use crate::time::{FrameRate, Timescale, Timestamp};

/// The broad category of a track.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Kind {
    /// Pictures.
    Video,
    /// Sound.
    Audio,
    /// Timed text: captions and subtitles.
    Text,
    /// Timed metadata and opaque payloads.
    Data,
}

/// A [`Kind`] lifted to the type level.
pub trait MediaKind: Send + Sync + 'static {
    /// The value-level kind.
    const KIND: Kind;
}

/// Type-level kinds. They are uninhabited and exist only as type parameters.
pub mod kind {
    use super::{Kind, MediaKind};

    /// Type-level [`Kind::Video`].
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum Video {}
    /// Type-level [`Kind::Audio`].
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum Audio {}
    /// Type-level [`Kind::Text`].
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum Text {}
    /// Type-level [`Kind::Data`].
    #[derive(Debug)]
    #[non_exhaustive]
    pub enum Data {}

    impl MediaKind for Video {
        const KIND: Kind = Kind::Video;
    }
    impl MediaKind for Audio {
        const KIND: Kind = Kind::Audio;
    }
    impl MediaKind for Text {
        const KIND: Kind = Kind::Text;
    }
    impl MediaKind for Data {
        const KIND: Kind = Kind::Data;
    }
}

/// A codec's decoder configuration.
pub trait CodecConfig: Clone + PartialEq + Send + Sync + fmt::Debug + 'static {
    /// The track kind, for codecs whose kind depends on the stream
    /// ([`Opaque`]).
    fn kind(&self) -> Option<Kind> {
        None
    }

    /// Picture properties, for video codecs.
    fn video(&self) -> Option<&VideoParams> {
        None
    }

    /// Sound properties, for audio codecs.
    fn audio(&self) -> Option<&AudioParams> {
        None
    }
}

impl CodecConfig for () {}

/// A codec: the static description of what a track's frames contain.
pub trait Codec: Send + Sync + Sized + 'static {
    /// The track kind this codec belongs to.
    type Kind: MediaKind;
    /// How one frame's payload is represented.
    type Payload: Clone + Send + Sync + fmt::Debug + 'static;
    /// Decoder configuration, carried by track descriptions and in-band on
    /// changes.
    type Config: CodecConfig;
    /// A stable, human-readable name.
    const NAME: &'static str;

    /// This codec's configuration, if `params` describes this codec and the
    /// configuration is known.
    fn config(params: &CodecParams) -> Option<&Self::Config>;
    /// Whether `params` describes this codec, configured or not.
    fn is(params: &CodecParams) -> bool;
    /// The dynamic form; `None` while the configuration is unknown, as for a
    /// stream a PMT declares before its first parameter sets arrive.
    fn params(config: Option<Self::Config>) -> CodecParams;
    /// Erases a typed frame.
    fn into_any(frame: Frame<Self>) -> AnyFrame;
    /// Recovers a typed frame, handing it back unchanged when it belongs to
    /// another codec.
    #[allow(
        clippy::result_large_err,
        reason = "the frame comes back by value so it can be routed elsewhere without an allocation"
    )]
    fn try_from_any(frame: AnyFrame) -> Result<Frame<Self>, AnyFrame>;
    /// The typed frame, if `frame` belongs to this codec.
    fn from_any_mut(frame: &mut AnyFrame) -> Option<&mut Frame<Self>>;
}

/// Any video codec.
pub trait VideoCodec: Codec<Kind = kind::Video> {}
impl<C: Codec<Kind = kind::Video>> VideoCodec for C {}

/// Any audio codec.
pub trait AudioCodec: Codec<Kind = kind::Audio> {}
impl<C: Codec<Kind = kind::Audio>> AudioCodec for C {}

/// Generic code over a [`CodecParams`] value, dispatched statically per codec.
pub trait ParamsVisitor {
    /// The visit result.
    type Output;
    /// Called with the typed configuration of the visited codec, if known.
    fn visit<C: Codec>(self, config: Option<&C::Config>) -> Self::Output;
}

/// Generic code over an [`AnyFrame`] value, dispatched statically per codec.
pub trait FrameVisitor {
    /// The visit result.
    type Output;
    /// Called with the typed frame.
    fn visit<C: Codec>(self, frame: Frame<C>) -> Self::Output;
}

macro_rules! codecs {
    ($( $(#[$meta:meta])* $name:ident: $kind:ident, $payload:ty, $config:ty; )+) => {
        $(
            $(#[$meta])*
            #[derive(Debug)]
            #[non_exhaustive]
            pub enum $name {}

            impl Codec for $name {
                type Kind = kind::$kind;
                type Payload = $payload;
                type Config = $config;
                const NAME: &'static str = stringify!($name);

                fn config(params: &CodecParams) -> Option<&Self::Config> {
                    match params {
                        CodecParams::$name(config) => config.as_ref(),
                        #[allow(unreachable_patterns)]
                        _ => None,
                    }
                }

                fn is(params: &CodecParams) -> bool {
                    matches!(params, CodecParams::$name(_))
                }

                fn params(config: Option<Self::Config>) -> CodecParams {
                    CodecParams::$name(config)
                }

                fn into_any(frame: Frame<Self>) -> AnyFrame {
                    AnyFrame::$name(frame)
                }

                #[allow(
                    clippy::result_large_err,
                    reason = "the frame comes back by value so it can be routed elsewhere"
                )]
                fn try_from_any(frame: AnyFrame) -> Result<Frame<Self>, AnyFrame> {
                    match frame {
                        AnyFrame::$name(frame) => Ok(frame),
                        #[allow(unreachable_patterns)]
                        other => Err(other),
                    }
                }

                fn from_any_mut(frame: &mut AnyFrame) -> Option<&mut Frame<Self>> {
                    match frame {
                        AnyFrame::$name(frame) => Some(frame),
                        #[allow(unreachable_patterns)]
                        _ => None,
                    }
                }
            }
        )+

        /// A track's codec, with its configuration once known.
        #[derive(Clone, PartialEq, Debug)]
        #[non_exhaustive]
        pub enum CodecParams {
            $( $(#[$meta])* $name(Option<$config>), )+
        }

        impl CodecParams {
            /// The track kind.
            pub fn kind(&self) -> Kind {
                match self {
                    $( Self::$name(config) => config
                        .as_ref()
                        .and_then(CodecConfig::kind)
                        .unwrap_or(<kind::$kind as MediaKind>::KIND), )+
                }
            }

            /// The codec name.
            pub fn name(&self) -> &'static str {
                match self {
                    $( Self::$name(_) => stringify!($name), )+
                }
            }

            /// Whether the configuration is known yet.
            pub fn is_configured(&self) -> bool {
                match self {
                    $( Self::$name(config) => config.is_some(), )+
                }
            }

            /// Picture properties, for configured video.
            pub fn video(&self) -> Option<&VideoParams> {
                match self {
                    $( Self::$name(config) => config.as_ref().and_then(CodecConfig::video), )+
                }
            }

            /// Sound properties, for configured audio.
            pub fn audio(&self) -> Option<&AudioParams> {
                match self {
                    $( Self::$name(config) => config.as_ref().and_then(CodecConfig::audio), )+
                }
            }

            /// Runs `visitor` with the typed configuration.
            pub fn visit<V: ParamsVisitor>(&self, visitor: V) -> V::Output {
                match self {
                    $( Self::$name(config) => visitor.visit::<$name>(config.as_ref()), )+
                }
            }
        }

        /// A frame of any codec.
        #[derive(Clone, Debug)]
        #[non_exhaustive]
        pub enum AnyFrame {
            $( $(#[$meta])* $name(Frame<$name>), )+
        }

        impl AnyFrame {
            /// Runs `visitor` with the typed frame.
            pub fn visit<V: FrameVisitor>(self, visitor: V) -> V::Output {
                match self {
                    $( Self::$name(frame) => visitor.visit::<$name>(frame), )+
                }
            }

            /// The codec name.
            pub fn codec(&self) -> &'static str {
                match self {
                    $( Self::$name(_) => stringify!($name), )+
                }
            }

            /// The presentation timestamp.
            pub fn pts(&self) -> Timestamp {
                match self {
                    $( Self::$name(frame) => frame.pts, )+
                }
            }

            /// The decode timestamp, defaulting to the presentation timestamp.
            pub fn dts(&self) -> Timestamp {
                match self {
                    $( Self::$name(frame) => frame.dts(), )+
                }
            }

            /// The configuration the frame carries, as track parameters.
            pub fn config_params(&self) -> Option<CodecParams> {
                match self {
                    $( Self::$name(frame) => frame
                        .config
                        .as_ref()
                        .map(|config| CodecParams::$name(Some((**config).clone()))), )+
                }
            }

            /// The frame's flags.
            pub fn flags(&self) -> FrameFlags {
                match self {
                    $( Self::$name(frame) => frame.flags, )+
                }
            }

            /// Whether the frame is a sync point.
            pub fn is_key(&self) -> bool {
                self.flags().contains(FrameFlags::KEY)
            }

            /// The frame's flags, for codec-agnostic stages that set them.
            pub fn flags_mut(&mut self) -> &mut FrameFlags {
                match self {
                    $( Self::$name(frame) => &mut frame.flags, )+
                }
            }

            /// The presentation and decode timestamps, for retiming.
            pub fn times_mut(&mut self) -> (&mut Timestamp, &mut Option<Timestamp>) {
                match self {
                    $( Self::$name(frame) => (&mut frame.pts, &mut frame.dts), )+
                }
            }

            /// The frame's metadata.
            pub fn meta(&self) -> &Metadata {
                match self {
                    $( Self::$name(frame) => &frame.meta, )+
                }
            }

            /// The frame's metadata, for codec-agnostic stages that add to it.
            pub fn meta_mut(&mut self) -> &mut Metadata {
                match self {
                    $( Self::$name(frame) => &mut frame.meta, )+
                }
            }
        }
    };
}

codecs! {
    /// H.264 / AVC access units.
    H264: Video, NalUnits, AvcConfig;
    /// H.265 / HEVC access units.
    H265: Video, NalUnits, HevcConfig;
    /// AV1 temporal units in the low-overhead OBU format (`obu_size` set, no
    /// temporal delimiter), the form av1C, CMAF, and WebCodecs use.
    Av1: Video, Bytes, Av1Config;
    /// AAC raw access units, without ADTS headers.
    Aac: Audio, Bytes, AacConfig;
    /// SCTE-35 `splice_info_section`s.
    Scte35: Data, Bytes, ();
    /// A stream carried verbatim without being interpreted.
    Opaque: Data, Bytes, OpaqueConfig;
}

/// One access unit of a NAL-based codec: its NAL units, header included and
/// without start codes, in decode order.
///
/// The units are zero-copy slices. Wire forms are built once, on first use,
/// and shared by every consumer of the frame.
#[derive(Clone, Debug, Default)]
pub struct NalUnits {
    units: Vec<Bytes>,
    length_prefixed: OnceLock<Bytes>,
}

impl NalUnits {
    /// An access unit made of `units`.
    pub fn new(units: Vec<Bytes>) -> Self {
        Self {
            units,
            length_prefixed: OnceLock::new(),
        }
    }

    /// The NAL units.
    pub fn units(&self) -> &[Bytes] {
        &self.units
    }

    /// The AVCC/HVCC form that MoQ, CMAF, and WebCodecs carry: each unit
    /// prefixed by its 4-byte big-endian length.
    pub fn length_prefixed(&self) -> &Bytes {
        self.length_prefixed
            .get_or_init(|| length_prefix(&self.units))
    }
}

#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(units = units.len()))
)]
fn length_prefix(units: &[Bytes]) -> Bytes {
    let len = units.iter().map(|unit| unit.len() + 4).sum();
    let mut out = BytesMut::with_capacity(len);
    for unit in units {
        // A NAL unit never approaches 4 GiB: the AVCC length field is 32 bits.
        out.put_u32(unit.len() as u32);
        out.put_slice(unit);
    }
    out.freeze()
}

/// Picture properties every video codec reports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct VideoParams {
    /// Luma width.
    pub width: u32,
    /// Luma height.
    pub height: u32,
    /// The nominal frame rate, exact (30000/1001 for 29.97); `None` when the
    /// stream does not signal one.
    pub frame_rate: Option<FrameRate>,
}

/// Sound properties every audio codec reports.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AudioParams {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Channel count.
    pub channels: u8,
    /// Samples per channel in each frame, when every frame has the same
    /// number: 1024 for AAC-LC, 960 for some broadcast profiles.
    pub frame_samples: Option<u32>,
}

impl AudioParams {
    /// How long `samples` samples per channel last, in `scale`, rounded to
    /// the nearest tick; `None` for a zero sample rate.
    ///
    /// Durations come from sample counts rather than from adding up rounded
    /// frame lengths: 1024 samples at 44.1 kHz last 2089.8 ticks of 90 kHz.
    pub fn sample_time(&self, samples: i64, scale: Timescale) -> Option<Timestamp> {
        Some(Timestamp::new(samples, Timescale::new(self.sample_rate)?).rescale(scale))
    }

    /// When frame `n` of a run starting at zero is presented, in `scale`;
    /// `None` without a constant frame length.
    pub fn frame_time(&self, n: i64, scale: Timescale) -> Option<Timestamp> {
        let samples = n.checked_mul(i64::from(self.frame_samples?))?;
        self.sample_time(samples, scale)
    }
}

/// H.264 decoder configuration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AvcConfig {
    /// The `AVCDecoderConfigurationRecord` (avcC).
    pub record: Bytes,
    /// Picture properties from the SPS.
    pub video: VideoParams,
}

impl CodecConfig for AvcConfig {
    fn video(&self) -> Option<&VideoParams> {
        Some(&self.video)
    }
}

/// H.265 decoder configuration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct HevcConfig {
    /// The `HEVCDecoderConfigurationRecord` (hvcC).
    pub record: Bytes,
    /// Picture properties from the SPS.
    pub video: VideoParams,
}

impl CodecConfig for HevcConfig {
    fn video(&self) -> Option<&VideoParams> {
        Some(&self.video)
    }
}

/// AV1 decoder configuration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Av1Config {
    /// The `AV1CodecConfigurationRecord` (av1C), sequence header included.
    pub record: Bytes,
    /// Picture properties from the sequence header.
    pub video: VideoParams,
}

impl CodecConfig for Av1Config {
    fn video(&self) -> Option<&VideoParams> {
        Some(&self.video)
    }
}

/// AAC decoder configuration.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AacConfig {
    /// The `AudioSpecificConfig`.
    pub audio_specific_config: Bytes,
    /// Sound properties.
    pub audio: AudioParams,
}

impl CodecConfig for AacConfig {
    fn audio(&self) -> Option<&AudioParams> {
        Some(&self.audio)
    }
}

/// What an [`Opaque`] stream is, as far as the pipeline knows.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct OpaqueConfig {
    /// The track kind, so outputs can still place it: AC-3 is audio.
    pub kind: Kind,
    /// Enough to write the stream back out.
    pub format: OpaqueFormat,
}

impl CodecConfig for OpaqueConfig {
    fn kind(&self) -> Option<Kind> {
        Some(self.kind)
    }
}

/// The identity of an [`Opaque`] stream in the format it arrived in.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum OpaqueFormat {
    /// An MPEG-TS elementary stream: its PMT stream type and ES descriptors,
    /// so a TS output can reproduce the PMT entry.
    Ts {
        /// The PMT `stream_type`.
        stream_type: u8,
        /// The ES-info descriptor loop, verbatim.
        descriptors: Bytes,
    },
    /// A codec string, as MoQ catalogs carry.
    Codec(String),
}
