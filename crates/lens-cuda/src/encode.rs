//! Encoding on NVENC.

use std::ffi::{CStr, c_void};
use std::marker::PhantomData;
use std::ptr;
use std::sync::Arc;

use bytes::Bytes;
use cleave::framing::{Chunk, H264Parser, H265Parser};
use lumen::codec::{Codec, CodecParams, H264, H265};
use lumen::frame::{Frame, FrameFlags};
use lumen::picture::{Picture, PictureFormat, PixelFormat};
use lumen::stage::{Emit, Stage};
use lumen::time::FrameRate;

use crate::device::{Context, Device};
use crate::memory::{Cuda, Dst, Src, copy, planes};
use crate::sys::cuda::CUdeviceptr;
use crate::sys::nvenc::{
    CodecConfig, GUID, NV_ENC_BUFFER_FORMAT_NV12, NV_ENC_CODEC_H264_GUID,
    NV_ENC_CODEC_HEVC_GUID, NV_ENC_CONFIG_VER, NV_ENC_CREATE_BITSTREAM_BUFFER,
    NV_ENC_CREATE_BITSTREAM_BUFFER_VER, NV_ENC_DEVICE_TYPE_CUDA,
    NV_ENC_ERR_NEED_MORE_INPUT, NV_ENC_INITIALIZE_PARAMS, NV_ENC_INITIALIZE_PARAMS_VER,
    NV_ENC_INPUT_IMAGE, NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR, NV_ENC_LOCK_BITSTREAM,
    NV_ENC_LOCK_BITSTREAM_VER, NV_ENC_MAP_INPUT_RESOURCE, NV_ENC_MAP_INPUT_RESOURCE_VER,
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
    NV_ENC_PARAMS_RC_CBR, NV_ENC_PIC_FLAG_EOS, NV_ENC_PIC_FLAG_FORCEIDR,
    NV_ENC_PIC_PARAMS, NV_ENC_PIC_PARAMS_VER, NV_ENC_PIC_STRUCT_FRAME,
    NV_ENC_PRESET_CONFIG, NV_ENC_PRESET_CONFIG_VER, NV_ENC_PRESET_P1_GUID,
    NV_ENC_PRESET_P4_GUID, NV_ENC_PRESET_P7_GUID, NV_ENC_RC_PARAMS_VER,
    NV_ENC_REGISTER_RESOURCE, NV_ENC_REGISTER_RESOURCE_VER, NV_ENC_SUCCESS,
    NV_ENC_TUNING_INFO_HIGH_QUALITY, NV_ENC_TUNING_INFO_LOW_LATENCY,
    NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY, NV_ENCODE_API_FUNCTION_LIST,
    NV_ENCODE_API_FUNCTION_LIST_VER, NVENCAPI_VERSION, NVENCSTATUS, Nvenc,
};
use crate::{Error, sealed};

/// The oldest NVENC API this crate speaks: 13.0, as the driver numbers it.
const API: u32 = 13 << 4;
/// `enableLookahead` in the rate control's bit fields.
const LOOKAHEAD: u32 = 1 << 5;

/// A codec NVENC encodes: H.264 and H.265.
pub trait Encodable: Codec + sealed::Sealed {}

impl Encodable for H264 {}
impl Encodable for H265 {}

/// How to encode.
#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub struct EncoderConfig {
    /// The average bitrate, in bits per second, which constant bitrate
    /// control holds to.
    pub bitrate: u32,
    /// Frames from one keyframe to the next: two seconds' worth when `None`.
    pub gop: Option<u32>,
    /// The pictures' rate, which rate control budgets by and the parameter
    /// sets state. When `None`, the encoder measures it from its first two
    /// pictures' presentation times, holding the first until the second
    /// comes.
    pub frame_rate: Option<FrameRate>,
    /// Speed against quality.
    pub preset: Preset,
    /// Latency against efficiency.
    pub latency: Latency,
}

impl EncoderConfig {
    /// `bitrate` bits per second at `frame_rate`, or at the rate the pictures
    /// come at when it is `None`, with a keyframe every two seconds, the
    /// balanced preset, and low latency.
    pub fn new(bitrate: u32, frame_rate: Option<FrameRate>) -> Self {
        Self {
            bitrate,
            gop: None,
            frame_rate,
            preset: Preset::default(),
            latency: Latency::default(),
        }
    }

    /// Frames from one keyframe to the next, at `rate`.
    fn gop_at(&self, rate: FrameRate) -> u32 {
        self.gop
            .unwrap_or_else(|| {
                let two_seconds =
                    (2 * u64::from(rate.num())).div_ceil(u64::from(rate.den()));
                u32::try_from(two_seconds).unwrap_or(u32::MAX)
            })
            .max(1)
    }
}

/// The rate assumed for a stream of a single picture, which gives no
/// interval to measure.
const ONE_PICTURE_RATE: FrameRate = FrameRate::FPS_30;

/// How much work NVENC puts into each picture: its presets P1, P4, and P7.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Preset {
    /// P1.
    Fastest,
    /// P4.
    #[default]
    Balanced,
    /// P7.
    Best,
}

/// What NVENC tunes for.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Latency {
    /// Quality.
    Normal,
    /// Low latency, for live streams.
    #[default]
    Low,
    /// The lowest latency, at some cost in quality.
    UltraLow,
}

/// What a codec is to NVENC, and how its frames come back.
#[derive(Clone, Copy, Debug)]
enum Kind {
    H264,
    H265,
}

impl Kind {
    fn of<C: Codec>() -> Option<Self> {
        match C::params(None) {
            CodecParams::H264(_) => Some(Self::H264),
            CodecParams::H265(_) => Some(Self::H265),
            _ => None,
        }
    }

    fn guid(self) -> GUID {
        match self {
            Self::H264 => NV_ENC_CODEC_H264_GUID,
            Self::H265 => NV_ENC_CODEC_HEVC_GUID,
        }
    }

    /// Sets a keyframe period of `gop` frames, and parameter sets on every
    /// keyframe, in band.
    fn configure(self, config: &mut CodecConfig, gop: u32) {
        let (period, flags, repeat, disable) = match self {
            Self::H264 => (
                CodecConfig::H264_IDR_PERIOD,
                CodecConfig::H264_FLAGS,
                CodecConfig::H264_REPEAT_SPSPPS,
                CodecConfig::H264_DISABLE_SPSPPS,
            ),
            Self::H265 => (
                CodecConfig::HEVC_IDR_PERIOD,
                CodecConfig::HEVC_FLAGS,
                CodecConfig::HEVC_REPEAT_SPSPPS,
                CodecConfig::HEVC_DISABLE_SPSPPS,
            ),
        };
        *config.word(period) = gop;
        *config.word(flags) = (*config.word(flags) | repeat) & !disable;
    }
}

/// The parser that turns NVENC's Annex B access units into frames.
enum Parser {
    H264(H264Parser),
    H265(H265Parser),
}

impl Parser {
    fn new(kind: Kind, rate: FrameRate) -> Self {
        match kind {
            Kind::H264 => Self::H264(H264Parser::new().with_frame_rate(rate)),
            Kind::H265 => Self::H265(H265Parser::new().with_frame_rate(rate)),
        }
    }

    fn push<C: Codec>(&mut self, chunk: Chunk, out: &mut Vec<Frame<C>>) {
        match self {
            Self::H264(parser) => {
                let mut frames = Vec::new();
                parser.push(chunk, &mut frames);
                out.extend(
                    frames
                        .into_iter()
                        .map(H264::into_any)
                        .filter_map(|frame| C::try_from_any(frame).ok()),
                );
            }
            Self::H265(parser) => {
                let mut frames = Vec::new();
                parser.push(chunk, &mut frames);
                out.extend(
                    frames
                        .into_iter()
                        .map(H265::into_any)
                        .filter_map(|frame| C::try_from_any(frame).ok()),
                );
            }
        }
    }
}

/// Encodes pictures in device memory on NVENC: NV12 into H.264 or H.265.
///
/// The session opens with the first picture, at its size, and again when
/// the size changes. Pictures are encoded in order, without B-frames, so
/// each comes out as its frame at once, decoded when it is presented. The
/// first frame is a keyframe, and every keyframe carries the parameter
/// sets in band, which also give the frames their configuration record.
/// Frames keep their pictures' presentation times and metadata, and a
/// picture flagged `DISCONTINUITY` starts a new keyframe.
///
/// A picture NVENC cannot encode is dropped, and logged.
pub struct Encoder<C: Encodable> {
    device: Device,
    config: EncoderConfig,
    kind: Kind,
    /// The pictures' rate, once known, and the parser that frames NVENC's
    /// output at it.
    framing: Option<(FrameRate, Parser)>,
    /// The first picture, held until the second gives the rate.
    held: Option<Picture<Cuda>>,
    session: Option<Session>,
    frames: Vec<Frame<C>>,
    _codec: PhantomData<fn(C)>,
}

impl<C: Encodable> Encoder<C> {
    /// An encoder of `C` frames on `device`. It opens NVENC with the first
    /// picture.
    ///
    /// # Errors
    ///
    /// The codec is not one NVENC encodes.
    pub fn new(device: &Device, config: EncoderConfig) -> Result<Self, Error> {
        let kind = Kind::of::<C>()
            .ok_or_else(|| Error::Unsupported(format!("{} on NVENC", C::NAME)))?;
        Ok(Self {
            device: device.clone(),
            config,
            kind,
            framing: config
                .frame_rate
                .map(|rate| (rate, Parser::new(kind, rate))),
            held: None,
            session: None,
            frames: Vec::new(),
            _codec: PhantomData,
        })
    }

    /// Settles on `rate`, the pictures' rate.
    fn frame_at(&mut self, rate: FrameRate) {
        log::debug!("NVENC encoding {} at {rate:?}", C::NAME);
        self.framing = Some((rate, Parser::new(self.kind, rate)));
    }

    fn encode(
        &mut self,
        picture: &Picture<Cuda>,
        rate: FrameRate,
    ) -> Result<Option<Bytes>, Error> {
        let format = picture.buffer.format();
        if format.pixels != PixelFormat::Nv12 {
            return Err(Error::Unsupported(format!(
                "NVENC input of {:?} pictures, rather than NV12",
                format.pixels
            )));
        }
        if self
            .session
            .as_ref()
            .is_none_or(|session| session.format != format)
        {
            self.session = None;
            self.session = Some(Session::open(
                &self.device,
                self.kind,
                &self.config,
                rate,
                format,
            )?);
        }
        let Some(session) = self.session.as_mut() else {
            return Ok(None);
        };
        let keyframe =
            session.encoded == 0 || picture.flags.contains(FrameFlags::DISCONTINUITY);
        session.encode(&self.device, picture, keyframe)
    }
}

impl<C: Encodable> Stage for Encoder<C> {
    type In = Picture<Cuda>;
    type Out = Frame<C>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "nvenc", level = "trace", skip_all)
    )]
    fn push(&mut self, picture: Picture<Cuda>, out: &mut impl Emit<Frame<C>>) {
        if self.framing.is_none() {
            let Some(first) = self.held.take() else {
                self.held = Some(picture);
                return;
            };
            let interval = picture.pts.since(first.pts);
            let rate = FrameRate::from_interval(interval, first.pts.scale()).unwrap_or_else(|| {
                log::warn!(
                    "pictures {interval} ticks apart give no frame rate; assuming {ONE_PICTURE_RATE:?}"
                );
                ONE_PICTURE_RATE
            });
            self.frame_at(rate);
            self.put(first, out);
        }
        self.put(picture, out);
    }

    fn flush(&mut self, out: &mut impl Emit<Frame<C>>) {
        if let Some(first) = self.held.take() {
            self.frame_at(ONE_PICTURE_RATE);
            self.put(first, out);
        }
        if let Some(session) = self.session.as_mut()
            && let Err(error) = session.finish(&self.device)
        {
            log::warn!("NVENC failed at the end of the stream: {error}");
        }
    }
}

impl<C: Encodable> Encoder<C> {
    /// Encodes a picture, once the rate is known.
    fn put(&mut self, picture: Picture<Cuda>, out: &mut impl Emit<Frame<C>>) {
        let Some((rate, _)) = self.framing else {
            return;
        };
        let bytes = match self.encode(&picture, rate) {
            Ok(Some(bytes)) => bytes,
            Ok(None) => return,
            Err(error) => {
                log::warn!("NVENC dropped a picture: {error}");
                return;
            }
        };
        let mut chunk = Chunk::new(bytes).with_pts(picture.pts).complete();
        if picture.flags.contains(FrameFlags::DISCONTINUITY) {
            chunk = chunk.with_flags(FrameFlags::DISCONTINUITY);
        }
        if let Some((_, parser)) = self.framing.as_mut() {
            parser.push(chunk, &mut self.frames);
        }
        for mut frame in self.frames.drain(..) {
            frame.meta = picture.meta.clone();
            out.emit(frame);
        }
    }
}

/// An open NVENC session, with its input and output buffers.
struct Session {
    api: Box<NV_ENCODE_API_FUNCTION_LIST>,
    encoder: *mut c_void,
    format: PictureFormat,
    /// The device buffer NVENC reads pictures from, and its registration.
    input: CUdeviceptr,
    pitch: usize,
    registered: *mut c_void,
    output: *mut c_void,
    encoded: u32,
    context: Arc<Context>,
}

/// Calls one of a session's functions, or fails if the driver left it out.
macro_rules! call {
    ($session:expr, $function:ident($($arg:expr),* $(,)?)) => {
        match $session.api.$function {
            // SAFETY: NVENC's own function, as its header declares it, on
            // this session's encoder, with structs that outlive the call.
            Some(function) => $session.status(stringify!($function), unsafe { function($($arg),*) }),
            None => Err(Error::Nvenc {
                call: stringify!($function),
                code: -1,
                message: "the driver does not provide it".into(),
            }),
        }
    };
}

impl Session {
    fn open(
        device: &Device,
        kind: Kind,
        config: &EncoderConfig,
        rate: FrameRate,
        format: PictureFormat,
    ) -> Result<Self, Error> {
        let gop = config.gop_at(rate);
        let nvenc = Nvenc::get()?;
        let mut version = 0_u32;
        // SAFETY: NVENC's own entry point, writing its version.
        let code = unsafe { (nvenc.NvEncodeAPIGetMaxSupportedVersion)(&raw mut version) };
        status_of("NvEncodeAPIGetMaxSupportedVersion", code, String::new)?;
        if version < API {
            return Err(Error::Unsupported(format!(
                "the driver's NVENC API {}.{}, older than this crate's 13.0",
                version >> 4,
                version & 0xf
            )));
        }
        let mut api = Box::<NV_ENCODE_API_FUNCTION_LIST>::default();
        api.version = NV_ENCODE_API_FUNCTION_LIST_VER;
        // SAFETY: NVENC fills the function list it was given the version of.
        let code = unsafe { (nvenc.NvEncodeAPICreateInstance)(&raw mut *api) };
        status_of("NvEncodeAPICreateInstance", code, String::new)?;

        let context = device.context().clone();
        let _bound = context.bind()?;
        let mut open = NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
            version: NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER,
            deviceType: NV_ENC_DEVICE_TYPE_CUDA,
            device: context.handle,
            apiVersion: NVENCAPI_VERSION,
            ..NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS::default()
        };
        let mut encoder: *mut c_void = ptr::null_mut();
        let opened = match api.nvEncOpenEncodeSessionEx {
            // SAFETY: NVENC's own function, with the struct above.
            Some(function) => unsafe { function(&raw mut open, &raw mut encoder) },
            None => -1,
        };
        status_of("nvEncOpenEncodeSessionEx", opened, String::new)?;
        // From here, dropping the session closes what it has opened.
        let mut session = Self {
            api,
            encoder,
            format,
            input: 0,
            pitch: 0,
            registered: ptr::null_mut(),
            output: ptr::null_mut(),
            encoded: 0,
            context: context.clone(),
        };

        let preset_guid = match config.preset {
            Preset::Fastest => NV_ENC_PRESET_P1_GUID,
            Preset::Balanced => NV_ENC_PRESET_P4_GUID,
            Preset::Best => NV_ENC_PRESET_P7_GUID,
        };
        let tuning = match config.latency {
            Latency::Normal => NV_ENC_TUNING_INFO_HIGH_QUALITY,
            Latency::Low => NV_ENC_TUNING_INFO_LOW_LATENCY,
            Latency::UltraLow => NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY,
        };
        let mut preset = Box::<NV_ENC_PRESET_CONFIG>::default();
        preset.version = NV_ENC_PRESET_CONFIG_VER;
        preset.presetCfg.version = NV_ENC_CONFIG_VER;
        call!(
            session,
            nvEncGetEncodePresetConfigEx(
                session.encoder,
                kind.guid(),
                preset_guid,
                tuning,
                &raw mut *preset
            )
        )?;
        let encode = &mut preset.presetCfg;
        encode.version = NV_ENC_CONFIG_VER;
        encode.gopLength = gop;
        // P-frames only: each picture comes out as it goes in.
        encode.frameIntervalP = 1;
        encode.rcParams.version = NV_ENC_RC_PARAMS_VER;
        encode.rcParams.rateControlMode = NV_ENC_PARAMS_RC_CBR;
        encode.rcParams.averageBitRate = config.bitrate;
        encode.rcParams.maxBitRate = config.bitrate;
        encode.rcParams.flags &= !LOOKAHEAD;
        kind.configure(&mut encode.encodeCodecConfig, gop);

        let (width, height) = (format.width, format.height);
        let mut init = NV_ENC_INITIALIZE_PARAMS {
            version: NV_ENC_INITIALIZE_PARAMS_VER,
            encodeGUID: kind.guid(),
            presetGUID: preset_guid,
            encodeWidth: width,
            encodeHeight: height,
            darWidth: width,
            darHeight: height,
            frameRateNum: rate.num(),
            frameRateDen: rate.den(),
            enablePTD: 1,
            encodeConfig: &raw mut *encode,
            maxEncodeWidth: width,
            maxEncodeHeight: height,
            tuningInfo: tuning,
            bufferFormat: NV_ENC_BUFFER_FORMAT_NV12,
            ..NV_ENC_INITIALIZE_PARAMS::default()
        };
        call!(
            session,
            nvEncInitializeEncoder(session.encoder, &raw mut init)
        )?;

        // The buffer NVENC reads from, laid out as pictures are.
        let [luma, chroma] = planes(format)?;
        let width_bytes = luma.row_bytes.max(chroma.row_bytes);
        let rows = chroma.first_row + chroma.rows;
        // SAFETY: the driver writes the allocation's address and pitch.
        let code = unsafe {
            (context.driver.cuMemAllocPitch)(
                &raw mut session.input,
                &raw mut session.pitch,
                width_bytes,
                rows,
                16,
            )
        };
        context.check("cuMemAllocPitch", code)?;
        let mut register = NV_ENC_REGISTER_RESOURCE {
            version: NV_ENC_REGISTER_RESOURCE_VER,
            resourceType: NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR,
            width,
            height,
            pitch: u32::try_from(session.pitch).unwrap_or(u32::MAX),
            resourceToRegister: session.input as *mut c_void,
            bufferFormat: NV_ENC_BUFFER_FORMAT_NV12,
            bufferUsage: NV_ENC_INPUT_IMAGE,
            ..NV_ENC_REGISTER_RESOURCE::default()
        };
        call!(
            session,
            nvEncRegisterResource(session.encoder, &raw mut register)
        )?;
        session.registered = register.registeredResource;
        let mut output = NV_ENC_CREATE_BITSTREAM_BUFFER {
            version: NV_ENC_CREATE_BITSTREAM_BUFFER_VER,
            ..NV_ENC_CREATE_BITSTREAM_BUFFER::default()
        };
        call!(
            session,
            nvEncCreateBitstreamBuffer(session.encoder, &raw mut output)
        )?;
        session.output = output.bitstreamBuffer;
        log::debug!(
            "NVENC encoding {kind:?} at {width}x{height}, {} bit/s, a keyframe every {} frames",
            config.bitrate,
            gop
        );
        Ok(session)
    }

    /// Encodes `picture`, and returns its access unit.
    fn encode(
        &mut self,
        device: &Device,
        picture: &Picture<Cuda>,
        keyframe: bool,
    ) -> Result<Option<Bytes>, Error> {
        let context = self.context.clone();
        let stream = device.stream();
        let _bound = context.bind()?;
        let surface = picture.buffer.surface();
        surface.wait(&context, stream)?;
        for plane in planes(self.format)? {
            copy(
                &context,
                stream,
                Src::Device(surface.plane(plane), surface.pitch),
                Dst::Device(
                    self.input + (plane.first_row * self.pitch) as CUdeviceptr,
                    self.pitch,
                ),
                plane.row_bytes,
                plane.rows,
            )?;
        }
        // NVENC reads the input once the copy is done.
        // SAFETY: the device's own stream, with its context current.
        let code = unsafe { (context.driver.cuStreamSynchronize)(stream) };
        context.check("cuStreamSynchronize", code)?;

        let mut map = NV_ENC_MAP_INPUT_RESOURCE {
            version: NV_ENC_MAP_INPUT_RESOURCE_VER,
            registeredResource: self.registered,
            ..NV_ENC_MAP_INPUT_RESOURCE::default()
        };
        call!(self, nvEncMapInputResource(self.encoder, &raw mut map))?;
        let index = self.encoded;
        self.encoded = self.encoded.wrapping_add(1);
        let mut params = NV_ENC_PIC_PARAMS {
            version: NV_ENC_PIC_PARAMS_VER,
            inputWidth: self.format.width,
            inputHeight: self.format.height,
            inputPitch: u32::try_from(self.pitch).unwrap_or(u32::MAX),
            encodePicFlags: if keyframe {
                NV_ENC_PIC_FLAG_FORCEIDR
            } else {
                0
            },
            frameIdx: index,
            inputTimeStamp: u64::from(index),
            inputBuffer: map.mappedResource,
            outputBitstream: self.output,
            bufferFmt: NV_ENC_BUFFER_FORMAT_NV12,
            pictureStruct: NV_ENC_PIC_STRUCT_FRAME,
            ..NV_ENC_PIC_PARAMS::default()
        };
        let encoded = match self.api.nvEncEncodePicture {
            // SAFETY: NVENC's own function, with the struct above.
            Some(function) => unsafe { function(self.encoder, &raw mut params) },
            None => -1,
        };
        let result = match encoded {
            NV_ENC_SUCCESS => self.lock().map(Some),
            NV_ENC_ERR_NEED_MORE_INPUT => Err(Error::Unsupported(
                "NVENC holding a picture back, which this encoder does not ask for"
                    .into(),
            )),
            code => Err(self.error("nvEncEncodePicture", code)),
        };
        let unmapped = call!(
            self,
            nvEncUnmapInputResource(self.encoder, map.mappedResource)
        );
        let bytes = result?;
        unmapped?;
        Ok(bytes)
    }

    /// The access unit in the output buffer, waiting for it.
    fn lock(&mut self) -> Result<Bytes, Error> {
        let mut lock = NV_ENC_LOCK_BITSTREAM {
            version: NV_ENC_LOCK_BITSTREAM_VER,
            outputBitstream: self.output,
            ..NV_ENC_LOCK_BITSTREAM::default()
        };
        call!(self, nvEncLockBitstream(self.encoder, &raw mut lock))?;
        let bytes = if lock.bitstreamBufferPtr.is_null() {
            Bytes::new()
        } else {
            // SAFETY: NVENC holds the locked bitstream at this address, for
            // this many bytes, until it is unlocked below.
            let bitstream = unsafe {
                std::slice::from_raw_parts(
                    lock.bitstreamBufferPtr.cast::<u8>(),
                    lock.bitstreamSizeInBytes as usize,
                )
            };
            Bytes::copy_from_slice(bitstream)
        };
        call!(self, nvEncUnlockBitstream(self.encoder, self.output))?;
        Ok(bytes)
    }

    /// Ends the stream.
    fn finish(&mut self, device: &Device) -> Result<(), Error> {
        let _bound = device.bind()?;
        let mut params = NV_ENC_PIC_PARAMS {
            version: NV_ENC_PIC_PARAMS_VER,
            encodePicFlags: NV_ENC_PIC_FLAG_EOS,
            ..NV_ENC_PIC_PARAMS::default()
        };
        call!(self, nvEncEncodePicture(self.encoder, &raw mut params))
    }

    fn status(&self, call: &'static str, code: NVENCSTATUS) -> Result<(), Error> {
        if code == NV_ENC_SUCCESS {
            Ok(())
        } else {
            Err(self.error(call, code))
        }
    }

    fn error(&self, call: &'static str, code: NVENCSTATUS) -> Error {
        let message = || {
            let Some(last) = self.api.nvEncGetLastErrorString else {
                return String::new();
            };
            // SAFETY: NVENC's own function, on this session's encoder.
            let text = unsafe { last(self.encoder) };
            if text.is_null() {
                String::new()
            } else {
                // SAFETY: a NUL-terminated string the session holds.
                unsafe { CStr::from_ptr(text) }
                    .to_string_lossy()
                    .into_owned()
            }
        };
        Error::Nvenc {
            call,
            code,
            message: message(),
        }
    }
}

/// An entry point's status, as an error unless it succeeded.
fn status_of(
    call: &'static str,
    code: NVENCSTATUS,
    message: impl FnOnce() -> String,
) -> Result<(), Error> {
    if code == NV_ENC_SUCCESS {
        Ok(())
    } else {
        Err(Error::Nvenc {
            call,
            code,
            message: message(),
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        let context = self.context.clone();
        let Ok(_bound) = context.bind() else {
            return;
        };
        if !self.registered.is_null() {
            let _ = call!(self, nvEncUnregisterResource(self.encoder, self.registered));
        }
        if self.input != 0 {
            // SAFETY: the session's own input buffer, which NVENC no longer
            // reads.
            unsafe { (context.driver.cuMemFree)(self.input) };
        }
        if !self.output.is_null() {
            let _ = call!(self, nvEncDestroyBitstreamBuffer(self.encoder, self.output));
        }
        let _ = call!(self, nvEncDestroyEncoder(self.encoder));
    }
}
