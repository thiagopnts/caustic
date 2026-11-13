//! Decoding on NVDEC.

use std::collections::BTreeMap;
use std::ffi::{c_int, c_uint, c_void};
use std::marker::PhantomData;
use std::mem;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::ptr;

use lumen::codec::{AnyFrame, Av1, Codec, CodecParams, H264, H265};
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::Metadata;
use lumen::picture::{Picture, PictureFormat, PixelFormat};
use lumen::stage::{Emit, Stage};
use lumen::time::Timestamp;
use lumen::track::TrackInfo;

use crate::device::Device;
use crate::memory::{Cuda, CudaBuffer, Dst, Src, copy, planes};
use crate::sys::cuvid::{
    CUVID_PKT_DISCONTINUITY, CUVID_PKT_ENDOFPICTURE, CUVID_PKT_ENDOFSTREAM,
    CUVIDDECODECAPS, CUVIDDECODECREATEINFO, CUVIDEOFORMAT, CUVIDPARSERDISPINFO,
    CUVIDPARSERPARAMS, CUVIDPROCPARAMS, CUVIDSOURCEDATAPACKET, CUvideodecoder,
    CUvideoparser, Cuvid, ShortRect, cudaVideoChromaFormat_420, cudaVideoCodec_AV1,
    cudaVideoCodec_H264, cudaVideoCodec_HEVC, cudaVideoCreate_PreferCUVID,
    cudaVideoDeinterlaceMode_Weave, cudaVideoSurfaceFormat_NV12,
    cudaVideoSurfaceFormat_P016, tcu_ulong,
};
use crate::{Error, sealed};

/// How many frames may wait for their pictures before the oldest is
/// forgotten: far more than any stream holds back for reordering.
const PENDING: usize = 64;

/// A codec NVDEC decodes: H.264, H.265, and AV1.
pub trait Decodable: Codec + sealed::Sealed {}

impl Decodable for H264 {}
impl Decodable for H265 {}
impl Decodable for Av1 {}

/// The bitstream syntax NVDEC's parser reads.
#[derive(Clone, Copy, Debug)]
enum Syntax {
    H264,
    H265,
    Av1,
}

impl Syntax {
    fn of<C: Codec>() -> Option<Self> {
        match C::params(None) {
            CodecParams::H264(_) => Some(Self::H264),
            CodecParams::H265(_) => Some(Self::H265),
            CodecParams::Av1(_) => Some(Self::Av1),
            _ => None,
        }
    }

    fn codec(self) -> c_int {
        match self {
            Self::H264 => cudaVideoCodec_H264,
            Self::H265 => cudaVideoCodec_HEVC,
            Self::Av1 => cudaVideoCodec_AV1,
        }
    }
}

/// Decodes compressed frames on NVDEC into pictures in device memory, in
/// presentation order: NV12, or P010 for 10-bit streams.
///
/// - **Pictures and frames.** Each picture keeps its frame's presentation
///   time, flags, and metadata, such as timecode and captions, and is
///   cropped to the stream's display area.
///   - An H.264 or H.265 picture belongs to the frame NVDEC decodes it
///     from, matched by the surface it goes into. The second field of an
///     interlaced pair completes the picture its first field began.
///   - An AV1 picture belongs to the temporal unit that shows it, which may
///     show a frame decoded before.
///   - NVDEC's own timestamps would not do: it hands them out in order to
///     the pictures it shows, not with the pictures they came with.
/// - **Order.** Each picture goes out once nothing still to come can be
///   presented before it: no frame NVDEC has decoded but not shown yet, and
///   no frame still to arrive, which is presented no earlier than it is
///   decoded. A stream without reordering has each picture out as soon as
///   NVDEC shows it, and one with B-frames holds a picture only as long as
///   its reordering needs, whether or not its parameter sets say how deep
///   that is.
/// - **Times that only go forward.** A stream whose times have never gone
///   back may have been stamped in the order its frames came, as cleave
///   stamps an elementary stream without timestamps, which says nothing of
///   its B-frames. Its pictures take those times in the order NVDEC shows
///   them instead. That order is the stream's own for H.265 and AV1, and for
///   H.264 when its parameter sets say how deep its reordering is.
/// - **Configurations.** The parameter sets of one carried out of band, as
///   MoQ carries them, go in front of the first frame that carries it, or,
///   for a decoder that joins a track mid-stream, the first keyframe after
///   [`with_config`](Self::with_config).
///
/// A frame NVDEC cannot decode is dropped, and logged.
pub struct Decoder<C: Decodable> {
    /// Owned here, and reached through this pointer by the parser's
    /// callbacks; see [`Decoder::parse`].
    state: *mut State,
    parser: CUvideoparser,
    /// The configuration whose parameter sets went to the parser last.
    config: Option<CodecParams>,
    /// The track's configuration, for the first keyframe that carries none.
    seed: Option<CodecParams>,
    /// Decoded pictures, in presentation order, that a frame still to come
    /// could be presented before.
    reorder: Vec<Picture<Cuda>>,
    /// The latest presentation time of a frame since the last
    /// discontinuity.
    latest: Option<Timestamp>,
    next: i64,
    packet: Vec<u8>,
    _codec: PhantomData<fn(C)>,
}

impl<C: Decodable> Decoder<C> {
    /// A decoder of `C` frames on `device`.
    ///
    /// # Errors
    ///
    /// NVDEC cannot be loaded, or its parser cannot be created.
    pub fn new(device: &Device) -> Result<Self, Error> {
        let cuvid = Cuvid::get()?;
        let syntax = Syntax::of::<C>()
            .ok_or_else(|| Error::Unsupported(format!("{} on NVDEC", C::NAME)))?;
        let state = Box::into_raw(Box::new(State {
            device: device.clone(),
            cuvid,
            decoder: ptr::null_mut(),
            created: None,
            frames: BTreeMap::new(),
            syntax,
            parsing: None,
            taken: false,
            surfaces: BTreeMap::new(),
            in_order: true,
            pictures: Vec::new(),
            failed: None,
        }));
        let mut params = CUVIDPARSERPARAMS {
            CodecType: syntax.codec(),
            // The sequence callback says how many it needs.
            ulMaxNumDecodeSurfaces: 1,
            // NVDEC shows each picture as soon as it can, and the decoder
            // puts them in presentation order itself.
            ulMaxDisplayDelay: 0,
            pUserData: state.cast(),
            pfnSequenceCallback: Some(on_sequence),
            pfnDecodePicture: Some(on_decode),
            pfnDisplayPicture: Some(on_display),
            ..CUVIDPARSERPARAMS::default()
        };
        let mut parser: CUvideoparser = ptr::null_mut();
        let created = device.bind().and_then(|_bound| {
            // SAFETY: NVDEC's own function, with the parameters above, whose
            // callbacks take the state allocated above.
            device.context().check("cuvidCreateVideoParser", unsafe {
                (cuvid.cuvidCreateVideoParser)(&raw mut parser, &raw mut params)
            })
        });
        if let Err(error) = created {
            // SAFETY: the state allocated above, which nothing else holds.
            drop(unsafe { Box::from_raw(state) });
            return Err(error);
        }
        Ok(Self {
            state,
            parser,
            config: None,
            seed: None,
            reorder: Vec::new(),
            latest: None,
            next: 0,
            packet: Vec::new(),
            _codec: PhantomData,
        })
    }

    /// Starts from `config`, the track's configuration, so a decoder that
    /// joins a track mid-stream decodes from its first keyframe even when
    /// the track's frames carry their configuration only when it changes,
    /// and the stream repeats no parameter sets in band.
    #[must_use]
    pub fn with_config(mut self, config: C::Config) -> Self {
        self.seed = Some(C::params(Some(config)));
        self
    }

    fn state(&mut self) -> &mut State {
        // SAFETY: the decoder owns the state, and the parser only reaches it
        // during `parse`, which does not hold this reference.
        unsafe { &mut *self.state }
    }

    /// Hands the packet to the parser, which calls back into the state for
    /// each sequence, picture to decode, and picture to display.
    fn parse(&mut self, flags: tcu_ulong) -> Result<(), Error> {
        let mut packet = CUVIDSOURCEDATAPACKET {
            flags,
            payload_size: self.packet.len() as tcu_ulong,
            payload: if self.packet.is_empty() {
                ptr::null()
            } else {
                self.packet.as_ptr()
            },
            timestamp: 0,
        };
        let (device, cuvid) = {
            let state = self.state();
            (state.device.clone(), state.cuvid)
        };
        let parsed = device.bind().and_then(|_bound| {
            // SAFETY: the parser this decoder created, with a packet whose
            // payload outlives the call. Its callbacks run on this thread,
            // within the call, and reach the state through the pointer it
            // was created with, while no reference to the state is held.
            device.context().check("cuvidParseVideoData", unsafe {
                (cuvid.cuvidParseVideoData)(self.parser, &raw mut packet)
            })
        });
        let failed = self.state().failed.take();
        match (failed, parsed) {
            (Some(error), _) | (None, Err(error)) => Err(error),
            (None, Ok(())) => Ok(()),
        }
    }

    /// Emits, in presentation order, the pictures nothing still to come can
    /// be presented before, given `decoded`, the decode time of the latest
    /// frame; or all of them. A frame still to arrive is presented no
    /// earlier than `decoded`, since frames arrive in decode order and none
    /// is presented before it is decoded; one NVDEC has not shown yet, at
    /// its own time.
    fn emit(&mut self, decoded: Option<Timestamp>, out: &mut impl Emit<Picture<Cuda>>) {
        let state = self.state();
        let displayed = mem::take(&mut state.pictures);
        let unshown = state.frames.values().map(|frame| frame.pts).min();
        self.reorder.extend(displayed);
        self.reorder.sort_by_key(|picture| picture.pts);
        let ready = decoded.map_or(self.reorder.len(), |decoded| {
            self.reorder.partition_point(|picture| {
                picture.pts <= decoded
                    && unshown.is_none_or(|unshown| picture.pts < unshown)
            })
        });
        for picture in self.reorder.drain(..ready) {
            out.emit(picture);
        }
    }
}

impl<C: Decodable> Stage for Decoder<C> {
    type In = Frame<C>;
    type Out = Picture<Cuda>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "nvdec", level = "trace", skip_all)
    )]
    fn push(&mut self, frame: Frame<C>, out: &mut impl Emit<Picture<Cuda>>) {
        // Each frame has a key, which its picture is matched to as NVDEC
        // decodes or shows it.
        let key = self.next;
        self.next += 1;
        let decoded = frame.dts();
        let mut flags = CUVID_PKT_ENDOFPICTURE;
        if frame.flags.contains(FrameFlags::DISCONTINUITY) {
            flags |= CUVID_PKT_DISCONTINUITY;
            // What came before goes out before anything after the break,
            // whose times start over.
            self.emit(None, out);
            self.latest = None;
        }
        // Times that go back say how the stream reorders.
        if self.latest.is_some_and(|latest| frame.pts < latest) {
            self.state().in_order = false;
        }
        self.latest = self.latest.max(Some(frame.pts));
        self.packet.clear();
        let params = match &frame.config {
            Some(config) => {
                self.seed = None;
                Some(C::params(Some((**config).clone())))
            }
            None if frame.is_key() => self.seed.take(),
            None => None,
        };
        if let Some(params) = params
            && self.config.as_ref() != Some(&params)
        {
            parameter_sets(&params, &mut self.packet);
            self.config = Some(params);
        }
        let frames = &mut self.state().frames;
        frames.insert(
            key,
            Pending {
                pts: frame.pts,
                flags: frame.flags,
                meta: frame.meta.clone(),
            },
        );
        if frames.len() > PENDING {
            frames.pop_first();
        }
        bitstream(C::into_any(frame), &mut self.packet);
        let state = self.state();
        state.parsing = Some(key);
        state.taken = false;
        if let Err(error) = self.parse(flags) {
            log::warn!("NVDEC dropped a frame: {error}");
        }
        let state = self.state();
        state.parsing = None;
        if !state.taken {
            // No picture of it is to come: NVDEC skipped it, as it skips
            // frames before a stream's first keyframe, or it was the second
            // field of a picture its first field began.
            state.frames.remove(&key);
        }
        self.emit(Some(decoded), out);
    }

    fn flush(&mut self, out: &mut impl Emit<Picture<Cuda>>) {
        self.packet.clear();
        if let Err(error) = self.parse(CUVID_PKT_ENDOFSTREAM) {
            log::warn!("NVDEC failed at the end of the stream: {error}");
        }
        self.emit(None, out);
        self.state().frames.clear();
    }
}

impl<C: Decodable> Drop for Decoder<C> {
    fn drop(&mut self) {
        let (device, cuvid) = {
            let state = self.state();
            (state.device.clone(), state.cuvid)
        };
        if let Ok(_bound) = device.bind() {
            // SAFETY: the parser this decoder created; nothing parses after
            // this.
            unsafe { (cuvid.cuvidDestroyVideoParser)(self.parser) };
        }
        // SAFETY: the state this decoder allocated, which the parser no
        // longer reaches.
        drop(unsafe { Box::from_raw(self.state) });
    }
}

/// A decoder of whichever codec a track carries, chosen from its description:
/// NVDEC's [`Decoder`] for H.264, H.265, or AV1, started from the track's
/// configuration when the description has one. It is what a
/// [`transcode`](lumen::stage::transcode) factory builds from the track it
/// is given, and decodes into the same pictures.
///
/// Frames of another codec than the track's are dropped, and logged.
pub struct AnyDecoder(Decoders);

enum Decoders {
    H264(Decoder<H264>),
    H265(Decoder<H265>),
    Av1(Decoder<Av1>),
}

impl AnyDecoder {
    /// A decoder for `track` on `device`.
    ///
    /// # Errors
    ///
    /// The track is not H.264, H.265, or AV1, or NVDEC cannot be loaded, or
    /// its parser cannot be created.
    pub fn new(device: &Device, track: &TrackInfo) -> Result<Self, Error> {
        fn decoder<C: Decodable>(
            device: &Device,
            config: Option<&C::Config>,
        ) -> Result<Decoder<C>, Error> {
            let decoder = Decoder::new(device)?;
            Ok(match config {
                Some(config) => decoder.with_config(config.clone()),
                None => decoder,
            })
        }
        Ok(Self(match &track.params {
            CodecParams::H264(config) => {
                Decoders::H264(decoder(device, config.as_ref())?)
            }
            CodecParams::H265(config) => {
                Decoders::H265(decoder(device, config.as_ref())?)
            }
            CodecParams::Av1(config) => Decoders::Av1(decoder(device, config.as_ref())?),
            other => {
                return Err(Error::Unsupported(format!(
                    "{:?} tracks on NVDEC, which decodes H.264, H.265, and AV1",
                    other.kind()
                )));
            }
        }))
    }
}

impl Stage for AnyDecoder {
    type In = AnyFrame;
    type Out = Picture<Cuda>;

    fn push(&mut self, frame: AnyFrame, out: &mut impl Emit<Picture<Cuda>>) {
        fn typed<C: Decodable>(
            decoder: &mut Decoder<C>,
            frame: AnyFrame,
            out: &mut impl Emit<Picture<Cuda>>,
        ) {
            match C::try_from_any(frame) {
                Ok(frame) => decoder.push(frame, out),
                Err(frame) => log::warn!(
                    "dropping a {} frame on a {} track",
                    frame.codec(),
                    C::NAME
                ),
            }
        }
        match &mut self.0 {
            Decoders::H264(decoder) => typed(decoder, frame, out),
            Decoders::H265(decoder) => typed(decoder, frame, out),
            Decoders::Av1(decoder) => typed(decoder, frame, out),
        }
    }

    fn flush(&mut self, out: &mut impl Emit<Picture<Cuda>>) {
        match &mut self.0 {
            Decoders::H264(decoder) => decoder.flush(out),
            Decoders::H265(decoder) => decoder.flush(out),
            Decoders::Av1(decoder) => decoder.flush(out),
        }
    }
}

/// Appends what NVDEC's parser reads of a frame: H.264 and H.265 access
/// units in Annex B, AV1 temporal units as they are.
fn bitstream(frame: AnyFrame, out: &mut Vec<u8>) {
    match frame {
        AnyFrame::H264(frame) => annex_b(frame.payload.units(), out),
        AnyFrame::H265(frame) => annex_b(frame.payload.units(), out),
        AnyFrame::Av1(frame) => out.extend_from_slice(&frame.payload),
        _ => {}
    }
}

/// Appends the parameter sets a configuration record holds: H.264's SPS and
/// PPS, H.265's VPS too, and AV1's sequence header.
fn parameter_sets(params: &CodecParams, out: &mut Vec<u8>) {
    match params {
        CodecParams::H264(Some(config)) => {
            if let Some(sets) = cleave::config::avc_parameter_sets(&config.record) {
                annex_b(&sets, out);
            }
        }
        CodecParams::H265(Some(config)) => {
            if let Some(sets) = cleave::config::hevc_parameter_sets(&config.record) {
                annex_b(&sets, out);
            }
        }
        // The av1C header's four bytes, then its configuration OBUs.
        CodecParams::Av1(Some(config)) => {
            out.extend_from_slice(config.record.get(4..).unwrap_or_default());
        }
        _ => {}
    }
}

fn annex_b<N: AsRef<[u8]>>(units: &[N], out: &mut Vec<u8>) {
    for unit in units {
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(unit.as_ref());
    }
}

/// What a picture takes from its frame.
struct Pending {
    pts: Timestamp,
    flags: FrameFlags,
    meta: Metadata,
}

/// What the decoder was created for.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Created {
    coded: (c_uint, c_uint),
    depth: u8,
    display: (c_int, c_int, c_int, c_int),
    surfaces: c_int,
    format: PictureFormat,
}

/// What the parser's callbacks work on.
struct State {
    device: Device,
    cuvid: &'static Cuvid,
    decoder: CUvideodecoder,
    created: Option<Created>,
    /// The frames whose pictures NVDEC has yet to show.
    frames: BTreeMap<i64, Pending>,
    /// What the frames are, which says how pictures are matched to them.
    syntax: Syntax,
    /// The key of the frame being parsed.
    parsing: Option<i64>,
    /// Whether the latest parse took its frame's picture: decoded it, for
    /// H.264 and H.265, or showed it, for AV1.
    taken: bool,
    /// The H.264 or H.265 frame whose picture each of NVDEC's decode
    /// surfaces holds, by the surface's index.
    surfaces: BTreeMap<c_int, i64>,
    /// Whether the frames' times have only gone forward, which may leave
    /// how the stream reorders unsaid.
    in_order: bool,
    pictures: Vec<Picture<Cuda>>,
    /// The first failure since the last parse.
    failed: Option<Error>,
}

impl State {
    /// Runs a callback's work, keeping its failure, and any panic, from the
    /// C code that called it.
    fn callback(
        &mut self,
        work: impl FnOnce(&mut Self) -> Result<c_int, Error>,
    ) -> c_int {
        match catch_unwind(AssertUnwindSafe(|| work(self))) {
            Ok(Ok(result)) => result,
            Ok(Err(error)) => {
                self.failed.get_or_insert(error);
                0
            }
            Err(_) => {
                log::error!("an NVDEC callback panicked");
                self.failed.get_or_insert(Error::Unsupported(
                    "an NVDEC callback panicked".into(),
                ));
                0
            }
        }
    }

    fn check(&self, call: &'static str, code: c_int) -> Result<(), Error> {
        self.device.context().check(call, code)
    }

    /// A sequence begins: creates the decoder for it, unless the one there
    /// already fits. Returns how many surfaces to decode into.
    fn sequence(&mut self, format: &CUVIDEOFORMAT) -> Result<c_int, Error> {
        if format.chroma_format != cudaVideoChromaFormat_420 {
            return Err(Error::Unsupported(format!(
                "NVDEC output of chroma format {}, rather than 4:2:0",
                format.chroma_format
            )));
        }
        let depth = format.bit_depth_luma_minus8;
        let (pixels, surface_format) = match depth {
            0 => (PixelFormat::Nv12, cudaVideoSurfaceFormat_NV12),
            1..=8 => (PixelFormat::P010, cudaVideoSurfaceFormat_P016),
            _ => {
                return Err(Error::Unsupported(format!(
                    "NVDEC output of {}-bit pictures",
                    u32::from(depth) + 8
                )));
            }
        };
        let area = format.display_area;
        let width = c_uint::try_from(area.right - area.left).unwrap_or(0);
        let height = c_uint::try_from(area.bottom - area.top).unwrap_or(0);
        let surfaces = c_int::from(format.min_num_decode_surfaces).max(1) + 2;
        let created = Created {
            coded: (format.coded_width, format.coded_height),
            depth,
            display: (area.left, area.top, area.right, area.bottom),
            surfaces,
            format: PictureFormat {
                pixels,
                width,
                height,
            },
        };
        if self.created == Some(created) {
            return Ok(surfaces);
        }

        let mut caps = CUVIDDECODECAPS {
            eCodecType: format.codec,
            eChromaFormat: format.chroma_format,
            nBitDepthMinus8: c_uint::from(depth),
            ..CUVIDDECODECAPS::default()
        };
        // SAFETY: NVDEC's own function, with its struct.
        self.check("cuvidGetDecoderCaps", unsafe {
            (self.cuvid.cuvidGetDecoderCaps)(&raw mut caps)
        })?;
        if caps.bIsSupported == 0 {
            return Err(Error::Unsupported(format!(
                "NVDEC decoding codec {} at {} bits on this GPU",
                format.codec,
                u32::from(depth) + 8
            )));
        }
        let (coded_width, coded_height) = created.coded;
        let (min_width, min_height) =
            (c_uint::from(caps.nMinWidth), c_uint::from(caps.nMinHeight));
        if coded_width < min_width
            || coded_height < min_height
            || coded_width > caps.nMaxWidth
            || coded_height > caps.nMaxHeight
        {
            return Err(Error::Unsupported(format!(
                "NVDEC decoding {coded_width}x{coded_height}: this GPU decodes codec {} \
                 from {min_width}x{min_height} to {}x{}",
                format.codec, caps.nMaxWidth, caps.nMaxHeight
            )));
        }

        self.destroy();
        let short = |value: c_int| i16::try_from(value).unwrap_or(0);
        let mut info = CUVIDDECODECREATEINFO {
            ulWidth: tcu_ulong::from(coded_width),
            ulHeight: tcu_ulong::from(coded_height),
            ulNumDecodeSurfaces: tcu_ulong::try_from(surfaces).unwrap_or(1),
            CodecType: format.codec,
            ChromaFormat: format.chroma_format,
            ulCreationFlags: cudaVideoCreate_PreferCUVID,
            bitDepthMinus8: tcu_ulong::from(depth),
            // NVDEC scales the display area to the target, which is its own
            // size: it only crops.
            display_area: ShortRect {
                left: short(area.left),
                top: short(area.top),
                right: short(area.right),
                bottom: short(area.bottom),
            },
            OutputFormat: surface_format,
            DeinterlaceMode: cudaVideoDeinterlaceMode_Weave,
            ulTargetWidth: tcu_ulong::from(width),
            ulTargetHeight: tcu_ulong::from(height),
            // Each picture is copied out, and unmapped, before the next maps.
            ulNumOutputSurfaces: 1,
            ..CUVIDDECODECREATEINFO::default()
        };
        // SAFETY: NVDEC's own function, with the struct above; the context
        // is current for the parse that calls back here.
        let code = unsafe {
            (self.cuvid.cuvidCreateDecoder)(&raw mut self.decoder, &raw mut info)
        };
        self.check("cuvidCreateDecoder", code)?;
        self.created = Some(created);
        log::debug!(
            "NVDEC decoding {width}x{height} as {pixels:?}, codec {}, into {surfaces} surfaces",
            format.codec
        );
        Ok(surfaces)
    }

    /// A picture to decode, with the parameters the parser made for it.
    fn decode(&mut self, picture: *mut c_void) -> Result<c_int, Error> {
        if self.decoder.is_null() {
            return Err(Error::Unsupported(
                "a picture before its sequence header".into(),
            ));
        }
        // SAFETY: the parser's own parameters, `CUVIDPICPARAMS`, which begin
        // with six `int`s: the picture's size in macroblocks, the index of
        // the surface it is decoded into, and whether it is a field, the
        // bottom one, and the second of a pair.
        let [_, _, surface, _, _, second_field] =
            unsafe { picture.cast::<[c_int; 6]>().read() };
        // SAFETY: the parser's own parameters, for the decoder it had this
        // state create.
        self.check("cuvidDecodePicture", unsafe {
            (self.cuvid.cuvidDecodePicture)(self.decoder, picture)
        })?;
        // An H.264 or H.265 picture is decoded as its frame is parsed, which
        // each packet's end-of-picture flag asks for, and the second field of
        // a pair goes into its first field's surface.
        if matches!(self.syntax, Syntax::H264 | Syntax::H265)
            && second_field == 0
            && let Some(key) = self.parsing
        {
            self.surfaces.insert(surface, key);
            self.taken = true;
        }
        Ok(1)
    }

    /// A picture whose turn to display has come: copies it out of NVDEC's
    /// surface into a picture of its own.
    fn display(&mut self, shown: &CUVIDPARSERDISPINFO) -> Result<c_int, Error> {
        // Forgotten as it is shown, whatever becomes of its picture.
        let key = match self.syntax {
            Syntax::H264 | Syntax::H265 => self.surfaces.remove(&shown.picture_index),
            // A temporal unit shows one frame as it is parsed.
            Syntax::Av1 => {
                self.taken |= self.parsing.is_some();
                self.parsing
            }
        };
        let mut frame = key.and_then(|key| self.frames.remove(&key));
        // Times that have only gone forward go to pictures in the order
        // NVDEC shows them.
        if self.in_order
            && let Some(frame) = &mut frame
            && let Some(earliest) =
                self.frames.values_mut().min_by_key(|pending| pending.pts)
            && earliest.pts < frame.pts
        {
            mem::swap(&mut earliest.pts, &mut frame.pts);
        }
        let Some(created) = self.created else {
            return Err(Error::Unsupported(
                "a picture before its sequence header".into(),
            ));
        };
        let mut process = CUVIDPROCPARAMS {
            progressive_frame: shown.progressive_frame,
            top_field_first: shown.top_field_first,
            unpaired_field: c_int::from(shown.repeat_first_field < 0),
            output_stream: self.device.stream(),
            ..CUVIDPROCPARAMS::default()
        };
        let (mut source, mut pitch): (u64, c_uint) = (0, 0);
        // SAFETY: maps a picture of this decoder by the index the parser
        // gave, on the device's stream.
        self.check("cuvidMapVideoFrame64", unsafe {
            (self.cuvid.cuvidMapVideoFrame64)(
                self.decoder,
                shown.picture_index,
                &raw mut source,
                &raw mut pitch,
                &raw mut process,
            )
        })?;
        let copied = self.copy_out(source, pitch as usize, created.format);
        // Unmapping is not ordered with the stream, so the copies finish
        // first, as in NVIDIA's own decoder.
        let finished = self.device.synchronize();
        // SAFETY: unmaps what was just mapped, which nothing reads now.
        let unmapped = self.check("cuvidUnmapVideoFrame64", unsafe {
            (self.cuvid.cuvidUnmapVideoFrame64)(self.decoder, source)
        });
        let buffer = copied?;
        finished?;
        unmapped?;
        match frame {
            Some(frame) => self.pictures.push(Picture {
                pts: frame.pts,
                flags: frame.flags,
                format: created.format,
                meta: frame.meta,
                buffer,
            }),
            None => log::debug!("dropping a picture whose frame was forgotten"),
        }
        Ok(1)
    }

    fn copy_out(
        &self,
        source: u64,
        pitch: usize,
        format: PictureFormat,
    ) -> Result<CudaBuffer, Error> {
        let surface = self.device.surface(format)?;
        let context = self.device.context();
        let stream = self.device.stream();
        let [luma, chroma] = planes(format)?;
        // NVDEC's chroma follows its luma rows, rounded up to an even count.
        let rows = format.height.next_multiple_of(2) as usize;
        let source_chroma = source + (pitch * rows) as u64;
        copy(
            context,
            stream,
            Src::Device(source, pitch),
            Dst::Device(surface.plane(luma), surface.pitch),
            luma.row_bytes,
            luma.rows,
        )?;
        copy(
            context,
            stream,
            Src::Device(source_chroma, pitch),
            Dst::Device(surface.plane(chroma), surface.pitch),
            chroma.row_bytes,
            chroma.rows,
        )?;
        surface.written(context, stream)?;
        Ok(CudaBuffer::new(surface))
    }

    fn destroy(&mut self) {
        if !self.decoder.is_null() {
            // SAFETY: the decoder this state created; nothing decodes into
            // it after this.
            unsafe { (self.cuvid.cuvidDestroyDecoder)(self.decoder) };
            self.decoder = ptr::null_mut();
            self.created = None;
        }
    }
}

impl Drop for State {
    fn drop(&mut self) {
        let device = self.device.clone();
        if let Ok(_bound) = device.bind() {
            self.destroy();
        }
    }
}

unsafe extern "C" fn on_sequence(
    state: *mut c_void,
    format: *mut CUVIDEOFORMAT,
) -> c_int {
    // SAFETY: the parser hands back the state its decoder gave it, during a
    // parse on the decoder's thread, and a format valid for the call.
    let (state, format) = unsafe { (&mut *state.cast::<State>(), &*format) };
    state.callback(|state| state.sequence(format))
}

unsafe extern "C" fn on_decode(state: *mut c_void, picture: *mut c_void) -> c_int {
    // SAFETY: as for `on_sequence`.
    let state = unsafe { &mut *state.cast::<State>() };
    state.callback(|state| state.decode(picture))
}

unsafe extern "C" fn on_display(
    state: *mut c_void,
    shown: *mut CUVIDPARSERDISPINFO,
) -> c_int {
    // SAFETY: as for `on_sequence`. A null picture marks the end of the
    // stream, when the parser is asked to say so; it is not asked.
    let state = unsafe { &mut *state.cast::<State>() };
    let Some(shown) = (unsafe { shown.as_ref() }) else {
        return 1;
    };
    state.callback(|state| state.display(shown))
}
