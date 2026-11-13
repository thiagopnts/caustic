//! NVDEC: the video parser and decoder of `libnvcuvid`.

use std::ffi::{c_int, c_uint, c_ulong, c_void};

use super::cuda::{CUresult, CUstream};

pub(crate) type CUvideodecoder = *mut c_void;
pub(crate) type CUvideoparser = *mut c_void;
pub(crate) type CUvideotimestamp = i64;
/// `unsigned long`: 64 bits on Linux.
pub(crate) type tcu_ulong = c_ulong;

pub(crate) const cudaVideoCodec_H264: c_int = 4;
pub(crate) const cudaVideoCodec_HEVC: c_int = 8;
pub(crate) const cudaVideoCodec_AV1: c_int = 11;
pub(crate) const cudaVideoChromaFormat_420: c_int = 1;
pub(crate) const cudaVideoSurfaceFormat_NV12: c_int = 0;
pub(crate) const cudaVideoSurfaceFormat_P016: c_int = 1;
pub(crate) const cudaVideoDeinterlaceMode_Weave: c_int = 0;
pub(crate) const cudaVideoCreate_PreferCUVID: tcu_ulong = 4;
pub(crate) const CUVID_PKT_ENDOFSTREAM: tcu_ulong = 1;
pub(crate) const CUVID_PKT_DISCONTINUITY: tcu_ulong = 4;
pub(crate) const CUVID_PKT_ENDOFPICTURE: tcu_ulong = 8;

/// A rectangle of `int`s.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Rect {
    pub left: c_int,
    pub top: c_int,
    pub right: c_int,
    pub bottom: c_int,
}

/// A rectangle of `short`s.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ShortRect {
    pub left: i16,
    pub top: i16,
    pub right: i16,
    pub bottom: i16,
}

/// A sequence's format, as the parser reports it.
#[repr(C)]
pub(crate) struct CUVIDEOFORMAT {
    pub codec: c_int,
    pub frame_rate_numerator: c_uint,
    pub frame_rate_denominator: c_uint,
    pub progressive_sequence: u8,
    pub bit_depth_luma_minus8: u8,
    pub bit_depth_chroma_minus8: u8,
    pub min_num_decode_surfaces: u8,
    pub coded_width: c_uint,
    pub coded_height: c_uint,
    pub display_area: Rect,
    pub chroma_format: c_int,
    pub bitrate: c_uint,
    pub display_aspect_ratio: [c_int; 2],
    /// Bit fields and three bytes, none of which are read.
    pub video_signal_description: [u8; 4],
    pub seqhdr_data_length: c_uint,
}

pub(crate) type SequenceCallback =
    unsafe extern "C" fn(*mut c_void, *mut CUVIDEOFORMAT) -> c_int;
/// Takes the picture's `CUVIDPICPARAMS`, which goes on to the decoder as it
/// is.
pub(crate) type DecodeCallback = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
pub(crate) type DisplayCallback =
    unsafe extern "C" fn(*mut c_void, *mut CUVIDPARSERDISPINFO) -> c_int;

/// How to create a parser.
#[repr(C)]
pub(crate) struct CUVIDPARSERPARAMS {
    pub CodecType: c_int,
    pub ulMaxNumDecodeSurfaces: c_uint,
    pub ulClockRate: c_uint,
    pub ulErrorThreshold: c_uint,
    pub ulMaxDisplayDelay: c_uint,
    /// `bAnnexb` is bit 0, `bMemoryOptimize` bit 1.
    pub flags: c_uint,
    pub uReserved1: [c_uint; 4],
    pub pUserData: *mut c_void,
    pub pfnSequenceCallback: Option<SequenceCallback>,
    pub pfnDecodePicture: Option<DecodeCallback>,
    pub pfnDisplayPicture: Option<DisplayCallback>,
    pub pfnGetOperatingPoint: *mut c_void,
    pub pfnGetSEIMsg: *mut c_void,
    pub pvReserved2: [*mut c_void; 5],
    pub pExtVideoInfo: *mut c_void,
}

/// Stream data for the parser.
#[repr(C)]
pub(crate) struct CUVIDSOURCEDATAPACKET {
    pub flags: tcu_ulong,
    pub payload_size: tcu_ulong,
    pub payload: *const u8,
    pub timestamp: CUvideotimestamp,
}

/// A picture the parser says is ready to display.
#[repr(C)]
pub(crate) struct CUVIDPARSERDISPINFO {
    pub picture_index: c_int,
    pub progressive_frame: c_int,
    pub top_field_first: c_int,
    pub repeat_first_field: c_int,
    pub timestamp: CUvideotimestamp,
}

/// What a GPU's decoder can do for a codec, chroma format, and depth.
#[repr(C)]
pub(crate) struct CUVIDDECODECAPS {
    pub eCodecType: c_int,
    pub eChromaFormat: c_int,
    pub nBitDepthMinus8: c_uint,
    pub reserved1: [c_uint; 3],
    pub bIsSupported: u8,
    pub nNumNVDECs: u8,
    pub nOutputFormatMask: u16,
    pub nMaxWidth: c_uint,
    pub nMaxHeight: c_uint,
    pub nMaxMBCount: c_uint,
    pub nMinWidth: u16,
    pub nMinHeight: u16,
    pub bIsHistogramSupported: u8,
    pub nCounterBitDepth: u8,
    pub nMaxHistogramBins: u16,
    pub reserved3: [c_uint; 10],
}

/// How to create a decoder.
#[repr(C)]
pub(crate) struct CUVIDDECODECREATEINFO {
    pub ulWidth: tcu_ulong,
    pub ulHeight: tcu_ulong,
    pub ulNumDecodeSurfaces: tcu_ulong,
    pub CodecType: c_int,
    pub ChromaFormat: c_int,
    pub ulCreationFlags: tcu_ulong,
    pub bitDepthMinus8: tcu_ulong,
    pub ulIntraDecodeOnly: tcu_ulong,
    pub ulMaxWidth: tcu_ulong,
    pub ulMaxHeight: tcu_ulong,
    pub Reserved1: tcu_ulong,
    pub display_area: ShortRect,
    pub OutputFormat: c_int,
    pub DeinterlaceMode: c_int,
    pub ulTargetWidth: tcu_ulong,
    pub ulTargetHeight: tcu_ulong,
    pub ulNumOutputSurfaces: tcu_ulong,
    pub vidLock: *mut c_void,
    pub target_rect: ShortRect,
    pub enableHistogram: tcu_ulong,
    pub Reserved2: [tcu_ulong; 4],
}

/// How to map a decoded picture.
#[repr(C)]
pub(crate) struct CUVIDPROCPARAMS {
    pub progressive_frame: c_int,
    pub second_field: c_int,
    pub top_field_first: c_int,
    pub unpaired_field: c_int,
    pub reserved_flags: c_uint,
    pub reserved_zero: c_uint,
    pub raw_input_dptr: u64,
    pub raw_input_pitch: c_uint,
    pub raw_input_format: c_uint,
    pub raw_output_dptr: u64,
    pub raw_output_pitch: c_uint,
    pub Reserved1: c_uint,
    pub output_stream: CUstream,
    pub Reserved: [c_uint; 46],
    pub histogram_dptr: *mut u64,
    pub Reserved2: [*mut c_void; 1],
}

zeroed!(
    CUVIDPARSERPARAMS,
    CUVIDSOURCEDATAPACKET,
    CUVIDDECODECAPS,
    CUVIDDECODECREATEINFO,
    CUVIDPROCPARAMS,
);

#[cfg(all(unix, target_pointer_width = "64"))]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<CUVIDEOFORMAT>() == 64);
    assert!(offset_of!(CUVIDEOFORMAT, frame_rate_numerator) == 4);
    assert!(offset_of!(CUVIDEOFORMAT, progressive_sequence) == 12);
    assert!(offset_of!(CUVIDEOFORMAT, min_num_decode_surfaces) == 15);
    assert!(offset_of!(CUVIDEOFORMAT, coded_width) == 16);
    assert!(offset_of!(CUVIDEOFORMAT, display_area) == 24);
    assert!(offset_of!(CUVIDEOFORMAT, chroma_format) == 40);
    assert!(offset_of!(CUVIDEOFORMAT, seqhdr_data_length) == 60);
    assert!(size_of::<CUVIDPARSERPARAMS>() == 136);
    assert!(offset_of!(CUVIDPARSERPARAMS, ulMaxDisplayDelay) == 16);
    assert!(offset_of!(CUVIDPARSERPARAMS, flags) == 20);
    assert!(offset_of!(CUVIDPARSERPARAMS, pUserData) == 40);
    assert!(offset_of!(CUVIDPARSERPARAMS, pfnSequenceCallback) == 48);
    assert!(offset_of!(CUVIDPARSERPARAMS, pfnDisplayPicture) == 64);
    assert!(offset_of!(CUVIDPARSERPARAMS, pvReserved2) == 88);
    assert!(offset_of!(CUVIDPARSERPARAMS, pExtVideoInfo) == 128);
    assert!(size_of::<CUVIDSOURCEDATAPACKET>() == 32);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, payload) == 16);
    assert!(offset_of!(CUVIDSOURCEDATAPACKET, timestamp) == 24);
    assert!(size_of::<CUVIDPARSERDISPINFO>() == 24);
    assert!(offset_of!(CUVIDPARSERDISPINFO, timestamp) == 16);
    assert!(size_of::<CUVIDDECODECAPS>() == 88);
    assert!(offset_of!(CUVIDDECODECAPS, bIsSupported) == 24);
    assert!(offset_of!(CUVIDDECODECAPS, nOutputFormatMask) == 26);
    assert!(offset_of!(CUVIDDECODECAPS, nMaxWidth) == 28);
    assert!(offset_of!(CUVIDDECODECAPS, nMinWidth) == 40);
    assert!(size_of::<CUVIDDECODECREATEINFO>() == 176);
    assert!(offset_of!(CUVIDDECODECREATEINFO, CodecType) == 24);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulCreationFlags) == 32);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulMaxWidth) == 56);
    assert!(offset_of!(CUVIDDECODECREATEINFO, display_area) == 80);
    assert!(offset_of!(CUVIDDECODECREATEINFO, OutputFormat) == 88);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulTargetWidth) == 96);
    assert!(offset_of!(CUVIDDECODECREATEINFO, ulNumOutputSurfaces) == 112);
    assert!(offset_of!(CUVIDDECODECREATEINFO, vidLock) == 120);
    assert!(offset_of!(CUVIDDECODECREATEINFO, target_rect) == 128);
    assert!(offset_of!(CUVIDDECODECREATEINFO, enableHistogram) == 136);
    assert!(offset_of!(CUVIDDECODECREATEINFO, Reserved2) == 144);
    assert!(size_of::<CUVIDPROCPARAMS>() == 264);
    assert!(offset_of!(CUVIDPROCPARAMS, raw_input_dptr) == 24);
    assert!(offset_of!(CUVIDPROCPARAMS, raw_output_dptr) == 40);
    assert!(offset_of!(CUVIDPROCPARAMS, output_stream) == 56);
    assert!(offset_of!(CUVIDPROCPARAMS, histogram_dptr) == 248);
    assert!(offset_of!(CUVIDPROCPARAMS, Reserved2) == 256);
};

library! {
    /// NVDEC, from the driver.
    pub(crate) struct Cuvid in "libnvcuvid.so.1" {
        cuvidGetDecoderCaps = "cuvidGetDecoderCaps": fn(*mut CUVIDDECODECAPS) -> CUresult;
        cuvidCreateDecoder = "cuvidCreateDecoder": fn(*mut CUvideodecoder, *mut CUVIDDECODECREATEINFO) -> CUresult;
        cuvidDestroyDecoder = "cuvidDestroyDecoder": fn(CUvideodecoder) -> CUresult;
        cuvidDecodePicture = "cuvidDecodePicture": fn(CUvideodecoder, *mut c_void) -> CUresult;
        cuvidMapVideoFrame64 = "cuvidMapVideoFrame64": fn(CUvideodecoder, c_int, *mut u64, *mut c_uint, *mut CUVIDPROCPARAMS) -> CUresult;
        cuvidUnmapVideoFrame64 = "cuvidUnmapVideoFrame64": fn(CUvideodecoder, u64) -> CUresult;
        cuvidCreateVideoParser = "cuvidCreateVideoParser": fn(*mut CUvideoparser, *mut CUVIDPARSERPARAMS) -> CUresult;
        cuvidParseVideoData = "cuvidParseVideoData": fn(CUvideoparser, *mut CUVIDSOURCEDATAPACKET) -> CUresult;
        cuvidDestroyVideoParser = "cuvidDestroyVideoParser": fn(CUvideoparser) -> CUresult;
    }
}
