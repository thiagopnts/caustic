//! NVENC, the encoder API of `libnvidia-encode`, at API version 13.0.

use std::ffi::{c_char, c_int, c_void};

pub(crate) type NVENCSTATUS = c_int;

/// A GUID, as NVENC names codecs, presets, and profiles.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) struct GUID {
    pub Data1: u32,
    pub Data2: u16,
    pub Data3: u16,
    pub Data4: [u8; 8],
}

impl GUID {
    const fn new(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> Self {
        Self {
            Data1: data1,
            Data2: data2,
            Data3: data3,
            Data4: data4,
        }
    }
}

pub(crate) const NV_ENC_CODEC_H264_GUID: GUID = GUID::new(
    0x6bc8_2762,
    0x4e63,
    0x4ca4,
    [0xaa, 0x85, 0x1e, 0x50, 0xf3, 0x21, 0xf6, 0xbf],
);
pub(crate) const NV_ENC_CODEC_HEVC_GUID: GUID = GUID::new(
    0x790c_dc88,
    0x4522,
    0x4d7b,
    [0x94, 0x25, 0xbd, 0xa9, 0x97, 0x5f, 0x76, 0x03],
);
pub(crate) const NV_ENC_PRESET_P1_GUID: GUID = GUID::new(
    0xfc0a_8d3e,
    0x45f8,
    0x4cf8,
    [0x80, 0xc7, 0x29, 0x88, 0x71, 0x59, 0x0e, 0xbf],
);
pub(crate) const NV_ENC_PRESET_P4_GUID: GUID = GUID::new(
    0x90a7_b826,
    0xdf06,
    0x4862,
    [0xb9, 0xd2, 0xcd, 0x6d, 0x73, 0xa0, 0x86, 0x81],
);
pub(crate) const NV_ENC_PRESET_P7_GUID: GUID = GUID::new(
    0x8484_8c12,
    0x6f71,
    0x4c13,
    [0x93, 0x1b, 0x53, 0xe2, 0x83, 0xf5, 0x79, 0x74],
);

pub(crate) const NVENCAPI_VERSION: u32 = 13;
pub(crate) const NV_ENCODE_API_FUNCTION_LIST_VER: u32 = 0x7002_000d;
pub(crate) const NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS_VER: u32 = 0x7001_000d;
pub(crate) const NV_ENC_INITIALIZE_PARAMS_VER: u32 = 0xf007_000d;
pub(crate) const NV_ENC_CONFIG_VER: u32 = 0xf009_000d;
pub(crate) const NV_ENC_RC_PARAMS_VER: u32 = 0x7001_000d;
pub(crate) const NV_ENC_PRESET_CONFIG_VER: u32 = 0xf005_000d;
pub(crate) const NV_ENC_REGISTER_RESOURCE_VER: u32 = 0x7005_000d;
pub(crate) const NV_ENC_MAP_INPUT_RESOURCE_VER: u32 = 0x7004_000d;
pub(crate) const NV_ENC_CREATE_BITSTREAM_BUFFER_VER: u32 = 0x7001_000d;
pub(crate) const NV_ENC_PIC_PARAMS_VER: u32 = 0xf007_000d;
pub(crate) const NV_ENC_LOCK_BITSTREAM_VER: u32 = 0xf002_000d;

pub(crate) const NV_ENC_SUCCESS: NVENCSTATUS = 0;
pub(crate) const NV_ENC_ERR_NEED_MORE_INPUT: NVENCSTATUS = 17;
pub(crate) const NV_ENC_DEVICE_TYPE_CUDA: c_int = 1;
pub(crate) const NV_ENC_INPUT_RESOURCE_TYPE_CUDADEVICEPTR: c_int = 1;
pub(crate) const NV_ENC_BUFFER_FORMAT_NV12: c_int = 1;
pub(crate) const NV_ENC_INPUT_IMAGE: c_int = 0;
pub(crate) const NV_ENC_PIC_STRUCT_FRAME: c_int = 1;
pub(crate) const NV_ENC_PIC_FLAG_FORCEIDR: u32 = 2;
pub(crate) const NV_ENC_PIC_FLAG_EOS: u32 = 8;
pub(crate) const NV_ENC_PARAMS_RC_CBR: c_int = 2;
pub(crate) const NV_ENC_TUNING_INFO_HIGH_QUALITY: c_int = 1;
pub(crate) const NV_ENC_TUNING_INFO_LOW_LATENCY: c_int = 2;
pub(crate) const NV_ENC_TUNING_INFO_ULTRA_LOW_LATENCY: c_int = 3;

/// Quantization parameters per picture type.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct NV_ENC_QP {
    pub qpInterP: u32,
    pub qpInterB: u32,
    pub qpIntra: u32,
}

/// Rate control.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct NV_ENC_RC_PARAMS {
    pub version: u32,
    pub rateControlMode: c_int,
    pub constQP: NV_ENC_QP,
    pub averageBitRate: u32,
    pub maxBitRate: u32,
    pub vbvBufferSize: u32,
    pub vbvInitialDelay: u32,
    /// Bit fields: `enableAQ` is bit 3, `enableLookahead` bit 5,
    /// `zeroReorderDelay` bit 9.
    pub flags: u32,
    pub minQP: NV_ENC_QP,
    pub maxQP: NV_ENC_QP,
    pub initialRCQP: NV_ENC_QP,
    pub temporallayerIdxMask: u32,
    pub temporalLayerQP: [u8; 8],
    pub targetQuality: u8,
    pub targetQualityLSB: u8,
    pub lookaheadDepth: u16,
    pub lowDelayKeyFrameScale: u8,
    pub yDcQPIndexOffset: i8,
    pub uDcQPIndexOffset: i8,
    pub vDcQPIndexOffset: i8,
    pub qpMapMode: c_int,
    pub multiPass: c_int,
    pub alphaLayerBitrateRatio: u32,
    pub cbQPIndexOffset: i8,
    pub crQPIndexOffset: i8,
    pub reserved2: u16,
    pub lookaheadLevel: c_int,
    pub viewBitrateRatios: [u8; 7],
    pub reserved3: u8,
    pub reserved1: u32,
}

/// The codec's own configuration: a union of the H.264, HEVC, and AV1
/// configurations, of which only the fields this crate sets are named, by
/// their offsets.
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(crate) struct CodecConfig {
    words: [u32; 448],
}

impl CodecConfig {
    /// `NV_ENC_CONFIG_H264::idrPeriod`.
    pub const H264_IDR_PERIOD: usize = 8;
    /// The first word of `NV_ENC_CONFIG_H264`'s bit fields.
    pub const H264_FLAGS: usize = 0;
    /// `disableSPSPPS` and `repeatSPSPPS` in it.
    pub const H264_DISABLE_SPSPPS: u32 = 1 << 7;
    pub const H264_REPEAT_SPSPPS: u32 = 1 << 12;
    /// `NV_ENC_CONFIG_HEVC::idrPeriod`.
    pub const HEVC_IDR_PERIOD: usize = 20;
    /// The word of `NV_ENC_CONFIG_HEVC`'s bit fields.
    pub const HEVC_FLAGS: usize = 16;
    pub const HEVC_DISABLE_SPSPPS: u32 = 1 << 6;
    pub const HEVC_REPEAT_SPSPPS: u32 = 1 << 7;

    /// The 32-bit field at byte `offset`.
    pub fn word(&mut self, offset: usize) -> &mut u32 {
        &mut self.words[offset / 4]
    }
}

/// An encoder's configuration.
#[repr(C)]
pub(crate) struct NV_ENC_CONFIG {
    pub version: u32,
    pub profileGUID: GUID,
    pub gopLength: u32,
    pub frameIntervalP: i32,
    pub monoChromeEncoding: u32,
    pub frameFieldMode: c_int,
    pub mvPrecision: c_int,
    pub rcParams: NV_ENC_RC_PARAMS,
    pub encodeCodecConfig: CodecConfig,
    pub reserved: [u32; 278],
    pub reserved2: [*mut c_void; 64],
}

/// A preset's configuration, which a session starts from.
#[repr(C)]
pub(crate) struct NV_ENC_PRESET_CONFIG {
    pub version: u32,
    pub reserved: u32,
    pub presetCfg: NV_ENC_CONFIG,
    pub reserved1: [u32; 256],
    pub reserved2: [*mut c_void; 64],
}

/// How to open a session.
#[repr(C)]
pub(crate) struct NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS {
    pub version: u32,
    pub deviceType: c_int,
    pub device: *mut c_void,
    pub reserved: *mut c_void,
    pub apiVersion: u32,
    pub reserved1: [u32; 253],
    pub reserved2: [*mut c_void; 64],
}

/// How to initialize a session's encoder.
#[repr(C)]
pub(crate) struct NV_ENC_INITIALIZE_PARAMS {
    pub version: u32,
    pub encodeGUID: GUID,
    pub presetGUID: GUID,
    pub encodeWidth: u32,
    pub encodeHeight: u32,
    pub darWidth: u32,
    pub darHeight: u32,
    pub frameRateNum: u32,
    pub frameRateDen: u32,
    pub enableEncodeAsync: u32,
    pub enablePTD: u32,
    pub flags: u32,
    pub privDataSize: u32,
    pub reserved: u32,
    pub privData: *mut c_void,
    pub encodeConfig: *mut NV_ENC_CONFIG,
    pub maxEncodeWidth: u32,
    pub maxEncodeHeight: u32,
    pub maxMEHintCountsPerBlock: [[u32; 4]; 2],
    pub tuningInfo: c_int,
    pub bufferFormat: c_int,
    pub numStateBuffers: u32,
    pub outputStatsLevel: c_int,
    pub reserved1: [u32; 284],
    pub reserved2: [*mut c_void; 64],
}

/// A device buffer to register as an input.
#[repr(C)]
pub(crate) struct NV_ENC_REGISTER_RESOURCE {
    pub version: u32,
    pub resourceType: c_int,
    pub width: u32,
    pub height: u32,
    pub pitch: u32,
    pub subResourceIndex: u32,
    pub resourceToRegister: *mut c_void,
    pub registeredResource: *mut c_void,
    pub bufferFormat: c_int,
    pub bufferUsage: c_int,
    pub pInputFencePoint: *mut c_void,
    pub chromaOffset: [u32; 2],
    pub chromaOffsetIn: [u32; 2],
    pub reserved1: [u32; 244],
    pub reserved2: [*mut c_void; 61],
}

/// A registered input to map for one picture.
#[repr(C)]
pub(crate) struct NV_ENC_MAP_INPUT_RESOURCE {
    pub version: u32,
    pub subResourceIndex: u32,
    pub inputResource: *mut c_void,
    pub registeredResource: *mut c_void,
    pub mappedResource: *mut c_void,
    pub mappedBufferFmt: c_int,
    pub reserved1: [u32; 251],
    pub reserved2: [*mut c_void; 63],
}

/// An output buffer to create.
#[repr(C)]
pub(crate) struct NV_ENC_CREATE_BITSTREAM_BUFFER {
    pub version: u32,
    pub size: u32,
    pub memoryHeap: c_int,
    pub reserved: u32,
    pub bitstreamBuffer: *mut c_void,
    pub bitstreamBufferPtr: *mut c_void,
    pub reserved1: [u32; 58],
    pub reserved2: [*mut c_void; 64],
}

/// One picture to encode. The codec's per-picture parameters and what
/// follows them are left zero.
#[repr(C)]
pub(crate) struct NV_ENC_PIC_PARAMS {
    pub version: u32,
    pub inputWidth: u32,
    pub inputHeight: u32,
    pub inputPitch: u32,
    pub encodePicFlags: u32,
    pub frameIdx: u32,
    pub inputTimeStamp: u64,
    pub inputDuration: u64,
    pub inputBuffer: *mut c_void,
    pub outputBitstream: *mut c_void,
    pub completionEvent: *mut c_void,
    pub bufferFmt: c_int,
    pub pictureStruct: c_int,
    pub pictureType: c_int,
    pub rest: [u64; 410],
}

/// A finished picture's bitstream, while it is locked. What follows the
/// picture type is not read.
#[repr(C)]
pub(crate) struct NV_ENC_LOCK_BITSTREAM {
    pub version: u32,
    /// `doNotWait` is bit 0.
    pub flags: u32,
    pub outputBitstream: *mut c_void,
    pub sliceOffsets: *mut u32,
    pub frameIdx: u32,
    pub hwEncodeStatus: u32,
    pub numSlices: u32,
    pub bitstreamSizeInBytes: u32,
    pub outputTimeStamp: u64,
    pub outputDuration: u64,
    pub bitstreamBufferPtr: *mut c_void,
    pub pictureType: c_int,
    pub rest: [u32; 369],
}

zeroed!(
    NV_ENC_RC_PARAMS,
    CodecConfig,
    NV_ENC_CONFIG,
    NV_ENC_PRESET_CONFIG,
    NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
    NV_ENC_INITIALIZE_PARAMS,
    NV_ENC_REGISTER_RESOURCE,
    NV_ENC_MAP_INPUT_RESOURCE,
    NV_ENC_CREATE_BITSTREAM_BUFFER,
    NV_ENC_PIC_PARAMS,
    NV_ENC_LOCK_BITSTREAM,
    NV_ENCODE_API_FUNCTION_LIST,
);

type Encoder = *mut c_void;

/// The session functions NVENC hands out, of which this crate names those
/// it calls; the rest keep their places.
#[repr(C)]
pub(crate) struct NV_ENCODE_API_FUNCTION_LIST {
    pub version: u32,
    pub reserved: u32,
    unused0: [*mut c_void; 11],
    pub nvEncInitializeEncoder: Option<
        unsafe extern "C" fn(Encoder, *mut NV_ENC_INITIALIZE_PARAMS) -> NVENCSTATUS,
    >,
    unused1: [*mut c_void; 2],
    pub nvEncCreateBitstreamBuffer: Option<
        unsafe extern "C" fn(Encoder, *mut NV_ENC_CREATE_BITSTREAM_BUFFER) -> NVENCSTATUS,
    >,
    pub nvEncDestroyBitstreamBuffer:
        Option<unsafe extern "C" fn(Encoder, *mut c_void) -> NVENCSTATUS>,
    pub nvEncEncodePicture:
        Option<unsafe extern "C" fn(Encoder, *mut NV_ENC_PIC_PARAMS) -> NVENCSTATUS>,
    pub nvEncLockBitstream:
        Option<unsafe extern "C" fn(Encoder, *mut NV_ENC_LOCK_BITSTREAM) -> NVENCSTATUS>,
    pub nvEncUnlockBitstream:
        Option<unsafe extern "C" fn(Encoder, *mut c_void) -> NVENCSTATUS>,
    unused2: [*mut c_void; 6],
    pub nvEncMapInputResource: Option<
        unsafe extern "C" fn(Encoder, *mut NV_ENC_MAP_INPUT_RESOURCE) -> NVENCSTATUS,
    >,
    pub nvEncUnmapInputResource:
        Option<unsafe extern "C" fn(Encoder, *mut c_void) -> NVENCSTATUS>,
    pub nvEncDestroyEncoder: Option<unsafe extern "C" fn(Encoder) -> NVENCSTATUS>,
    unused3: [*mut c_void; 1],
    pub nvEncOpenEncodeSessionEx: Option<
        unsafe extern "C" fn(
            *mut NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS,
            *mut Encoder,
        ) -> NVENCSTATUS,
    >,
    pub nvEncRegisterResource: Option<
        unsafe extern "C" fn(Encoder, *mut NV_ENC_REGISTER_RESOURCE) -> NVENCSTATUS,
    >,
    pub nvEncUnregisterResource:
        Option<unsafe extern "C" fn(Encoder, *mut c_void) -> NVENCSTATUS>,
    unused4: [*mut c_void; 5],
    pub nvEncGetLastErrorString: Option<unsafe extern "C" fn(Encoder) -> *const c_char>,
    unused5: [*mut c_void; 1],
    pub nvEncGetEncodePresetConfigEx: Option<
        unsafe extern "C" fn(
            Encoder,
            GUID,
            GUID,
            c_int,
            *mut NV_ENC_PRESET_CONFIG,
        ) -> NVENCSTATUS,
    >,
    unused6: [*mut c_void; 3],
    reserved2: [*mut c_void; 275],
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<GUID>() == 16);
    assert!(size_of::<NV_ENC_RC_PARAMS>() == 128);
    assert!(offset_of!(NV_ENC_RC_PARAMS, averageBitRate) == 20);
    assert!(offset_of!(NV_ENC_RC_PARAMS, vbvInitialDelay) == 32);
    assert!(offset_of!(NV_ENC_RC_PARAMS, flags) == 36);
    assert!(offset_of!(NV_ENC_RC_PARAMS, minQP) == 40);
    assert!(offset_of!(NV_ENC_RC_PARAMS, lookaheadDepth) == 90);
    assert!(offset_of!(NV_ENC_RC_PARAMS, multiPass) == 100);
    assert!(offset_of!(NV_ENC_RC_PARAMS, lookaheadLevel) == 112);
    assert!(offset_of!(NV_ENC_RC_PARAMS, reserved1) == 124);
    assert!(size_of::<CodecConfig>() == 1792);
    assert!(size_of::<NV_ENC_CONFIG>() == 3584);
    assert!(offset_of!(NV_ENC_CONFIG, gopLength) == 20);
    assert!(offset_of!(NV_ENC_CONFIG, frameIntervalP) == 24);
    assert!(offset_of!(NV_ENC_CONFIG, frameFieldMode) == 32);
    assert!(offset_of!(NV_ENC_CONFIG, rcParams) == 40);
    assert!(offset_of!(NV_ENC_CONFIG, encodeCodecConfig) == 168);
    assert!(offset_of!(NV_ENC_CONFIG, reserved) == 1960);
    assert!(offset_of!(NV_ENC_CONFIG, reserved2) == 3072);
    assert!(size_of::<NV_ENC_PRESET_CONFIG>() == 5128);
    assert!(offset_of!(NV_ENC_PRESET_CONFIG, presetCfg) == 8);
    assert!(offset_of!(NV_ENC_PRESET_CONFIG, reserved1) == 3592);
    assert!(offset_of!(NV_ENC_PRESET_CONFIG, reserved2) == 4616);
    assert!(size_of::<NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS>() == 1552);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, device) == 8);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, apiVersion) == 24);
    assert!(offset_of!(NV_ENC_OPEN_ENCODE_SESSION_EX_PARAMS, reserved2) == 1040);
    assert!(size_of::<NV_ENC_INITIALIZE_PARAMS>() == 1800);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeGUID) == 4);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeWidth) == 36);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, frameRateNum) == 52);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, enablePTD) == 64);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, privData) == 80);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, encodeConfig) == 88);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, maxEncodeWidth) == 96);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, maxMEHintCountsPerBlock) == 104);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, tuningInfo) == 136);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, bufferFormat) == 140);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, outputStatsLevel) == 148);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, reserved1) == 152);
    assert!(offset_of!(NV_ENC_INITIALIZE_PARAMS, reserved2) == 1288);
    assert!(size_of::<NV_ENC_REGISTER_RESOURCE>() == 1536);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, pitch) == 16);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, resourceToRegister) == 24);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, registeredResource) == 32);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, bufferFormat) == 40);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, pInputFencePoint) == 48);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, chromaOffset) == 56);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, reserved1) == 72);
    assert!(offset_of!(NV_ENC_REGISTER_RESOURCE, reserved2) == 1048);
    assert!(size_of::<NV_ENC_MAP_INPUT_RESOURCE>() == 1544);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, registeredResource) == 16);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mappedResource) == 24);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, mappedBufferFmt) == 32);
    assert!(offset_of!(NV_ENC_MAP_INPUT_RESOURCE, reserved2) == 1040);
    assert!(size_of::<NV_ENC_CREATE_BITSTREAM_BUFFER>() == 776);
    assert!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, memoryHeap) == 8);
    assert!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, bitstreamBuffer) == 16);
    assert!(offset_of!(NV_ENC_CREATE_BITSTREAM_BUFFER, reserved2) == 264);
    assert!(size_of::<NV_ENC_PIC_PARAMS>() == 3360);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, encodePicFlags) == 16);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, inputTimeStamp) == 24);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, inputBuffer) == 40);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, outputBitstream) == 48);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, bufferFmt) == 64);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, pictureStruct) == 68);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, pictureType) == 72);
    assert!(offset_of!(NV_ENC_PIC_PARAMS, rest) == 80);
    assert!(size_of::<NV_ENC_LOCK_BITSTREAM>() == 1544);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputBitstream) == 8);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, frameIdx) == 24);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstreamSizeInBytes) == 36);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, outputTimeStamp) == 40);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, bitstreamBufferPtr) == 56);
    assert!(offset_of!(NV_ENC_LOCK_BITSTREAM, pictureType) == 64);
    assert!(size_of::<NV_ENCODE_API_FUNCTION_LIST>() == 2552);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncInitializeEncoder) == 96);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncCreateBitstreamBuffer) == 120);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyBitstreamBuffer) == 128);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncEncodePicture) == 136);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncLockBitstream) == 144);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnlockBitstream) == 152);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncMapInputResource) == 208);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnmapInputResource) == 216);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncDestroyEncoder) == 224);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncOpenEncodeSessionEx) == 240);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncRegisterResource) == 248);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncUnregisterResource) == 256);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetLastErrorString) == 304);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, nvEncGetEncodePresetConfigEx) == 320);
    assert!(offset_of!(NV_ENCODE_API_FUNCTION_LIST, reserved2) == 352);
};

library! {
    /// NVENC's entry points, from the driver.
    pub(crate) struct Nvenc in "libnvidia-encode.so.1" {
        NvEncodeAPIGetMaxSupportedVersion = "NvEncodeAPIGetMaxSupportedVersion": fn(*mut u32) -> NVENCSTATUS;
        NvEncodeAPICreateInstance = "NvEncodeAPICreateInstance": fn(*mut NV_ENCODE_API_FUNCTION_LIST) -> NVENCSTATUS;
    }
}
