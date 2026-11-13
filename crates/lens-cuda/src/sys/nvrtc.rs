//! NVRTC, the CUDA toolkit's runtime compiler.

use std::ffi::{c_char, c_int};

use super::cuda::CUresult;

pub(crate) type nvrtcResult = c_int;
pub(crate) type nvrtcProgram = *mut std::ffi::c_void;

pub(crate) const NVRTC_SUCCESS: nvrtcResult = 0;

// The type names `library!` refers to.
const _: CUresult = 0;

library! {
    /// NVRTC, from the CUDA 13 toolkit.
    pub(crate) struct Nvrtc in "libnvrtc.so.13" {
        nvrtcCreateProgram = "nvrtcCreateProgram": fn(
            *mut nvrtcProgram, *const c_char, *const c_char, c_int,
            *const *const c_char, *const *const c_char,
        ) -> nvrtcResult;
        nvrtcCompileProgram = "nvrtcCompileProgram": fn(nvrtcProgram, c_int, *const *const c_char) -> nvrtcResult;
        nvrtcGetProgramLogSize = "nvrtcGetProgramLogSize": fn(nvrtcProgram, *mut usize) -> nvrtcResult;
        nvrtcGetProgramLog = "nvrtcGetProgramLog": fn(nvrtcProgram, *mut c_char) -> nvrtcResult;
        nvrtcGetCUBINSize = "nvrtcGetCUBINSize": fn(nvrtcProgram, *mut usize) -> nvrtcResult;
        nvrtcGetCUBIN = "nvrtcGetCUBIN": fn(nvrtcProgram, *mut c_char) -> nvrtcResult;
        nvrtcDestroyProgram = "nvrtcDestroyProgram": fn(*mut nvrtcProgram) -> nvrtcResult;
        nvrtcGetErrorString = "nvrtcGetErrorString": fn(nvrtcResult) -> *const c_char;
    }
}
