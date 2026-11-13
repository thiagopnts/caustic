//! The CUDA driver API.

use std::ffi::{c_char, c_int, c_uint, c_void};

pub(crate) type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CU_MEMORYTYPE_HOST: c_int = 1;
pub(crate) const CU_MEMORYTYPE_DEVICE: c_int = 2;
pub(crate) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// A copy of a two-dimensional region between host and device memory.
#[repr(C)]
pub(crate) struct CUDA_MEMCPY2D {
    pub srcXInBytes: usize,
    pub srcY: usize,
    pub srcMemoryType: c_int,
    pub srcHost: *const c_void,
    pub srcDevice: CUdeviceptr,
    pub srcArray: *mut c_void,
    pub srcPitch: usize,
    pub dstXInBytes: usize,
    pub dstY: usize,
    pub dstMemoryType: c_int,
    pub dstHost: *mut c_void,
    pub dstDevice: CUdeviceptr,
    pub dstArray: *mut c_void,
    pub dstPitch: usize,
    pub WidthInBytes: usize,
    pub Height: usize,
}

zeroed!(CUDA_MEMCPY2D);

#[cfg(target_pointer_width = "64")]
const _: () = {
    use std::mem::{offset_of, size_of};
    assert!(size_of::<CUDA_MEMCPY2D>() == 128);
    assert!(offset_of!(CUDA_MEMCPY2D, srcMemoryType) == 16);
    assert!(offset_of!(CUDA_MEMCPY2D, srcHost) == 24);
    assert!(offset_of!(CUDA_MEMCPY2D, srcPitch) == 48);
    assert!(offset_of!(CUDA_MEMCPY2D, dstMemoryType) == 72);
    assert!(offset_of!(CUDA_MEMCPY2D, dstDevice) == 88);
    assert!(offset_of!(CUDA_MEMCPY2D, dstPitch) == 104);
    assert!(offset_of!(CUDA_MEMCPY2D, Height) == 120);
};

library! {
    /// The CUDA driver API, from the driver.
    pub(crate) struct Driver in "libcuda.so.1" {
        cuInit = "cuInit": fn(c_uint) -> CUresult;
        cuDeviceGetCount = "cuDeviceGetCount": fn(*mut c_int) -> CUresult;
        cuDeviceGet = "cuDeviceGet": fn(*mut CUdevice, c_int) -> CUresult;
        cuDeviceGetName = "cuDeviceGetName": fn(*mut c_char, c_int, CUdevice) -> CUresult;
        cuDeviceGetAttribute = "cuDeviceGetAttribute": fn(*mut c_int, c_int, CUdevice) -> CUresult;
        cuDevicePrimaryCtxRetain = "cuDevicePrimaryCtxRetain": fn(*mut CUcontext, CUdevice) -> CUresult;
        cuDevicePrimaryCtxRelease = "cuDevicePrimaryCtxRelease": fn(CUdevice) -> CUresult;
        cuCtxPushCurrent = "cuCtxPushCurrent_v2": fn(CUcontext) -> CUresult;
        cuCtxPopCurrent = "cuCtxPopCurrent_v2": fn(*mut CUcontext) -> CUresult;
        cuStreamCreate = "cuStreamCreate": fn(*mut CUstream, c_uint) -> CUresult;
        cuStreamDestroy = "cuStreamDestroy_v2": fn(CUstream) -> CUresult;
        cuStreamSynchronize = "cuStreamSynchronize": fn(CUstream) -> CUresult;
        cuStreamWaitEvent = "cuStreamWaitEvent": fn(CUstream, CUevent, c_uint) -> CUresult;
        cuEventCreate = "cuEventCreate": fn(*mut CUevent, c_uint) -> CUresult;
        cuEventDestroy = "cuEventDestroy_v2": fn(CUevent) -> CUresult;
        cuEventRecord = "cuEventRecord": fn(CUevent, CUstream) -> CUresult;
        cuMemAllocPitch = "cuMemAllocPitch_v2": fn(*mut CUdeviceptr, *mut usize, usize, usize, c_uint) -> CUresult;
        cuMemFree = "cuMemFree_v2": fn(CUdeviceptr) -> CUresult;
        cuMemcpy2DAsync = "cuMemcpy2DAsync_v2": fn(*const CUDA_MEMCPY2D, CUstream) -> CUresult;
        cuMemAlloc = "cuMemAlloc_v2": fn(*mut CUdeviceptr, usize) -> CUresult;
        cuMemcpyHtoDAsync = "cuMemcpyHtoDAsync_v2": fn(CUdeviceptr, *const c_void, usize, CUstream) -> CUresult;
        cuMemcpyDtoHAsync = "cuMemcpyDtoHAsync_v2": fn(*mut c_void, CUdeviceptr, usize, CUstream) -> CUresult;
        cuMemsetD8Async = "cuMemsetD8Async": fn(CUdeviceptr, u8, usize, CUstream) -> CUresult;
        cuModuleLoadData = "cuModuleLoadData": fn(*mut CUmodule, *const c_void) -> CUresult;
        cuModuleUnload = "cuModuleUnload": fn(CUmodule) -> CUresult;
        cuModuleGetFunction = "cuModuleGetFunction": fn(*mut CUfunction, CUmodule, *const c_char) -> CUresult;
        cuLaunchKernel = "cuLaunchKernel": fn(
            CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream,
            *mut *mut c_void, *mut *mut c_void,
        ) -> CUresult;
        cuGetErrorName = "cuGetErrorName": fn(CUresult, *mut *const c_char) -> CUresult;
    }
}
