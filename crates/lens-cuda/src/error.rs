//! Why a CUDA operation failed.

/// Why the GPU could not be used, or a call to it failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A library of the NVIDIA driver could not be loaded: there is no
    /// driver, or it is too old to have the function.
    #[error("cannot load {library}: {message}")]
    Load {
        /// The library, such as `libcuda.so.1`.
        library: &'static str,
        /// What the loader said.
        message: String,
    },
    /// A CUDA driver or NVDEC call failed.
    #[error("{call} failed: {name} ({code})")]
    Cuda {
        /// The function.
        call: &'static str,
        /// Its `CUresult`.
        code: i32,
        /// The result's name, such as `CUDA_ERROR_OUT_OF_MEMORY`.
        name: String,
    },
    /// An NVENC call failed.
    #[error("{call} failed with NVENC status {code}: {message}")]
    Nvenc {
        /// The function.
        call: &'static str,
        /// Its `NVENCSTATUS`.
        code: i32,
        /// What the session said about it, if anything.
        message: String,
    },
    /// The system has no CUDA device of this ordinal.
    #[error("no CUDA device {ordinal}: the system has {count}")]
    NoDevice {
        /// The device asked for.
        ordinal: usize,
        /// How many there are.
        count: usize,
    },
    /// CUDA C did not compile, or NVRTC failed.
    #[error("{module} did not compile: {log}")]
    Compile {
        /// The module's name.
        module: String,
        /// What NVRTC said.
        log: String,
    },
    /// The GPU cannot do what was asked, such as decode a codec, a chroma
    /// format, or a size.
    #[error("unsupported: {0}")]
    Unsupported(String),
}
