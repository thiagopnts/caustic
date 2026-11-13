//! The driver's C APIs, loaded at run time: the CUDA driver API, NVDEC's
//! parser and decoder, and NVENC.
//!
//! The declarations are transcribed from NVIDIA's Video Codec SDK 13.0
//! headers, as FFmpeg's nv-codec-headers ship them. Each struct's size and
//! the offsets of the fields read or written are asserted at compile time
//! against what a C compiler gives for those headers on 64-bit Linux, where
//! the driver's `libcuda.so.1`, `libnvcuvid.so.1`, and
//! `libnvidia-encode.so.1` live.

#![allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    clippy::upper_case_acronyms
)]

/// Declares a library's functions, and loads them once per process.
macro_rules! library {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident in $file:literal {
            $( $field:ident = $symbol:literal: fn($($arg:ty),* $(,)?) -> $ret:ty; )+
        }
    ) => {
        $(#[$meta])*
        $vis struct $name {
            $( pub(crate) $field: unsafe extern "C" fn($($arg),*) -> $ret, )+
            _library: ::libloading::Library,
        }

        impl $name {
            /// Loads the library and every function above, or says what is
            /// missing.
            fn load() -> Result<Self, String> {
                // SAFETY: loading the driver's own library runs its
                // initializers, as loading it does for any of its users.
                let library = unsafe { ::libloading::Library::new($file) }
                    .map_err(|error| error.to_string())?;
                $(
                    // SAFETY: the symbol has this signature in NVIDIA's
                    // headers, and the library outlives the pointer: it is
                    // kept with it, in a static that is never dropped.
                    let $field = unsafe {
                        *library
                            .get::<unsafe extern "C" fn($($arg),*) -> $ret>(
                                concat!($symbol, "\0").as_bytes(),
                            )
                            .map_err(|error| error.to_string())?
                    };
                )+
                Ok(Self { $($field,)+ _library: library })
            }

            /// The library, loaded once per process.
            pub(crate) fn get() -> Result<&'static Self, $crate::Error> {
                static LOADED: ::std::sync::OnceLock<Result<$name, String>> =
                    ::std::sync::OnceLock::new();
                LOADED
                    .get_or_init(Self::load)
                    .as_ref()
                    .map_err(|message| $crate::Error::Load {
                        library: $file,
                        message: message.clone(),
                    })
            }
        }
    };
}

/// Implements `Default` as all zeros for NVIDIA's structs, whose fields a
/// caller leaves alone must be zero.
macro_rules! zeroed {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl Default for $ty {
                fn default() -> Self {
                    // SAFETY: every field is an integer, an array of them, a
                    // raw pointer, or an optional function pointer, for all
                    // of which zero is a valid value.
                    unsafe { ::std::mem::zeroed() }
                }
            }
        )+
    };
}

pub(crate) mod cuda;
pub(crate) mod cuvid;
pub(crate) mod nvenc;
pub(crate) mod nvrtc;
