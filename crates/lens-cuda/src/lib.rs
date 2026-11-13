//! CUDA for the caustic framework: pictures in GPU memory, decoded on NVDEC
//! and encoded on NVENC, with the NVIDIA driver loaded at run time.
//!
//! A [`Device`] opens a GPU. On it, a [`Decoder`] turns H.264, H.265, and
//! AV1 frames into `Picture<Cuda>`s, NV12 or P010 in device memory, and an
//! [`Encoder`] turns NV12 pictures into H.264 or H.265 frames, complete with
//! their configuration records. [`Upload`] and [`Download`] copy pictures
//! between system and device memory, and the copy shows in the pipeline's
//! type: a `Picture<Cuda>` does not go where a `Picture<Host>` is expected.
//!
//! A device's stages are not `Send`, as GPU work is bound to the thread
//! that sets it up: build them on a worker of their own with
//! [`isolate_with`](lumen::stage::isolate_with). Frames go in and out of it,
//! and pictures stay on the GPU between its stages:
//!
//! ```no_run
//! use lens_cuda::{Decoder, Device, Encoder, EncoderConfig};
//! use lumen::codec::{H264, H265};
//! use lumen::frame::Frame;
//! use lumen::stage::{Stage, isolate_with};
//! use lumen::time::FrameRate;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! // H.265 in, H.264 out, at 6 Mbit/s, decoded and encoded on GPU 0.
//! let config = EncoderConfig::new(6_000_000, Some(FrameRate::FPS_29_97));
//! let (mut transcode, worker) = isolate_with(
//!     "gpu0",
//!     move || {
//!         let device = Device::open(0).expect("a CUDA device");
//!         let decode = Decoder::<H265>::new(&device).expect("NVDEC");
//!         let encode = Encoder::<H264>::new(&device, config).expect("NVENC");
//!         decode.then(encode)
//!     },
//!     Vec::<Frame<H264>>::new(),
//!     8,
//! )?;
//! # let frames: Vec<Frame<H265>> = Vec::new();
//! for frame in frames {
//!     transcode.push(frame, &mut Vec::new());
//! }
//! drop(transcode);
//! let h264 = worker.join().expect("the worker not to panic");
//! # drop(h264);
//! # Ok(())
//! # }
//! ```
//!
//! Nothing here links against CUDA: the driver's `libcuda.so.1`,
//! `libnvcuvid.so.1`, and `libnvidia-encode.so.1` are loaded when the first
//! device opens, so the crate builds anywhere, and [`Device::open`] says so
//! where there is no NVIDIA driver. Device buffers, contexts, and streams
//! are open to other CUDA code, such as an inference runtime, through
//! [`CudaBuffer`] and [`Device`].
//!
//! Stages of other kinds build on [`kernel`], CUDA C compiled at run time
//! with NVRTC for the device, and on [`ops`]:
//! - pictures sampled into tensors, and tensors blended back;
//! - ten-bit pictures turned to eight.
//!
//! They work on [`DeviceMemory`], or on another library's buffers through
//! [`DeviceBytes`], and write pictures of their own through [`Blank`].
//!
//! # Features
//!
//! - `tracing`: spans around each picture decoded, encoded, and copied.
//!
//! Diagnostics use `log`; applications configure the logger.

#![deny(unsafe_op_in_unsafe_fn)]

mod decode;
mod device;
mod encode;
mod error;
pub mod kernel;
mod memory;
pub mod ops;
mod sys;

pub use decode::{AnyDecoder, Decodable, Decoder};
pub use device::Device;
pub use encode::{Encodable, Encoder, EncoderConfig, Latency, Preset};
pub use error::Error;
pub use memory::{
    Blank, Cuda, CudaBuffer, DeviceBytes, DeviceMemory, Download, Plain, Rows, Slice,
    Upload, copy_rows, read, write, zero,
};

/// Keeps [`Decodable`] and [`Encodable`] to the codecs NVIDIA's engines
/// handle.
mod sealed {
    pub trait Sealed {}

    impl Sealed for lumen::codec::H264 {}
    impl Sealed for lumen::codec::H265 {}
    impl Sealed for lumen::codec::Av1 {}
}
