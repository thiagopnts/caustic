//! Video diffusion on caustic's GPU pictures: Wan's networks, built as ONNX
//! graphs straight from their checkpoints and run with ONNX Runtime on a
//! lens-cuda device.
//!
//! [`checkpoint`] reads the weights as PyTorch and safetensors store them,
//! one tensor at a time, so a checkpoint of several gigabytes never sits in
//! memory whole.
//! [`wan`] builds the networks from them, and [`unipc`] samples with them.
//! [`dreamid`] puts them together as DreamID-V's face swap, a stage.
//!
//! # Features
//!
//! - `tracing`: spans around the work on each window of frames.
//!
//! Diagnostics use `log`; applications configure the logger.

pub mod checkpoint;
pub mod dreamid;
mod error;
pub mod unipc;
pub mod wan;

pub use error::Error;
