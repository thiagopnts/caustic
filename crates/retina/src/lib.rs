//! Neural networks on caustic's GPU pictures: ONNX models run on a
//! lens-cuda device, and the face models' steps as stages of their own.
//!
//! A [`Model`] is any ONNX model on a device, on its stream, with its inputs
//! and outputs in device memory, where kernels write and read them.
//! [`face`] has face models as parts that stand alone:
//! - SCRFD, which finds faces;
//! - InsightFace's landmarker, which outlines them ([`landmark`]);
//! - ArcFace, which tells who they are;
//! - inswapper, which puts another identity on them;
//! - GFPGAN, which restores them.
//!
//! Its stages chain between a decoder and an encoder.
//!
//! This much needs no GPU: aligning faces to the crops models take
//! ([`align`]), decoding SCRFD's detections ([`scrfd`]), following faces
//! from picture to picture ([`track`]), reading tensors out of ONNX files
//! ([`onnx`]), and the masks faces paste back through ([`mask`]).
//!
//! # Features
//!
//! - `tracing`: spans around each picture a stage works on.
//!
//! Diagnostics use `log`; applications configure the logger.

pub mod align;
mod error;
pub mod face;
pub mod graph;
pub mod landmark;
pub mod mask;
mod model;
pub mod onnx;
pub mod precision;
mod proto;
pub mod scrfd;
pub mod track;

pub use error::Error;
pub use image;
pub use model::{Model, Placement, Tensor};
pub use precision::Precision;
