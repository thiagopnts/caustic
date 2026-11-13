//! Why a model, an image, or a face could not be used.

use std::io;
use std::path::PathBuf;

/// Why something in this crate failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The GPU failed.
    #[error(transparent)]
    Cuda(#[from] lens_cuda::Error),
    /// ONNX Runtime failed: it could not be loaded, refused a model, or a
    /// run failed.
    #[error("ONNX Runtime: {0}")]
    Runtime(String),
    /// A file could not be read.
    #[error("cannot read {path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// Why.
        #[source]
        source: io::Error,
    },
    /// A model is not the one expected, or not what ONNX holds.
    #[error("{path}: {message}")]
    Model {
        /// The model's file.
        path: PathBuf,
        /// What is wrong with it.
        message: String,
    },
    /// An image could not be decoded.
    #[error("cannot decode {path}: {source}")]
    Image {
        /// The image's file.
        path: PathBuf,
        /// Why.
        #[source]
        source: image::ImageError,
    },
    /// A face cannot be worked on, such as one whose landmarks coincide.
    #[error("a face: {0}")]
    Face(String),
    /// An image shows no face.
    #[error("no face in {path}")]
    NoFace {
        /// The image's file.
        path: PathBuf,
    },
}

impl<T> From<ort::Error<T>> for Error {
    fn from(error: ort::Error<T>) -> Self {
        Self::Runtime(error.to_string())
    }
}
