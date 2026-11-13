use std::path::PathBuf;

/// What goes wrong reading checkpoints and running diffusion models.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// A file cannot be read.
    #[error("cannot read {path}: {source}")]
    Read {
        /// The file.
        path: PathBuf,
        /// Why.
        source: std::io::Error,
    },
    /// A checkpoint is not as PyTorch or safetensors write one.
    #[error("{path} is not a checkpoint diffract reads: {message}")]
    Checkpoint {
        /// The file.
        path: PathBuf,
        /// What is wrong with it.
        message: String,
    },
    /// A network cannot take frames or latents of a size or number, or
    /// device memory cannot hold them.
    #[error("{0}")]
    Shape(String),
    /// The GPU failed.
    #[error(transparent)]
    Cuda(#[from] lens_cuda::Error),
    /// ONNX Runtime refused a network's graph, or failed to run it.
    #[error(transparent)]
    Model(#[from] retina::Error),
    /// A checkpoint lacks a tensor a network needs, or holds it in another
    /// shape.
    #[error("{path}: {message}")]
    Weights {
        /// The file.
        path: PathBuf,
        /// Which tensor, and what is wrong.
        message: String,
    },
}
