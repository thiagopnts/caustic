//! Wan 2.1's networks, as ONNX graphs built from their checkpoints.
//!
//! - [`vae`]: the causal 3D autoencoder between frames and latents, which
//!   DreamID-V and Wan 2.2's Animate share.
//! - [`dit`]: the diffusion transformer, which predicts how a noisy latent
//!   moves towards a clean one.

pub mod dit;
pub mod vae;
