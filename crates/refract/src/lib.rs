//! MoQ for the caustic framework: broadcasts published as hang broadcasts
//! over moq-net, and hang broadcasts read back into a hub.
//!
//! This is the only crate where moq-dev's types meet caustic's. It works at
//! the broadcast boundary: caustic's demuxers, track lifecycles, and
//! timeline stay the source of truth, and moq-dev's crates carry what they
//! produce.
//!
//! - [`publish`] writes one broadcast to a `moq_net` broadcast: a hang
//!   catalog of its tracks, through moq-mux, and a moq track per track, its
//!   groups the broadcast's.
//! - [`subscribe`] reads a hang broadcast into a hub's publisher, its
//!   catalog going through a track table as a PMT does.
//! - [`serve`] publishes every broadcast of a hub into a `moq_net` origin,
//!   and [`ingest`] publishes every broadcast an origin announces into a
//!   hub.
//!
//! The conventions are moq-mux's, so moq-dev's tools read what this crate
//! writes and the other way around: the Legacy container, names ending in
//! `.hang`, a reorder delay in each video rendition's `jitter`, and the
//! `mpegts` catalog section for TS PIDs, languages, and the streams carried
//! verbatim, such as SCTE-35. TS PIDs survive a trip through MoQ.
//!
//! ```
//! use radiant::{Hub, HubConfig};
//!
//! # #[tokio::main(flavor = "current_thread")]
//! # async fn main() -> Result<(), refract::Error> {
//! let hub = Hub::new(HubConfig::default());
//! // An origin in process: sessions over the network attach to it, through
//! // moq-tokio for example.
//! let (origin, driver) =
//!     refract::moq_net::origin::Producer::new(refract::moq_net::origin::Config::default());
//! tokio::spawn(refract::moq_net::time::run(driver));
//! tokio::spawn(refract::serve(hub.clone(), origin.clone()));
//! # Ok(())
//! # }
//! ```
//!
//! # Features
//!
//! - `waveguide`: [`waveguide`], MoQ servers and clients for the waveguide
//!   runtime, over moq-tokio's QUIC.
//! - `tracing`: spans from the caustic crates underneath.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

mod error;
mod origin;
mod publish;
mod rendition;
mod subscribe;
#[cfg(feature = "waveguide")]
pub mod waveguide;

pub use error::Error;
pub use origin::{ingest, serve};
pub use publish::publish;
pub use subscribe::subscribe;

pub use hang;
pub use moq_mux;
pub use moq_net;
#[cfg(feature = "waveguide")]
pub use moq_tokio;
