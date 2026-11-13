//! The caustic media framework: live video in and out over SRT, MPEG-TS
//! files, and MoQ, as typed tracks on one exact timeline.
//!
//! A pipeline runs from inputs, through broadcasts, to outputs. An input's
//! bytes go through a chain of stages fused on the thread that reads them,
//! typically a TS demux and the codec parsers behind it, and come out as
//! track events, which a hub's broadcast fans out. Outputs read broadcasts
//! and write them out through a TS mux, to SRT or to files, or publish them
//! as MoQ broadcasts. Tracks follow their source's table, the PMT or the
//! MoQ catalog, and each broadcast keeps one timeline across reconnects.
//!
//! This crate gathers the framework's crates under descriptive paths:
//!
//! | Path | Crate | What it holds |
//! |---|---|---|
//! | [`time`], [`timecode`], [`codec`], [`frame`], [`meta`], [`picture`], [`track`], [`stage`], [`timeline`] | `lumen` | Exact time and frame rates, timecode, codecs, frames and their metadata, pictures, tracks, fused stages, and the rebase timeline |
//! | [`broadcast`] | `radiant` | Broadcasts, the hub, track selection, and the interleave |
//! | [`runtime`] | `waveguide` | Inputs, outputs, and the supervisor that runs them |
//! | [`parse`] | `cleave` | H.264, H.265, AV1, and AAC parsers, with timecode and captions |
//! | [`ts`] | `bdtss` | The MPEG-TS demux and mux, and inputs paced by their PCRs |
//! | [`scte35`] | `beacon` | SCTE-35 cues |
//! | [`captions`] | `insubs` | CEA-608/708 captions and teletext subtitles |
//! | `srt` | `surto` | SRT in pure Rust, with the `srt` feature |
//! | `libsrt` | `libsrt-rs` | SRT over native libsrt, with the same API, with the `libsrt` feature |
//! | `moq` | `refract` | MoQ through moq-dev's crates, with the `moq` feature |
//! | `gpu::cuda` | `lens-cuda` | NVDEC decoding, NVENC encoding, pictures in GPU memory, and kernels on them, with the `cuda` feature |
//! | `vision` | `retina` | ONNX models on GPU pictures, and face detection, recognition, swapping, and restoration as stages, with the `vision` feature |
//!
//! Encoders publish over SRT, players ask for broadcasts over SRT, MoQ
//! viewers get every broadcast, and one is recorded:
//!
//! ```no_run
//! # #[cfg(all(feature = "srt", feature = "moq"))]
//! # async fn run(moq: caustic::moq::moq_tokio::Server) -> Result<(), Box<dyn std::error::Error>> {
//! use caustic::broadcast::{Disconnect, Hub, HubConfig, Publisher};
//! use caustic::runtime::{FileOutput, Shutdown, Supervisor, route};
//! use caustic::srt::waveguide::SrtListener;
//! use caustic::ts::framing::{TsDemux, TsMux};
//!
//! // An encoder that reconnects takes its broadcast back, readers and all.
//! let hub = Hub::new(HubConfig {
//!     disconnect: Disconnect::Keep,
//!     ..HubConfig::default()
//! });
//! let mut runtime = Supervisor::new(Shutdown::new());
//! // Stream id `#!::r=cam1,m=publish` publishes `live/cam1`.
//! runtime.ingest(
//!     SrtListener::bind("[::]:6000".parse()?, caustic::srt::default_config()),
//!     route::stream_id("live/"),
//!     |publisher: &Publisher| TsDemux::new().continuing(publisher.tracks()),
//!     &hub,
//! );
//! // Stream id `#!::r=cam1,m=request` plays it.
//! runtime.serve(
//!     SrtListener::bind("[::]:7000".parse()?, caustic::srt::default_config()),
//!     route::stream_id("live/"),
//!     TsMux::new,
//!     &hub,
//! );
//! caustic::moq::waveguide::serve(&mut runtime, moq, &hub);
//! runtime.write("live/cam1", FileOutput::create("cam1.ts"), TsMux::new, &hub);
//! runtime.run().await?;
//! # Ok(())
//! # }
//! # fn main() {}
//! ```
//!
//! The crate's examples cover every input against every output, and the
//! READMEs of the crates underneath describe each in full.
//!
//! # Features
//!
//! - `srt` (default): `srt`, SRT listeners and callers for the runtime, in
//!   pure Rust.
//! - `moq` (default): `moq`, MoQ servers and clients for the runtime, and
//!   the adapters between broadcasts and moq-dev's.
//! - `libsrt`: `libsrt`, the same SRT listeners and callers over native
//!   libsrt, which it links.
//! - `cuda`: `gpu::cuda`, decoding on NVDEC and encoding on NVENC, with
//!   pictures in GPU memory. The NVIDIA driver is loaded at run time, so it
//!   builds anywhere.
//! - `vision`: `vision`, models run with ONNX Runtime on GPU pictures, and
//!   face models, InsightFace's, AlphaFace, and GFPGAN, as stages; ONNX
//!   Runtime is loaded at run time too. It implies `cuda`.
//! - `serde`: serialization for the TS, SCTE-35, and caption types.
//! - `tracing`: spans from every crate underneath.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

pub use lumen::{codec, frame, meta, picture, stage, time, timecode, timeline, track};

/// Broadcasts, the hub, track selection, and the interleave: `radiant`.
#[doc(inline)]
pub use radiant as broadcast;

/// Inputs, outputs, and the supervisor that runs them: `waveguide`.
#[doc(inline)]
pub use waveguide as runtime;

/// H.264, H.265, AV1, and AAC parsers, with timecode and captions:
/// `cleave`.
#[doc(inline)]
pub use cleave as parse;

/// The MPEG-TS demux and mux, and inputs paced by their PCRs: `bdtss`.
#[doc(inline)]
pub use bdtss as ts;

/// SCTE-35 cues: `beacon`.
#[doc(inline)]
pub use beacon as scte35;

/// CEA-608/708 captions and teletext subtitles: `insubs`.
#[doc(inline)]
pub use insubs as captions;

/// SRT in pure Rust: `surto`.
#[cfg(feature = "srt")]
#[doc(inline)]
pub use surto as srt;

/// SRT over native libsrt, with the same API as `srt`: `libsrt-rs`.
#[cfg(feature = "libsrt")]
#[doc(inline)]
pub use libsrt_rs as libsrt;

/// MoQ through moq-dev's crates: `refract`.
#[cfg(feature = "moq")]
#[doc(inline)]
pub use refract as moq;

/// ONNX models on GPU pictures, and face detection, recognition, swapping,
/// and restoration as stages: `retina`.
#[cfg(feature = "vision")]
#[doc(inline)]
pub use retina as vision;

/// Pictures in GPU memory, and the hardware that decodes and encodes them.
#[cfg(feature = "cuda")]
pub mod gpu {
    /// NVDEC decoding, NVENC encoding, and pictures in CUDA memory, with
    /// the NVIDIA driver loaded at run time: `lens-cuda`.
    #[doc(inline)]
    pub use lens_cuda as cuda;
}
