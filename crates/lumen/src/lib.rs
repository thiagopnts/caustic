//! The media vocabulary of the caustic framework.
//!
//! `lumen` defines what flows through a pipeline and how it is processed:
//!
//! - [`time`]: exact rational timestamps and frame rates, and wrap-around
//!   unwrapping for 33-bit PES and 32-bit RTP clocks.
//! - [`timecode`]: SMPTE timecode, with drop-frame counting.
//! - [`codec`]: the codecs as marker types, their configurations, and the
//!   dynamic views a multiplexed stream needs.
//! - [`frame`] and [`meta`]: compressed frames, and the metadata they carry.
//! - [`picture`]: decoded pictures, typed by the memory they live in.
//! - [`track`]: track descriptions, the multiplexed
//!   [`TrackEvent`](track::TrackEvent) stream, and
//!   [`TrackTable`](track::TrackTable) for sources that declare their tracks.
//! - [`stage`]: synchronous stages that fuse into one call chain.
//! - [`timeline`]: one continuous timeline per broadcast.
//!
//! # A fused ingest chain
//!
//! A per-codec stage and the timeline fuse into one call chain: each event
//! passes through both without a queue in between.
//!
//! ```
//! use bytes::Bytes;
//! use lumen::codec::{Aac, AacConfig, AudioParams};
//! use lumen::frame::{Frame, FrameFlags};
//! use lumen::stage::{Emit, Inline, Stage, map_codec};
//! use lumen::time::{Timescale, Timestamp};
//! use lumen::timeline::{Rebase, RebaseConfig};
//! use lumen::track::{TrackEvent, TrackId, TrackInfo};
//!
//! /// Drops AAC frames known to be damaged.
//! struct DropCorrupt;
//!
//! impl Stage for DropCorrupt {
//!     type In = Frame<Aac>;
//!     type Out = Frame<Aac>;
//!
//!     fn push(&mut self, frame: Frame<Aac>, out: &mut impl Emit<Frame<Aac>>) {
//!         if !frame.flags.contains(FrameFlags::CORRUPT) {
//!             out.emit(frame);
//!         }
//!     }
//! }
//!
//! impl Inline for DropCorrupt {}
//!
//! let mut chain = map_codec::<Aac, _, _>(|_: &TrackInfo| DropCorrupt)
//!     .then(Rebase::new(RebaseConfig::default()));
//!
//! let audio = TrackId(0x101);
//! let config = AacConfig {
//!     audio_specific_config: Bytes::from_static(&[0x11, 0x90]),
//!     audio: AudioParams { sample_rate: 48_000, channels: 2, frame_samples: Some(1_024) },
//! };
//! let mut out = Vec::new();
//! chain.push(TrackEvent::Added(TrackInfo::new::<Aac>(audio, config, Timescale::MPEG)), &mut out);
//!
//! // The source clock reads ten hours in; the broadcast's timeline starts at 1 s.
//! let at = |ticks| Timestamp::new(ticks, Timescale::MPEG);
//! let damaged = Frame::<Aac>::new(at(3_240_000_000), Bytes::new())
//!     .key()
//!     .with_flags(FrameFlags::CORRUPT);
//! chain.push(TrackEvent::frame(audio, damaged), &mut out);
//! let clean = Frame::<Aac>::new(at(3_240_001_920), Bytes::new()).key();
//! chain.push(TrackEvent::frame(audio, clean), &mut out);
//!
//! // The damaged frame never reached the timeline, so the clean one is first.
//! let Some(TrackEvent::Frame(_, frame)) = out.pop() else { unreachable!() };
//! assert_eq!(frame.pts(), at(90_000));
//! assert_eq!(out.len(), 1, "only the announcement came before it");
//! ```
//!
//! # Features
//!
//! - `tracing`: metadata-only spans around rebasing, wire-form building,
//!   track tables, isolated workers, and driven chains.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

pub mod codec;
pub mod frame;
pub mod meta;
pub mod picture;
pub mod stage;
pub mod time;
pub mod timecode;
pub mod timeline;
pub mod track;
