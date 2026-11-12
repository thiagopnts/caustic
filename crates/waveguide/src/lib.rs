//! The caustic runtime: inputs that publish broadcasts into a hub, under a
//! supervisor that shuts them down in order.
//!
//! An input is a [`Listener`] whose sessions callers open, such as an SRT
//! listener; a [`Dialer`] that opens its own, such as an SRT caller pulling
//! from a remote server; or a single [`Input`], such as a file. Each runs
//! on a reactor of its own. A session's bytes go through a chain, typically
//! a TS demux, and the track events that come out go to the session's
//! [`Publisher`](radiant::Publisher), which rebases them onto its
//! broadcast's timeline. The [`Hub`](radiant::Hub)'s policies decide who may
//! publish a name and what a publisher's departure does to its broadcast.
//!
//! ```
//! use bdtss::framing::TsDemux;
//! use radiant::{Disconnect, Hub, HubConfig};
//! use waveguide::{FileInput, Shutdown, Supervisor};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let hub = Hub::new(HubConfig {
//!     disconnect: Disconnect::Keep,
//!     ..HubConfig::default()
//! });
//! let mut runtime = Supervisor::new(Shutdown::new());
//! let clip = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
//! runtime.read(
//!     "files/clip",
//!     FileInput::new(clip),
//!     |publisher| TsDemux::new().continuing(publisher.tracks()),
//!     &hub,
//! );
//! tokio::runtime::Runtime::new()?.block_on(runtime.run())?;
//!
//! // The file has ended; its broadcast waits for another session.
//! let broadcast = hub.get("files/clip").expect("kept");
//! let codecs: Vec<_> = broadcast
//!     .catalog()
//!     .borrow()
//!     .tracks
//!     .iter()
//!     .map(|entry| entry.info.params.name())
//!     .collect();
//! assert_eq!(codecs, ["H264", "Aac", "Scte35"]);
//! # Ok(())
//! # }
//! ```
//!
//! SRT listeners and callers come from `surto` and `libsrt-rs`, behind their
//! `waveguide` features.
//!
//! # Features
//!
//! - `tracing`: spans around accept loops, pulls, and sessions, with the
//!   broadcast name.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

mod error;
mod file;
mod input;
pub mod route;
mod shutdown;
mod supervisor;

pub use error::RunError;
pub use file::FileInput;
pub use input::{Dialer, Incoming, Input, Listener, SessionInfo};
pub use shutdown::Shutdown;
pub use supervisor::{Backoff, Supervisor};
