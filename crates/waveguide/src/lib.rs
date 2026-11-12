//! The caustic runtime: inputs that publish broadcasts into a hub, outputs
//! that write them out, and a supervisor that shuts them down in order.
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
//! An output mirrors an input: a [`Listener`] whose callers receive the
//! broadcasts they ask for, a [`Dialer`] that pushes one to a remote
//! server, or a single [`Output`], such as a file. Each output session
//! reads its broadcast through an interleave, in decode order, and writes it
//! through a mux of its own, typically a TS mux. A file job copies one file
//! into another, frame for frame, however little the broadcast retains:
//!
//! ```
//! use bdtss::framing::{TsDemux, TsMux};
//! use radiant::{Hub, HubConfig};
//! use waveguide::{FileInput, FileOutput, Shutdown, Supervisor};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let hub = Hub::new(HubConfig::default());
//! let mut runtime = Supervisor::new(Shutdown::new());
//! let clip = concat!(env!("CARGO_MANIFEST_DIR"), "/../bdtss/testdata/bbb_clip.ts");
//! # let dir = std::env::temp_dir().join(format!("waveguide-doc-{}", std::process::id()));
//! # std::fs::create_dir_all(&dir)?;
//! # let copy = dir.join("copy.ts");
//! runtime.read(
//!     "job",
//!     FileInput::new(clip),
//!     |publisher| TsDemux::new().continuing(publisher.tracks()),
//!     &hub,
//! );
//! runtime.write("job", FileOutput::create(&copy), TsMux::new, &hub);
//! // The input ends, so does its broadcast, and the output writes it out.
//! tokio::runtime::Runtime::new()?.block_on(runtime.run())?;
//! assert!(std::fs::metadata(&copy)?.len() > 0);
//! # std::fs::remove_dir_all(&dir)?;
//! # Ok(())
//! # }
//! ```
//!
//! SRT listeners and callers come from `surto` and `libsrt-rs`, behind their
//! `waveguide` features.
//!
//! # Features
//!
//! - `tracing`: spans around accept loops, pulls, pushes, and sessions,
//!   with the broadcast name.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

mod error;
mod file;
mod input;
mod output;
pub mod route;
mod shutdown;
mod supervisor;

pub use error::RunError;
pub use file::{FileInput, FileOutput};
pub use input::{Dialer, Incoming, Input, Listener, SessionInfo};
pub use output::Output;
pub use shutdown::Shutdown;
pub use supervisor::{Backoff, Supervisor};
