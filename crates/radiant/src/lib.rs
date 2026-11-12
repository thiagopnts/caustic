//! Typed fan-out for the caustic framework.
//!
//! A broadcast is a set of tracks; each track is a sequence of groups (a GOP,
//! or a run of audio frames), each a sequence of frames shared by every
//! reader. This is the model `moq-net` uses on the wire.
//!
//! - **The writer never blocks.** Each track keeps a bounded ring of groups.
//!   A reader that falls behind skips whole groups instead of stalling the
//!   writer, so one slow consumer degrades only itself.
//! - **Readers see whole groups.** A late joiner starts at the newest group,
//!   a decodable point, and a reader never receives a group with a hole.
//! - **Lag is the reader's choice.** [`Lag::Live`] keeps latency bounded;
//!   [`Lag::Sequential`] drains everything retained; [`Lag::Lossless`]
//!   holds what it has not read, and [`BroadcastWriter::ready`] holds back
//!   sources that wait for it.
//! - **Tracks change only through events.** A source's
//!   [`TrackEvent`](lumen::track::TrackEvent)s add, update, and remove
//!   tracks; nothing times out. Outputs follow the changes through
//!   [`BroadcastReader::tracks`].
//! - **Selection is typed.** [`BroadcastReader::select`] destructures the
//!   catalog into typed readers, checked once.
//! - **Muxers read one stream.** [`BroadcastReader::interleave`] merges the
//!   tracks into track events in decode order, following the catalog.
//!
//! ```
//! use bytes::Bytes;
//! use lumen::codec::{H264, NalUnits};
//! use lumen::frame::Frame;
//! use lumen::stage::Emit;
//! use lumen::time::{Timescale, Timestamp};
//! use lumen::track::{TrackEvent, TrackId, TrackInfo};
//! use radiant::{Config, TrackReader, broadcast};
//!
//! # tokio::runtime::Builder::new_current_thread().build().unwrap().block_on(async {
//! let (mut writer, reader) = broadcast(Config::default());
//!
//! // A demuxer's events go straight in.
//! let video = TrackId(0x100);
//! writer.emit(TrackEvent::Added(TrackInfo::declared::<H264>(video, Timescale::MPEG)));
//! let idr = NalUnits::new(vec![Bytes::from_static(&[0x65, 0x88])]);
//! let keyframe = Frame::<H264>::new(Timestamp::new(0, Timescale::MPEG), idr).key();
//! writer.emit(TrackEvent::frame(video, keyframe));
//!
//! // Readers pick typed tracks out of the catalog.
//! let mut track: TrackReader<H264> = reader.select()?;
//! let delivery = track.next().await.expect("the keyframe");
//! assert_eq!((delivery.group, delivery.index), (0, 0));
//! # Ok::<(), radiant::TrackError>(())
//! # }).unwrap();
//! ```
//!
//! # Features
//!
//! - `tracing`: metadata-only spans around writes, reads, and track
//!   announcements.
//!
//! Diagnostics use `log`; applications configure the logger.

#![forbid(unsafe_code)]

mod broadcast;
mod catalog;
mod error;
mod hub;
mod interleave;
mod select;
mod track;

use std::sync::{Mutex, MutexGuard, PoisonError};

pub use broadcast::{BroadcastReader, BroadcastWriter, Config, TrackHandle, broadcast};
pub use catalog::{Catalog, CatalogEntry, TrackChange, Tracks};
pub use error::{PublishError, TrackError};
pub use hub::{Disconnect, Hub, HubConfig, HubEvent, HubEvents, Publish, Publisher};
pub use interleave::Interleave;
pub use select::{Select, Selection};
pub use track::{Delivery, End, Lag, TrackReader};

/// Locks `mutex`, recovering the data if another thread panicked while
/// holding it: every critical section here leaves the state consistent.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}
