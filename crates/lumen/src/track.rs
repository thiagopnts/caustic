//! Track descriptions, the multiplexed [`TrackEvent`] stream, and
//! [`TrackTable`], which keeps a stream in step with a source's own track
//! table.

use std::fmt;

use crate::codec::{AnyFrame, AudioParams, Codec, CodecParams, Kind, VideoParams};
use crate::frame::Frame;
use crate::stage::Emit;
use crate::time::Timescale;

/// Identifies a track within one stream: stable across a source's
/// reconnects, derived from the PID or the MoQ track name.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct TrackId(pub u32);

impl fmt::Display for TrackId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// The dynamic description of one track.
#[derive(Clone, PartialEq, Debug)]
pub struct TrackInfo {
    /// The track's identity.
    pub id: TrackId,
    /// Codec, and its configuration once known.
    pub params: CodecParams,
    /// The timescale its frames are stamped in.
    pub timescale: Timescale,
    /// The track this one was extracted from.
    pub parent: Option<TrackId>,
    /// The language: a BCP 47 tag, or the ISO 639-2 code a TS source
    /// declares (`eng`, where BCP 47 has `en`).
    pub language: Option<String>,
}

impl TrackInfo {
    /// A configured `C` track.
    pub fn new<C: Codec>(id: TrackId, config: C::Config, timescale: Timescale) -> Self {
        Self::with_params(id, C::params(Some(config)), timescale)
    }

    /// A `C` track its source declares before its configuration is known: a
    /// PMT entry before its first parameter sets arrive.
    pub fn declared<C: Codec>(id: TrackId, timescale: Timescale) -> Self {
        Self::with_params(id, C::params(None), timescale)
    }

    fn with_params(id: TrackId, params: CodecParams, timescale: Timescale) -> Self {
        Self {
            id,
            params,
            timescale,
            parent: None,
            language: None,
        }
    }

    /// Marks this track as derived from `parent`.
    pub fn derived_from(mut self, parent: TrackId) -> Self {
        self.parent = Some(parent);
        self
    }

    /// Sets the language.
    pub fn with_language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// The track kind.
    pub fn kind(&self) -> Kind {
        self.params.kind()
    }

    /// Whether this is a `C` track, configured or not.
    pub fn is<C: Codec>(&self) -> bool {
        C::is(&self.params)
    }

    /// The typed configuration, when this is a configured `C` track.
    pub fn config<C: Codec>(&self) -> Option<&C::Config> {
        C::config(&self.params)
    }

    /// Picture properties, for any configured video codec.
    pub fn video(&self) -> Option<&VideoParams> {
        self.params.video()
    }

    /// Sound properties, for any configured audio codec.
    pub fn audio(&self) -> Option<&AudioParams> {
        self.params.audio()
    }
}

/// The multiplexed output of a demuxer and the input of a muxer: track
/// changes and frames of every track, in stream order.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum TrackEvent {
    /// A track is present. Announcing an id again updates its description
    /// in place (same codec) or replaces it (another codec). A description
    /// without a configuration never erases a known one.
    Added(TrackInfo),
    /// The source ended a track.
    Removed(TrackId),
    /// A frame of a track.
    Frame(TrackId, AnyFrame),
    /// The source broke off and resumed, as after a reconnect: every
    /// track's timeline may jump before its next frame, including tracks
    /// that only appear afterwards.
    Discontinuity,
}

impl TrackEvent {
    /// A frame event for a typed frame.
    pub fn frame<C: Codec>(track: TrackId, frame: Frame<C>) -> Self {
        Self::Frame(track, C::into_any(frame))
    }
}

/// The tracks a source declares in a table of its own (a PMT, a MoQ
/// catalog), turned into track events.
///
/// Each version of the table becomes the events that move a stream to it:
/// `Removed` for tracks it no longer lists, then `Added` for new or changed
/// ones. An unchanged table produces nothing, so repetitions (a PMT every
/// 100 ms) cost a comparison. Keep one table for the life of a stream, not a
/// connection: a publisher that reconnects with another layout is then
/// reconciled against what it declared before, exactly like a version
/// change.
#[derive(Clone, Debug, Default)]
pub struct TrackTable {
    tracks: Vec<TrackInfo>,
}

impl TrackTable {
    /// A table that already lists `tracks`: a new session of a stream
    /// continuing an earlier one's, whose first version is reconciled
    /// against them.
    pub fn with_tracks(tracks: Vec<TrackInfo>) -> Self {
        Self { tracks }
    }

    /// Applies a new version of the table.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(tracks = tracks.len()))
    )]
    pub fn apply(&mut self, tracks: Vec<TrackInfo>, out: &mut impl Emit<TrackEvent>) {
        for old in &self.tracks {
            if !tracks.iter().any(|track| track.id == old.id) {
                log::debug!("track {} left the table", old.id);
                out.emit(TrackEvent::Removed(old.id));
            }
        }
        for track in &tracks {
            if self.tracks.iter().find(|old| old.id == track.id) != Some(track) {
                log::debug!("track {} declared as {}", track.id, track.params.name());
                out.emit(TrackEvent::Added(track.clone()));
            }
        }
        self.tracks = tracks;
    }

    /// The tracks the latest version lists.
    pub fn tracks(&self) -> &[TrackInfo] {
        &self.tracks
    }
}
