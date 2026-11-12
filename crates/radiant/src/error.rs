//! Why a track could not be found, selected, or created.

use lumen::track::TrackId;

/// Why a track lookup, selection, or creation failed.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum TrackError {
    /// No unclaimed track of this codec is left to select.
    #[error("no unclaimed {codec} track")]
    Missing {
        /// The codec looked for.
        codec: &'static str,
    },
    /// The broadcast has no track with this id.
    #[error("no track {0}")]
    Unknown(TrackId),
    /// The track exists with a different codec.
    #[error("track {track} is {found}, not {expected}")]
    CodecMismatch {
        /// The track.
        track: TrackId,
        /// The codec asked for.
        expected: &'static str,
        /// The track's codec.
        found: &'static str,
    },
}
