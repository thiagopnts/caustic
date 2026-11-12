//! Why publishing or reading a MoQ broadcast failed.

/// Why a broadcast could not be published to MoQ, or read from it.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// moq-net refused an operation, or a session failed.
    #[error("MoQ: {0}")]
    Net(#[from] moq_net::Error),
    /// moq-mux could not write or read a catalog or a container.
    #[error("MoQ media: {0}")]
    Mux(#[from] moq_mux::Error),
    /// The broadcast to publish has no such track, or not of that codec.
    #[error("broadcast track: {0}")]
    Track(#[from] radiant::TrackError),
    /// The hub would not let a MoQ broadcast in.
    #[error("cannot publish into the hub: {0}")]
    Publish(#[from] radiant::PublishError),
    /// A moq-tokio server or client failed, such as a server whose socket
    /// closed.
    #[cfg(feature = "waveguide")]
    #[error("MoQ transport: {0}")]
    Transport(#[from] moq_tokio::Error),
}
