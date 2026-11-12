//! Why a runtime stopped.

use std::io;

use radiant::PublishError;

/// Why [`Supervisor::run`](crate::Supervisor::run) failed. An input that
/// fails shuts the runtime down, and `run` returns the first failure.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum RunError {
    /// An input's reactor thread could not start.
    #[error("input {input} could not start: {source}")]
    Spawn {
        /// The input.
        input: String,
        /// The thread or runtime error.
        #[source]
        source: io::Error,
    },
    /// An input failed, such as a listener that could not bind or a file
    /// that could not be read.
    #[error("input {input} failed: {source}")]
    Input {
        /// The input.
        input: String,
        /// The I/O error.
        #[source]
        source: io::Error,
    },
    /// An input could not publish its broadcast.
    #[error("input {input} could not publish: {source}")]
    Publish {
        /// The input.
        input: String,
        /// Why the hub refused it.
        #[source]
        source: PublishError,
    },
    /// An input's reactor panicked.
    #[error("input {input} panicked")]
    Panicked {
        /// The input.
        input: String,
    },
}

/// How an input's reactor ended, before the supervisor names it.
#[derive(Debug)]
pub(crate) enum Failure {
    Io(io::Error),
    Publish(PublishError),
}

impl From<io::Error> for Failure {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<PublishError> for Failure {
    fn from(error: PublishError) -> Self {
        Self::Publish(error)
    }
}
