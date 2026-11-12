//! Why a runtime stopped.

use std::io;

use radiant::PublishError;

/// Why [`Supervisor::run`](crate::Supervisor::run) failed. An input or
/// output that fails shuts the runtime down, and `run` returns the first
/// failure.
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
    /// An output failed, such as a file that could not be written or a
    /// listener whose socket closed.
    #[error("output {output} failed: {source}")]
    Output {
        /// The output.
        output: String,
        /// The I/O error.
        #[source]
        source: io::Error,
    },
    /// An input's reactor, or an output's task, panicked.
    #[error("{task} panicked")]
    Panicked {
        /// The input or output, such as `input read files/clip`.
        task: String,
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
