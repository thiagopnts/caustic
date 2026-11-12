//! What a runtime reads: inputs, and the listeners and dialers that open
//! them.

use std::future::Future;
use std::io;
use std::net::SocketAddr;

use bytes::Bytes;

/// A session's bytes, such as an SRT connection's messages or a file's
/// contents.
pub trait Input: Send + 'static {
    /// The next chunk, of any size; `None` once the input has ended.
    fn read(&mut self) -> impl Future<Output = io::Result<Option<Bytes>>> + Send;

    /// Ends the input gracefully, as when its session ends or is refused.
    fn close(self) -> impl Future<Output = ()> + Send
    where
        Self: Sized,
    {
        async {}
    }
}

/// What a session says about itself, for routing it to a broadcast.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct SessionInfo {
    /// The stream id it asked for, such as an SRT caller's `streamid`.
    pub stream_id: String,
    /// Where it comes from, when known.
    pub peer: Option<SocketAddr>,
}

/// A session a [`Listener`] accepted.
#[derive(Debug)]
pub struct Incoming<I> {
    /// What the session says about itself.
    pub info: SessionInfo,
    /// Its bytes.
    pub input: I,
}

/// Accepts sessions, such as the publishers that call an SRT listener.
pub trait Listener: Send + 'static {
    /// What a session reads.
    type Input: Input;

    /// The next session. An error ends the listener; failures that do not,
    /// such as a failed handshake, are the listener's to log and retry.
    fn accept(
        &mut self,
    ) -> impl Future<Output = io::Result<Incoming<Self::Input>>> + Send;
}

/// Opens sessions on demand, such as an SRT caller pulling from a remote
/// listener.
pub trait Dialer: Send + 'static {
    /// What a session reads.
    type Input: Input;

    /// A new session.
    fn dial(&mut self) -> impl Future<Output = io::Result<Self::Input>> + Send;
}
