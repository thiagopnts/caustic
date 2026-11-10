//! Tokio networking backed by the native SRT library.

mod conn;
mod dialer;
mod group;
mod listener;
mod server;
mod sockopt;

pub use conn::Conn;
pub use dialer::{dial, dial_rendezvous};
pub use group::{Group, GroupMemberData, GroupMode, GroupStats, MemberStatus};
pub use listener::{ConnRequest, Listener};
pub use server::{ConnType, Server, ServerHandle};
pub use sockopt::bind_udp;

/// A boxed, sendable asynchronous operation.
pub type BoxFut<'a, T> =
    std::pin::Pin<Box<dyn std::future::Future<Output = T> + Send + 'a>>;

/// Default maximum segment size in bytes.
pub const DEFAULT_MSS: usize = 1500;

/// An error establishing an SRT connection.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HandshakeError {
    /// The handshake exceeded its deadline.
    #[error("srt: handshake timeout")]
    Timeout,
    /// The peer rejected the connection.
    #[error("srt: connection rejected (code {0})")]
    Rejected(u32),
    /// The listener can no longer accept connections.
    #[error("srt: listener socket closed")]
    ListenerClosed,
    /// An invalid handshake operation.
    #[error("srt: handshake error: {0}")]
    Protocol(&'static str),
    /// Invalid connection configuration.
    #[error("srt: invalid connection configuration: {0}")]
    Config(#[from] crate::config::ConfigError),
    /// An operating-system I/O error.
    #[error("srt: handshake I/O failed: {0}")]
    Io(#[from] std::io::Error),
    /// A handshake-construction error.
    #[error("srt: failed to construct handshake: {0}")]
    Handshake(#[from] crate::handshake::Error),
    /// A key-material setup error.
    #[error("srt: handshake key-material setup failed: {0}")]
    Crypto(#[from] crate::crypto::Error),
    /// A packet-filter negotiation error.
    #[error("srt: packet-filter negotiation failed: {0}")]
    Filter(#[from] crate::filter::Error),
    /// A native operation failed; includes its numeric error code.
    #[error(transparent)]
    Native(#[from] crate::NativeError),
}
