//! The async tokio I/O edge.
//!
//! This is the thin runtime layer over the sans-io [`Connection`](crate::conn)
//! core: a [`Mux`] demultiplexes a shared UDP socket by destination socket ID,
//! and [`Conn`] runs the protocol state machine in a background task, exposing
//! an async `read`/`write` API.
//!
//! Gated behind the default `runtime` feature; disable it for a pure sans-io
//! build.

mod conn;
mod dialer;
mod group;
mod listener;
mod mux;
mod rendezvous;
mod server;
mod sockopt;

#[cfg(test)]
mod tests;

pub use conn::Conn;
pub use dialer::{dial, dial_packet_conn};
pub use group::{Group, GroupMemberData, GroupMode, GroupStats, MemberStatus};
pub use listener::{ConnRequest, Listener};
pub use mux::{BoxFut, DEFAULT_MSS, Mux, PacketTransport};
pub use rendezvous::{dial_rendezvous, dial_rendezvous_packet_conn};
pub use server::{ConnType, Server, ServerHandle};
pub use sockopt::bind_udp;

/// An error establishing an SRT connection (dial or accept).
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum HandshakeError {
    /// The handshake did not complete within the configured timeout.
    #[error("srt: handshake timeout")]
    Timeout,

    /// The peer rejected the connection with the given code.
    #[error("srt: connection rejected (code {0})")]
    Rejected(u32),

    /// The listener's underlying socket closed; no further connections can be
    /// accepted. Terminal, as opposed to a per-handshake [`Protocol`](Self::Protocol)
    /// failure that the accept loop can retry past.
    #[error("srt: listener socket closed")]
    ListenerClosed,

    /// A protocol violation during the handshake.
    #[error("srt: handshake error: {0}")]
    Protocol(&'static str),

    /// The configuration was invalid.
    #[error("srt: invalid connection configuration: {0}")]
    Config(#[from] crate::config::ConfigError),

    /// A socket I/O error.
    #[error("srt: handshake I/O failed: {0}")]
    Io(#[from] std::io::Error),

    /// A handshake-construction error (e.g. RNG failure).
    #[error("srt: failed to construct handshake: {0}")]
    Handshake(#[from] crate::handshake::Error),

    /// A cryptographic error during key-material setup (e.g. bad passphrase, RNG
    /// failure).
    #[error("srt: handshake key-material setup failed: {0}")]
    Crypto(#[from] crate::crypto::Error),

    /// The local and peer packet filters could not be negotiated.
    #[error("srt: packet-filter negotiation failed: {0}")]
    Filter(#[from] crate::filter::Error),
}
