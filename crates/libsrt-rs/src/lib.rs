//! Native libsrt connections with surto's asynchronous networking API.
//!
//! Use a Cargo dependency alias to retain existing `surto::` imports:
//!
//! ```toml
//! surto = { package = "libsrt-rs", version = "0.1" }
//! ```
//!
//! Configuration, message metadata, socket options, and statistics share their
//! definitions with surto. Connections use the system libsrt library.
//! The default `runtime` feature requires libsrt development headers and
//! `pkg-config`; `tracing` enables metadata-only instrumentation.
//!
//! Custom packet transports and manually driven protocol connections are outside
//! the native networking API. Bonded groups and arbitrary peer-error messages
//! are explicitly unsupported. Native statistics fields unavailable from libsrt
//! remain zero; see the crate README for the compatibility limits.

#![deny(unsafe_code)]

pub use surto::{
    Config, StreamIdInfo, buffer, clock, config, congestion, conn, crypto,
    default_config, errors, filter, handshake, msgctrl, packet, parse_stream_id, seq,
    streamid, tsbpd,
};

/// A failure reported by the native transport backend.
pub use surto::errors::BackendError as NativeError;

#[cfg(feature = "runtime")]
pub mod io;
#[cfg(feature = "runtime")]
#[allow(unsafe_code)]
mod native;
#[cfg(feature = "runtime")]
mod reactor;
#[cfg(feature = "waveguide")]
pub mod waveguide;

#[cfg(feature = "runtime")]
pub use io::{
    BoxFut, Conn, ConnRequest, ConnType, Group, GroupMemberData, GroupMode, GroupStats,
    HandshakeError, Listener, MemberStatus, Server, ServerHandle, bind_udp, dial,
    dial_rendezvous,
};
