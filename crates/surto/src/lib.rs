//! `surto` — a pure-Rust implementation of the **SRT (Secure Reliable
//! Transport)** protocol.
//!
//! SRT is a UDP-based transport that adds reliability, low-latency live
//! delivery, and encryption on top of an unreliable datagram channel. It is
//! widely used for contribution-grade video transport over the public
//! internet.
//!
//! # Design
//!
//! `surto` has a **sans-I/O protocol core** and an optional **async I/O
//! layer** built on Tokio. The core consumes packets and injected time,
//! leaving sockets and scheduling to its caller. It can drive a blocking
//! socket, an async task, or a deterministic simulation.
//!
//! The core ([`conn::Connection`]) is a poll-based state machine: feed it
//! inbound packets and timer ticks, submit application
//! data, and drain outbound packets — all with time injected as a
//! [`clock::Timestamp`]. The `io` module, behind the default `runtime`
//! feature, drives that core over UDP.
//!
//! # Quick start
//!
//! Send to an SRT listener on `127.0.0.1:6000` with the `runtime` feature:
//!
//! ```no_run
//! # #[cfg(feature = "runtime")]
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! use surto::{default_config, dial};
//! use tokio::net::UdpSocket;
//!
//! let socket = UdpSocket::bind("0.0.0.0:0").await?;
//! let peer = "127.0.0.1:6000".parse()?;
//! let connection = dial(socket, peer, &default_config()).await?;
//! connection.write(b"live data").await?;
//! connection.close().await;
//! # Ok(())
//! # }
//! ```
//!
//! Run `cargo run -p surto --example loopback` for a complete caller and listener.
//!
//! # Layering
//!
//! The core is organised bottom-up: [`seq`]/[`clock`] → [`packet`] →
//! [`crypto`]/[`handshake`]/[`filter`] → [`buffer`]/[`congestion`]/[`tsbpd`] →
//! [`conn`] → `io` (with `runtime`).

#![forbid(unsafe_code)]

pub mod buffer;
pub mod clock;
pub mod config;
pub mod congestion;
pub mod conn;
pub mod crypto;
pub mod errors;
pub mod filter;
pub mod handshake;
#[cfg(feature = "runtime")]
pub mod io;
pub mod msgctrl;
pub mod packet;
pub mod seq;
pub mod streamid;
pub mod tsbpd;
#[cfg(feature = "waveguide")]
pub mod waveguide;

pub use config::{Config, default_config};
#[cfg(feature = "runtime")]
pub use io::{
    BoxFut, Conn, ConnRequest, ConnType, Group, GroupMemberData, GroupMode, GroupStats,
    HandshakeError, Listener, MemberStatus, PacketTransport, Server, ServerHandle,
    bind_udp, dial, dial_packet_conn, dial_rendezvous, dial_rendezvous_packet_conn,
};
pub use streamid::{StreamIdInfo, parse_stream_id};
