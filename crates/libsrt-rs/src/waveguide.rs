//! SRT inputs for the waveguide runtime over native libsrt: a listener whose
//! callers publish, and a caller that pulls from a remote listener.
//!
//! ```no_run
//! use bdtss::framing::TsDemux;
//! use libsrt_rs::waveguide::SrtListener;
//! use radiant::{Hub, HubConfig};
//! use waveguide::{Shutdown, Supervisor, route};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let hub = Hub::new(HubConfig::default());
//! let mut runtime = Supervisor::new(Shutdown::new());
//! runtime.ingest(
//!     SrtListener::bind("[::]:6000".parse()?, libsrt_rs::default_config()),
//!     route::stream_id("live/"),
//!     |publisher| TsDemux::new().continuing(publisher.tracks()),
//!     &hub,
//! );
//! runtime.run().await?;
//! # Ok(())
//! # }
//! ```

use std::collections::VecDeque;
use std::io;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr};
use std::time::Duration;

use ::waveguide::{Dialer, Incoming, Input, SessionInfo};
use bytes::Bytes;
use tokio::net::UdpSocket;

use crate::{Config, Conn, HandshakeError, Listener, bind_udp, dial, parse_stream_id};

/// How long the listener pauses after a failed handshake, so a misbehaving
/// peer cannot spin it.
const RETRY: Duration = Duration::from_millis(200);
/// Messages taken per read of a connection.
const BATCH: usize = 64;

/// An SRT listener whose callers publish: an input for
/// `Supervisor::ingest`.
///
/// Its socket binds on its input's reactor, when the runtime starts, so the
/// connections it accepts run there too. A caller's stream id routes its
/// session; with the access control syntax, such as
/// `#!::r=live/cam1,m=publish`, the resource does.
pub struct SrtListener {
    config: Config,
    socket: Socket,
    listener: Option<Listener>,
}

enum Socket {
    Address(SocketAddr),
    Bound(std::net::UdpSocket),
    Taken,
}

impl SrtListener {
    /// A listener that binds `address` when its runtime starts.
    pub fn bind(address: SocketAddr, config: Config) -> Self {
        Self {
            config,
            socket: Socket::Address(address),
            listener: None,
        }
    }

    /// A listener on a socket already bound, such as one on port 0 whose
    /// address a caller needs before the runtime starts.
    pub fn from_std(socket: std::net::UdpSocket, config: Config) -> Self {
        Self {
            config,
            socket: Socket::Bound(socket),
            listener: None,
        }
    }

    /// The listener, bound on first use.
    fn listener(&mut self) -> io::Result<&mut Listener> {
        if self.listener.is_none() {
            let socket = match std::mem::replace(&mut self.socket, Socket::Taken) {
                Socket::Address(address) => bind_udp(address, &self.config)?,
                Socket::Bound(socket) => {
                    socket.set_nonblocking(true)?;
                    UdpSocket::from_std(socket)?
                }
                Socket::Taken => {
                    return Err(io::Error::other("the SRT listener failed to bind"));
                }
            };
            let listener =
                Listener::bind(socket, self.config.clone()).map_err(io_error)?;
            log::info!("SRT listener bound on {}", listener.local_addr());
            self.listener = Some(listener);
        }
        Ok(self.listener.as_mut().expect("bound above"))
    }
}

impl ::waveguide::Listener for SrtListener {
    type Input = SrtInput;

    async fn accept(&mut self) -> io::Result<Incoming<SrtInput>> {
        let listener = self.listener()?;
        loop {
            match listener.accept().await {
                Ok(conn) => {
                    let info = SessionInfo {
                        stream_id: resource(conn.stream_id()),
                        peer: conn.peer_addr(),
                    };
                    return Ok(Incoming {
                        info,
                        input: SrtInput::new(conn),
                    });
                }
                Err(HandshakeError::ListenerClosed) => {
                    return Err(io::Error::new(
                        io::ErrorKind::ConnectionAborted,
                        "the SRT listener's socket closed",
                    ));
                }
                Err(error) => {
                    log::warn!("an SRT handshake failed: {error}");
                    tokio::time::sleep(RETRY).await;
                }
            }
        }
    }
}

/// An SRT caller that pulls a stream from a remote listener: an input for
/// `Supervisor::pull`. Each dial binds a new socket on its input's reactor,
/// and the configuration's `stream_id` asks for the stream.
pub struct SrtCaller {
    remote: SocketAddr,
    config: Config,
}

impl SrtCaller {
    /// A caller of the listener at `remote`.
    pub fn new(remote: SocketAddr, config: Config) -> Self {
        Self { remote, config }
    }
}

impl Dialer for SrtCaller {
    type Input = SrtInput;

    async fn dial(&mut self) -> io::Result<SrtInput> {
        let any = match self.remote {
            SocketAddr::V4(_) => SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)),
            SocketAddr::V6(_) => SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0)),
        };
        let socket = bind_udp(any, &self.config)?;
        let conn = dial(socket, self.remote, &self.config)
            .await
            .map_err(io_error)?;
        Ok(SrtInput::new(conn))
    }
}

/// An SRT connection's messages, each a chunk.
pub struct SrtInput {
    conn: Conn,
    messages: VecDeque<Vec<u8>>,
    batch: Vec<Vec<u8>>,
}

impl SrtInput {
    fn new(conn: Conn) -> Self {
        Self {
            conn,
            messages: VecDeque::new(),
            batch: Vec::with_capacity(BATCH),
        }
    }
}

impl Input for SrtInput {
    async fn read(&mut self) -> io::Result<Option<Bytes>> {
        if self.messages.is_empty() {
            if self.conn.read_batch(&mut self.batch, BATCH).await == 0 {
                return Ok(None);
            }
            self.messages.extend(self.batch.drain(..));
        }
        Ok(self.messages.pop_front().map(Bytes::from))
    }

    async fn close(self) {
        self.conn.close().await;
    }
}

/// The resource a stream id names: the `r` key of the access control
/// syntax, or the whole id.
fn resource(stream_id: &str) -> String {
    parse_stream_id(stream_id)
        .map_or_else(|| stream_id.to_string(), |info| info.resource_name)
}

fn io_error(error: HandshakeError) -> io::Error {
    match error {
        HandshakeError::Io(error) => error,
        other => io::Error::other(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_ids_route_by_their_resource() {
        assert_eq!(resource("live/cam1"), "live/cam1");
        assert_eq!(resource("#!::r=live/cam1,m=publish"), "live/cam1");
        assert_eq!(resource(""), "");
    }
}
