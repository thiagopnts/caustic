//! SRT for the waveguide runtime over native libsrt: a listener whose
//! callers publish, or receive broadcasts, and a caller that pulls from a
//! remote listener, or pushes to one.
//!
//! ```no_run
//! use bdtss::framing::{TsDemux, TsMux};
//! use libsrt_rs::waveguide::{SrtCaller, SrtListener};
//! use radiant::{Hub, HubConfig};
//! use waveguide::{Backoff, Shutdown, Supervisor, route};
//!
//! # async fn run() -> Result<(), Box<dyn std::error::Error>> {
//! let hub = Hub::new(HubConfig::default());
//! let mut runtime = Supervisor::new(Shutdown::new());
//! // Encoders publish `#!::r=live/cam1,m=publish` on one port...
//! runtime.ingest(
//!     SrtListener::bind("[::]:6000".parse()?, libsrt_rs::default_config()),
//!     route::stream_id("live/"),
//!     |publisher| TsDemux::new().continuing(publisher.tracks()),
//!     &hub,
//! );
//! // ...players ask for `#!::r=live/cam1,m=request` on another...
//! runtime.serve(
//!     SrtListener::bind("[::]:7000".parse()?, libsrt_rs::default_config()),
//!     route::stream_id("live/"),
//!     TsMux::new,
//!     &hub,
//! );
//! // ...and the broadcast goes on to a remote listener too.
//! let mut push = libsrt_rs::default_config();
//! push.stream_id = "#!::r=cam1,m=publish".into();
//! runtime.push(
//!     "live/cam1",
//!     SrtCaller::new("192.0.2.7:6000".parse()?, push),
//!     Backoff::default(),
//!     TsMux::new,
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

use ::waveguide::{Dialer, Incoming, Input, Output, SessionInfo};
use bytes::Bytes;
use tokio::net::UdpSocket;

use crate::{Config, Conn, HandshakeError, Listener, bind_udp, dial, parse_stream_id};

/// How long the listener pauses after a failed handshake, so a misbehaving
/// peer cannot spin it.
const RETRY: Duration = Duration::from_millis(200);
/// Messages taken per read of a connection.
const BATCH: usize = 64;
/// A transport packet, and SRT's usual payload: seven of them.
const TS_PACKET: usize = 188;
const PAYLOAD: usize = 7 * TS_PACKET;

/// An SRT listener whose callers open sessions: publishers for
/// `Supervisor::ingest`, or receivers of broadcasts for
/// `Supervisor::serve`.
///
/// Its socket binds when the runtime starts, on its input's reactor, so
/// the connections it accepts run there too, or for `serve`, on the
/// runtime's pool. A caller's stream id routes its session; with the access
/// control syntax, such as `#!::r=live/cam1,m=publish`, the resource does.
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
    type Session = SrtConnection;

    async fn accept(&mut self) -> io::Result<Incoming<SrtConnection>> {
        let message = message_size(&self.config);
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
                        session: SrtConnection::new(conn, message),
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

/// An SRT caller of a remote listener, which pulls a stream from it for
/// `Supervisor::pull`, or pushes one to it for `Supervisor::push`. Each
/// dial binds a new socket, and the configuration's `stream_id` names the
/// stream: `#!::r=cam2,m=request` to pull, `#!::r=cam2,m=publish` to push.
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
    type Session = SrtConnection;

    async fn dial(&mut self) -> io::Result<SrtConnection> {
        let any = match self.remote {
            SocketAddr::V4(_) => SocketAddr::from((Ipv4Addr::UNSPECIFIED, 0)),
            SocketAddr::V6(_) => SocketAddr::from((Ipv6Addr::UNSPECIFIED, 0)),
        };
        let socket = bind_udp(any, &self.config)?;
        let conn = dial(socket, self.remote, &self.config)
            .await
            .map_err(io_error)?;
        Ok(SrtConnection::new(conn, message_size(&self.config)))
    }
}

/// An SRT connection, either way: as an [`Input`], each message it
/// receives is a chunk; as an [`Output`], the chunks it writes go out in
/// messages of whole transport packets, seven to a message unless the
/// configuration's `payload_size` says otherwise.
pub struct SrtConnection {
    conn: Conn,
    messages: VecDeque<Vec<u8>>,
    batch: Vec<Vec<u8>>,
    /// An outgoing message, filling up.
    pending: Vec<u8>,
    message: usize,
}

impl SrtConnection {
    fn new(conn: Conn, message: usize) -> Self {
        Self {
            conn,
            messages: VecDeque::new(),
            batch: Vec::with_capacity(BATCH),
            pending: Vec::new(),
            message,
        }
    }

    async fn send(&self, message: &[u8]) -> io::Result<()> {
        self.conn
            .write(message)
            .await
            .map(drop)
            .map_err(io::Error::other)
    }
}

impl Input for SrtConnection {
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

impl Output for SrtConnection {
    async fn write(&mut self, chunk: Bytes) -> io::Result<()> {
        let mut data = &chunk[..];
        if !self.pending.is_empty() {
            let take = (self.message - self.pending.len()).min(data.len());
            self.pending.extend_from_slice(&data[..take]);
            data = &data[take..];
            if self.pending.len() < self.message {
                return Ok(());
            }
            self.send(&self.pending).await?;
            self.pending.clear();
        }
        let whole = data.len() - data.len() % self.message;
        for message in data[..whole].chunks(self.message) {
            self.send(message).await?;
        }
        self.pending.extend_from_slice(&data[whole..]);
        Ok(())
    }

    async fn close(self) -> io::Result<()> {
        let flushed = if self.pending.is_empty() {
            Ok(())
        } else {
            self.send(&self.pending).await
        };
        self.conn.close().await;
        flushed
    }
}

/// The size of an outgoing message: as many whole transport packets as
/// the payload size holds.
fn message_size(config: &Config) -> usize {
    let payload = usize::try_from(config.payload_size)
        .ok()
        .filter(|&size| size > 0)
        .unwrap_or(PAYLOAD);
    (payload / TS_PACKET).max(1) * TS_PACKET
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

    #[test]
    fn messages_hold_whole_transport_packets() {
        let mut config = crate::default_config();
        assert_eq!(message_size(&config), 1316);
        config.payload_size = 1456;
        assert_eq!(message_size(&config), 1316);
        config.payload_size = 1000;
        assert_eq!(message_size(&config), 940);
        config.payload_size = 100;
        assert_eq!(message_size(&config), 188);
    }
}
