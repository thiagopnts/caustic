use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use tokio::net::UdpSocket;

use super::{Conn, HandshakeError};
use crate::Config;
use crate::errors::RejectReason;
use crate::native::Socket;
use crate::reactor::Registration;

/// Incoming handshake metadata supplied to the authorization callback.
#[derive(Clone, Debug)]
pub struct ConnRequest {
    /// Stream identifier advertised by the caller.
    pub stream_id: String,
    /// Remote socket address.
    pub remote_addr: SocketAddr,
    /// Handshake protocol version.
    pub hs_version: u32,
    /// Caller group identifier; zero when not available from native libsrt.
    pub group_id: u32,
    /// Caller group type; zero for an unbonded connection.
    pub group_type: u8,
}

/// An SRT listener backed by a native socket.
pub struct Listener {
    socket: Socket,
    readiness: Registration,
    config: Config,
    local_addr: SocketAddr,
}

impl Listener {
    /// Takes ownership of a bound UDP socket and begins accepting SRT connections.
    pub fn bind(udp: UdpSocket, mut config: Config) -> Result<Self, HandshakeError> {
        config.validate()?;
        let socket = Socket::new(&config)?;
        socket.acquire_udp(udp.into_std()?)?;
        socket.listen()?;
        let local_addr = socket.local_addr()?;
        let readiness = Registration::new(socket.id())?;
        Ok(Self {
            socket,
            readiness,
            config,
            local_addr,
        })
    }

    /// Returns the listener's bound address.
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Installs a handshake callback; `Some(reason)` rejects the caller.
    pub fn set_on_accept(
        &mut self,
        callback: impl FnMut(&ConnRequest) -> Option<RejectReason> + Send + 'static,
    ) {
        let callback = Mutex::new(callback);
        let callback = Arc::new(move |request: ConnRequest| {
            callback.lock().unwrap_or_else(|error| error.into_inner())(&request)
                .map(|reason| reason.0)
        });
        if let Err(error) = self.socket.set_accept_callback(callback) {
            log::error!("cannot install native handshake callback: {error}");
            self.readiness.close();
            self.socket.close();
        }
    }

    /// Waits for a connection. Cancelling the future does not discard an accepted socket.
    #[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(socket_id = self.socket.id())))]
    pub async fn accept(&mut self) -> Result<Conn, HandshakeError> {
        loop {
            match self.socket.accept() {
                Ok(socket) => {
                    let readiness = Registration::new(socket.id())?;
                    return Ok(Conn::from_socket(socket, readiness, &self.config)?);
                }
                Err(error) if super::conn::would_block(&error) => {
                    if !self.readiness.readable().await {
                        return Err(HandshakeError::ListenerClosed);
                    }
                }
                Err(error) if matches!(error.code, 2001 | 2002 | 5004) => {
                    return Err(HandshakeError::ListenerClosed);
                }
                Err(error) => return Err(error.into()),
            }
        }
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        self.readiness.close();
        self.socket.close();
    }
}
