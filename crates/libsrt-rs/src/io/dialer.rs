use std::net::SocketAddr;

use tokio::net::UdpSocket;

use super::{Conn, HandshakeError};
use crate::conn::ConnState;
use crate::native::Socket;
use crate::reactor::Registration;
use crate::{Config, NativeError};

/// Connects to a listener using the supplied bound UDP socket.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(peer = %remote)))]
pub async fn dial(
    socket: UdpSocket,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    connect(socket, remote, config, false).await
}

/// Connects to a peer that is simultaneously dialing this bound UDP socket.
#[cfg_attr(feature = "tracing", tracing::instrument(level = "trace", skip_all, fields(peer = %remote)))]
pub async fn dial_rendezvous(
    socket: UdpSocket,
    remote: SocketAddr,
    config: &Config,
) -> Result<Conn, HandshakeError> {
    connect(socket, remote, config, true).await
}

async fn connect(
    udp: UdpSocket,
    remote: SocketAddr,
    config: &Config,
    rendezvous: bool,
) -> Result<Conn, HandshakeError> {
    let mut config = config.clone();
    config.validate()?;
    let socket = Socket::new(&config)?;
    socket.set_rendezvous(rendezvous)?;
    socket.acquire_udp(udp.into_std()?)?;
    let readiness = Registration::new(socket.id())?;
    if let Err(error) = socket.connect(remote)
        && !super::conn::would_block(&error)
    {
        return Err(handshake_error(&socket, error));
    }
    let connecting = async {
        loop {
            match socket.state() {
                ConnState::Connected => return Ok(()),
                ConnState::Connecting => {
                    if !readiness.writable().await {
                        return Err(failed_connection(&socket));
                    }
                }
                _ => return Err(failed_connection(&socket)),
            }
        }
    };
    tokio::time::timeout(config.conn_timeout, connecting)
        .await
        .map_err(|_| HandshakeError::Timeout)??;
    log::debug!("native connection established: peer={remote}");
    Ok(Conn::from_socket(socket, readiness, &config)?)
}

fn failed_connection(socket: &Socket) -> HandshakeError {
    let reason = socket.reject_reason();
    if reason >= 1000 {
        HandshakeError::Rejected(reason)
    } else {
        HandshakeError::Timeout
    }
}

fn handshake_error(socket: &Socket, error: NativeError) -> HandshakeError {
    match error.code {
        1001 | 6003 => HandshakeError::Timeout,
        1002 | 1004 => failed_connection(socket),
        _ => HandshakeError::Native(error),
    }
}
