//! UDP multiplexer: connections share one socket and receive packets by
//! destination socket ID.

use std::collections::HashMap;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::{Arc, Mutex};

use tokio::net::UdpSocket;
use tokio::sync::mpsc;

use crate::packet::Packet;

/// Default Maximum Segment Size (MTU − IP − UDP headers).
pub const DEFAULT_MSS: usize = 1500;

/// A boxed, `Send` future borrowing its transport for `'a` — the object-safe
/// return shape for [`PacketTransport`]'s async methods (`async fn` in a trait
/// is not dyn-compatible).
pub type BoxFut<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

/// An async datagram transport backing a [`Mux`]. Implemented for Tokio's
/// [`UdpSocket`]; custom transports can use
/// [`dial_packet_conn`](crate::dial_packet_conn),
/// [`Listener::listen_packet_conn`](super::Listener::listen_packet_conn), or
/// [`dial_rendezvous_packet_conn`](crate::dial_rendezvous_packet_conn).
///
/// Boxed futures allow the transport to be shared as `Arc<dyn PacketTransport>`.
/// Dropping its last owner releases the underlying socket.
pub trait PacketTransport: Send + Sync + 'static {
    /// Receives a datagram into `buf`, returning its length and source address.
    fn recv_from<'a>(
        &'a self,
        buf: &'a mut [u8],
    ) -> BoxFut<'a, io::Result<(usize, SocketAddr)>>;

    /// Sends `buf` as a datagram to `target`, returning the bytes sent.
    fn send_to<'a>(
        &'a self,
        buf: &'a [u8],
        target: SocketAddr,
    ) -> BoxFut<'a, io::Result<usize>>;

    /// The local address the transport is bound to.
    fn local_addr(&self) -> io::Result<SocketAddr>;
}

impl PacketTransport for UdpSocket {
    fn recv_from<'a>(
        &'a self,
        buf: &'a mut [u8],
    ) -> BoxFut<'a, io::Result<(usize, SocketAddr)>> {
        Box::pin(UdpSocket::recv_from(self, buf))
    }

    fn send_to<'a>(
        &'a self,
        buf: &'a [u8],
        target: SocketAddr,
    ) -> BoxFut<'a, io::Result<usize>> {
        Box::pin(UdpSocket::send_to(self, buf, target))
    }

    fn local_addr(&self) -> io::Result<SocketAddr> {
        UdpSocket::local_addr(self)
    }
}

/// Multiplexes multiple SRT connections over a single UDP socket. A background
/// task reads datagrams and dispatches them by destination socket ID; packets
/// addressed to socket 0 (handshakes) go to the handshake channel.
pub struct Mux {
    socket: Arc<dyn PacketTransport>,
    conns: Arc<Mutex<HashMap<u32, mpsc::Sender<Packet>>>>,
    /// Handle to the spawned [`read_loop`], aborted on drop so the task and its
    /// transport socket are released when the last `Arc<Mux>` goes away.
    read_task: tokio::task::JoinHandle<()>,
}

impl Mux {
    /// Creates a mux over a tokio UDP `socket` (the default transport), spawning
    /// its read loop. Returns the mux and the receiver for handshake
    /// (socket-ID-0) packets.
    pub fn new(socket: UdpSocket, mss: usize) -> (Arc<Mux>, mpsc::Receiver<Packet>) {
        Mux::with_transport(Arc::new(socket), mss)
    }

    /// Creates a mux over an arbitrary [`PacketTransport`] (the custom-transport
    /// entry point), spawning its read loop. Returns the mux and the receiver
    /// for handshake (socket-ID-0) packets.
    pub fn with_transport(
        socket: Arc<dyn PacketTransport>,
        mss: usize,
    ) -> (Arc<Mux>, mpsc::Receiver<Packet>) {
        let mss = if mss == 0 { DEFAULT_MSS } else { mss };
        let conns: Arc<Mutex<HashMap<u32, mpsc::Sender<Packet>>>> = Arc::default();
        let (handshake_tx, handshake_rx) = mpsc::channel(128);

        let read_task =
            tokio::spawn(read_loop(socket.clone(), mss, conns.clone(), handshake_tx));

        let mux = Arc::new(Mux {
            socket,
            conns,
            read_task,
        });

        (mux, handshake_rx)
    }

    /// Registers a connection; packets whose destination is `socket_id` are
    /// delivered to the returned receiver.
    pub fn register(&self, socket_id: u32) -> mpsc::Receiver<Packet> {
        let (tx, rx) = mpsc::channel(256);
        self.conns.lock().unwrap().insert(socket_id, tx);
        rx
    }

    /// Removes a connection from the dispatch table.
    pub fn unregister(&self, socket_id: u32) {
        self.conns.lock().unwrap().remove(&socket_id);
    }

    /// Marshals and sends a packet to its header address.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(level = "trace", skip_all, fields(
            destination_socket_id = pkt.header.destination_socket_id,
            payload_bytes = pkt.data.len()
        ))
    )]
    pub async fn send(&self, pkt: &Packet) -> io::Result<()> {
        let addr = pkt.header.addr.ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "packet has no address")
        })?;
        let buf = pkt.marshal_to();
        self.socket.send_to(&buf, addr).await?;
        Ok(())
    }

    /// The local address of the underlying socket.
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }
}

impl Drop for Mux {
    fn drop(&mut self) {
        // The read task owns a transport clone, so abort it to release the socket.
        // Cancellation is asynchronous: returning from Drop does not guarantee
        // immediate port reuse. Joining here could deadlock a single-thread runtime.
        self.read_task.abort();
    }
}

/// Reads datagrams and dispatches them until the transport errors (e.g. on close).
async fn read_loop(
    socket: Arc<dyn PacketTransport>,
    mss: usize,
    conns: Arc<Mutex<HashMap<u32, mpsc::Sender<Packet>>>>,
    handshake_tx: mpsc::Sender<Packet>,
) {
    let mut buf = vec![0u8; mss];
    loop {
        let (n, addr) = match socket.recv_from(&mut buf).await {
            Ok(v) => v,
            Err(error) => {
                ::log::warn!("datagram receive loop stopped: {error}");
                return;
            }
        };
        let pkt = match Packet::parse(&buf[..n], Some(addr)) {
            Ok(pkt) => pkt,
            Err(error) => {
                ::log::debug!(
                    "discarding malformed datagram: peer={addr} bytes={n} error={error}"
                );
                continue;
            }
        };

        let dest = pkt.header.destination_socket_id;
        ::log::trace!("received datagram: peer={addr} socket_id={dest} bytes={n}");
        if dest == 0 {
            // Handshake packet — drop if the listener is not keeping up.
            if handshake_tx.try_send(pkt).is_err() {
                ::log::trace!("discarding datagram: handshake queue unavailable");
            }
            continue;
        }

        // Clone the sender out of the lock, then deliver without holding it.
        let tx = conns.lock().unwrap().get(&dest).cloned();
        if let Some(tx) = tx {
            if tx.try_send(pkt).is_err() {
                ::log::trace!(
                    "discarding datagram: socket_id={dest} receive queue unavailable"
                );
            }
        } else {
            ::log::trace!("discarding datagram: socket_id={dest} is not registered");
        }
    }
}
