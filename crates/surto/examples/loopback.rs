//! End-to-end SRT over loopback: a listener and a caller in one process.
//!
//! Run with `cargo run --example loopback`. The caller dials the listener,
//! sends a handful of messages, and the server reads them back — exercising the
//! full handshake + reliable-transport path over a real UDP socket pair.

mod support;

use std::time::Duration;

use surto::{Listener, default_config, dial};
use tokio::net::UdpSocket;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();

    // File-transfer mode: no TSBPD delivery delay, so messages arrive promptly.
    let mut cfg = default_config();
    cfg.trans_type = surto::config::TransType::File;

    // --- Listener (server) ---
    let lsock = UdpSocket::bind("127.0.0.1:0").await?;
    let mut listener = Listener::bind(lsock, cfg.clone())?;
    let server_addr = listener.local_addr();
    log::info!("listening on {server_addr}");

    let server = tokio::spawn(async move {
        let conn = listener.accept().await.expect("accept");
        log::info!("server: connection accepted");
        let mut received = 0;
        while let Some(msg) = conn.read().await {
            log::trace!("server: received {} bytes", msg.len());
            received += 1;
            if received == 5 {
                break;
            }
        }
        let stats = conn.stats().await.expect("stats");
        log::info!(
            "server: received {} packets ({} bytes)",
            stats.recv_packets,
            stats.recv_bytes
        );
    });

    // --- Caller (client) ---
    let csock = UdpSocket::bind("127.0.0.1:0").await?;
    let conn = dial(csock, server_addr, &cfg).await?;
    log::info!("caller: connected");
    for i in 0..5 {
        conn.write(format!("message {i}").as_bytes()).await?;
    }

    // Give the transfer a moment, then report sender stats.
    tokio::time::sleep(Duration::from_millis(200)).await;
    let stats = conn.stats().await.expect("stats");
    log::info!(
        "caller: sent {} packets ({} bytes), RTT={}us",
        stats.sent_packets,
        stats.sent_bytes,
        stats.rtt_us
    );

    server.await?;
    Ok(())
}
