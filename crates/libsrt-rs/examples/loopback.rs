//! Run a native SRT caller and listener over loopback.

mod support;

use std::time::Duration;

use libsrt_rs::{Listener, default_config, dial};
use tokio::net::UdpSocket;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();

    let mut cfg = default_config();
    cfg.linger = Duration::from_secs(1);
    let socket = UdpSocket::bind("127.0.0.1:0").await?;
    let mut listener = Listener::bind(socket, cfg.clone())?;
    let addr = listener.local_addr();
    let socket = UdpSocket::bind("127.0.0.1:0").await?;
    let (caller, accepted) = tokio::join!(dial(socket, addr, &cfg), listener.accept());
    let caller = caller?;
    let accepted = accepted?;

    caller.write(b"native SRT loopback").await?;
    let received = tokio::time::timeout(Duration::from_secs(5), accepted.read())
        .await?
        .ok_or_else(|| std::io::Error::other("connection closed before delivery"))?;
    log::info!("received {} bytes over native SRT", received.len());
    caller.close().await;
    accepted.close().await;
    Ok(())
}
