//! MoQ in, MoQ out: pulls a relay's broadcasts and serves them again from a
//! MoQ server of its own on UDP 4443, which takes publishers' broadcasts in
//! too. `RUST_LOG=info` logs the server's certificate fingerprint, which
//! browsers pin.
//!
//! ```text
//! RUST_LOG=info cargo run -p caustic --example moq_to_moq -- https://relay.example.com/anon
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::Supervisor;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let relay = support::arg(1, "https://relay.example.com/anon").parse()?;
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    // The broadcasts cross the hub as tracks and frames, so they keep their
    // TS PIDs and decode times both ways.
    caustic::moq::waveguide::pull(&mut runtime, support::moq_client()?, relay, &hub);
    caustic::moq::waveguide::serve(&mut runtime, support::moq_server("[::]:4443")?, &hub);
    runtime.run().await?;
    Ok(())
}
