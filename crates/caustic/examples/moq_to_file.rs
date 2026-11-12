//! MoQ in, file out: records a relay's broadcast, frame for frame, as
//! MPEG-TS, with the PIDs its catalog's `mpegts` section gives.
//!
//! ```text
//! cargo run -p caustic --example moq_to_file -- https://relay.example.com/anon cam1 cam1.ts
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::{FileOutput, Supervisor};
use caustic::ts::framing::TsMux;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let relay = support::arg(1, "https://relay.example.com/anon").parse()?;
    let (name, path) = (support::arg(2, "cam1"), support::arg(3, "cam1.ts"));
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    caustic::moq::waveguide::pull(&mut runtime, support::moq_client()?, relay, &hub);
    // The broadcast ends with its MoQ broadcast, and so does the file.
    runtime.write(&name, FileOutput::create(path), TsMux::new, &hub);
    runtime.run().await?;
    Ok(())
}
