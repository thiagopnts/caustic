//! File in, MoQ out: plays a recording out live, at the pace of its PCRs,
//! to a MoQ relay, as the hang broadcast `clip.hang` under the relay URL's
//! path. Ctrl-C stops it once the file is over.
//!
//! ```text
//! cargo run -p caustic --example file_to_moq -- clip.ts https://relay.example.com/anon
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::{FileInput, Supervisor};
use caustic::ts::waveguide::Paced;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let path = support::arg(1, "clip.ts");
    let relay = support::arg(2, "https://relay.example.com/anon").parse()?;
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    runtime.read(
        "clip",
        Paced::new(FileInput::new(path)),
        support::demux,
        &hub,
    );
    // Every broadcast of the hub goes to the relay, and a track the PMT
    // drops leaves the hang catalog.
    caustic::moq::waveguide::push(&mut runtime, support::moq_client()?, relay, &hub);
    runtime.run().await?;
    Ok(())
}
