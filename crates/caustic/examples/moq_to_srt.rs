//! MoQ in, SRT out: pulls a relay's broadcasts and serves them to SRT
//! players on UDP 7000 by stream id: the hang broadcast `cam1.hang` under
//! the relay URL's path is stream id `cam1`.
//!
//! ```text
//! cargo run -p caustic --example moq_to_srt -- https://relay.example.com/anon
//! ffplay 'srt://127.0.0.1:7000?streamid=cam1'
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::{Supervisor, route};
use caustic::srt::waveguide::SrtListener;
use caustic::ts::framing::TsMux;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let relay = support::arg(1, "https://relay.example.com/anon").parse()?;
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    // Each hang catalog goes through a track table, as a PMT does, and
    // video decode times come back from the reorder depth the SPS declares.
    caustic::moq::waveguide::pull(&mut runtime, support::moq_client()?, relay, &hub);
    runtime.serve(
        SrtListener::bind("[::]:7000".parse()?, caustic::srt::default_config()),
        route::stream_id(""),
        TsMux::new,
        &hub,
    );
    runtime.run().await?;
    Ok(())
}
