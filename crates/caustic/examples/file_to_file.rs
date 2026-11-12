//! File in, file out: remuxes a transport stream through caustic, frame for
//! frame. Its tracks are demuxed, parsed, and rebased onto one timeline,
//! then muxed again with the source's PIDs.
//!
//! ```text
//! cargo run -p caustic --example file_to_file -- in.ts out.ts
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::{FileInput, FileOutput, Shutdown, Supervisor};
use caustic::ts::framing::TsMux;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let (input, output) = (support::arg(1, "in.ts"), support::arg(2, "out.ts"));
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(Shutdown::new());
    // The file is read as fast as the output takes it, which reads every
    // frame of the broadcast.
    runtime.read("files/remux", FileInput::new(input), support::demux, &hub);
    runtime.write("files/remux", FileOutput::create(output), TsMux::new, &hub);
    // Both end by themselves, and so does the runtime.
    runtime.run().await?;
    Ok(())
}
