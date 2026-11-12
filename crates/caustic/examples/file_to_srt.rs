//! File in, SRT out: plays a recording out live, at the pace of its PCRs,
//! to a remote SRT listener. Ctrl-C stops it once the file is over.
//!
//! ```text
//! ffplay 'srt://127.0.0.1:9000?mode=listener'
//! cargo run -p caustic --example file_to_srt -- clip.ts 127.0.0.1:9000
//! ```

mod support;

use caustic::broadcast::{Hub, HubConfig};
use caustic::runtime::{Backoff, FileInput, Supervisor};
use caustic::srt::waveguide::SrtCaller;
use caustic::ts::framing::TsMux;
use caustic::ts::waveguide::Paced;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let path = support::arg(1, "clip.ts");
    let destination = support::arg(2, "127.0.0.1:9000").parse()?;
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    // Each chunk of the file waits for its PCR, so the broadcast runs at
    // the pace it was recorded at.
    runtime.read(
        "files/clip",
        Paced::new(FileInput::new(path)),
        support::demux,
        &hub,
    );
    // The push dials whenever the broadcast is live, and again after a
    // failure, waiting longer each time.
    runtime.push(
        "files/clip",
        SrtCaller::new(destination, caustic::srt::default_config()),
        Backoff::default(),
        TsMux::new,
        &hub,
    );
    runtime.run().await?;
    Ok(())
}
