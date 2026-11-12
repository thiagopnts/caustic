//! SRT in, MoQ out: encoders publish MPEG-TS to UDP 6000 by stream id, and
//! MoQ viewers watch it on UDP 4443: stream id `cam1` is the hang broadcast
//! `live/cam1.hang`. The server makes a certificate of its own for
//! `localhost`; `RUST_LOG=info` logs its fingerprint, which browsers pin.
//!
//! ```text
//! RUST_LOG=info cargo run -p caustic --example srt_to_moq
//! ffmpeg -re -i clip.ts -c copy -f mpegts 'srt://127.0.0.1:6000?streamid=cam1'
//! ```

mod support;

use caustic::broadcast::{Disconnect, Hub, HubConfig};
use caustic::runtime::{Supervisor, route};
use caustic::srt::waveguide::SrtListener;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let hub = Hub::new(HubConfig {
        disconnect: Disconnect::Keep,
        ..HubConfig::default()
    });
    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    runtime.ingest(
        SrtListener::bind("[::]:6000".parse()?, caustic::srt::default_config()),
        route::stream_id("live/"),
        support::demux,
        &hub,
    );
    // Viewers get every broadcast of the hub, each track a hang rendition
    // that follows the PMT. MoQ publishers can bring theirs in too.
    caustic::moq::waveguide::serve(&mut runtime, support::moq_server("[::]:4443")?, &hub);
    runtime.run().await?;
    Ok(())
}
