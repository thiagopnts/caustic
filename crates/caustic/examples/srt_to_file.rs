//! SRT in, file out: records `live/cam1`, which an encoder publishes to UDP
//! 6000 as stream id `cam1`, frame for frame, across reconnects, until
//! Ctrl-C.
//!
//! ```text
//! cargo run -p caustic --example srt_to_file -- cam1.ts
//! ffmpeg -re -i clip.ts -c copy -f mpegts 'srt://127.0.0.1:6000?streamid=cam1'
//! ```

mod support;

use caustic::broadcast::{Disconnect, Hub, HubConfig};
use caustic::runtime::{FileOutput, Supervisor, route};
use caustic::srt::waveguide::SrtListener;
use caustic::ts::framing::TsMux;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let path = support::arg(1, "cam1.ts");
    // The broadcast outlives each session, so one recording spans them, on
    // one timeline.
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
    // It holds the broadcast from its first frame and reads every one.
    runtime.write("live/cam1", FileOutput::create(path), TsMux::new, &hub);
    runtime.run().await?;
    Ok(())
}
