//! SRT in, SRT out: a relay. Encoders publish MPEG-TS to UDP 6000 and
//! players ask for it on UDP 7000, by stream id: `cam1` is `live/cam1`
//! both ways.
//!
//! ```text
//! cargo run -p caustic --example srt_to_srt
//! ffmpeg -re -i clip.ts -c copy -f mpegts 'srt://127.0.0.1:6000?streamid=cam1'
//! ffplay 'srt://127.0.0.1:7000?streamid=cam1'
//! ```

mod support;

use caustic::broadcast::{Disconnect, Hub, HubConfig};
use caustic::runtime::{Supervisor, route};
use caustic::srt::waveguide::SrtListener;
use caustic::ts::framing::TsMux;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    // An encoder that reconnects takes its broadcast back, players and all.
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
    // Each player gets a TS mux of its own, from the broadcast's newest
    // groups.
    runtime.serve(
        SrtListener::bind("[::]:7000".parse()?, caustic::srt::default_config()),
        route::stream_id("live/"),
        TsMux::new,
        &hub,
    );
    runtime.run().await?;
    Ok(())
}
