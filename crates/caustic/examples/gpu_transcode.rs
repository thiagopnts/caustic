//! Video transcoded live on the GPU: SRT in, decoded on NVDEC and encoded
//! to H.264 on NVENC between two hubs, SRT and, if asked, a file out. Audio
//! and SCTE-35 cues pass through as they are.
//!
//! ```text
//! cargo run -p caustic --features cuda --example gpu_transcode -- --record out.ts
//! ffmpeg -re -i clip.ts -c copy -f mpegts srt://127.0.0.1:6000
//! ffplay srt://127.0.0.1:7000
//! ```

mod support;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use caustic::broadcast::{Disconnect, Hub, HubConfig, Lag};
use caustic::codec::{H264, Kind, Scte35};
use caustic::gpu::cuda::{AnyDecoder, Device, Encoder, EncoderConfig};
use caustic::runtime::{FileOutput, Supervisor, route};
use caustic::srt::waveguide::SrtListener;
use caustic::stage::{Stage, transcode};
use caustic::timeline::{Rebase, RebaseConfig};
use caustic::ts::framing::TsMux;
use clap::Parser;

/// Transcodes the video of a live transport stream to H.264 on the GPU.
#[derive(Parser)]
struct Args {
    /// Where an encoder pushes its transport stream over SRT.
    #[arg(long, default_value = "[::]:6000")]
    listen: SocketAddr,
    /// Where players pull the transcoded stream over SRT.
    #[arg(long, default_value = "[::]:7000")]
    serve: SocketAddr,
    /// A file to record the transcoded stream to as well.
    #[arg(long)]
    record: Option<PathBuf>,
    /// The CUDA device to transcode on.
    #[arg(long, default_value_t = 0)]
    gpu: usize,
    /// H.264's bitrate, in bits per second.
    #[arg(long, default_value_t = 6_000_000)]
    bitrate: u32,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    support::init_logging();
    let args = Args::parse();
    // Sources in one hub, and the transcode in another, which outputs read.
    // Its timeline only shifts the source's, which is continuous already.
    let sources = Hub::new(HubConfig {
        disconnect: Disconnect::Keep,
        ..HubConfig::default()
    });
    let transcoded = Hub::with_timeline(HubConfig::default(), || {
        Rebase::new(RebaseConfig {
            max_step: Duration::from_secs(86_400),
            ..RebaseConfig::default()
        })
        .retime::<Scte35>(caustic::scte35::framing::retime)
    });

    let mut runtime = Supervisor::new(support::shutdown_on_ctrl_c());
    runtime.ingest(
        SrtListener::bind(args.listen, caustic::srt::default_config()),
        route::fixed("live"),
        support::demux,
        &sources,
    );
    let (gpu, bitrate) = (args.gpu, args.bitrate);
    runtime.process(
        (&sources, "live"),
        (&transcoded, "live"),
        Lag::Live,
        move || {
            // Opened on the process's own thread, where its stages run.
            let device = Device::open(gpu)?;
            log::info!("transcoding on {}", device.name());
            Ok::<_, caustic::gpu::cuda::Error>(transcode::<H264, _, _>(move |track| {
                if track.kind() != Kind::Video {
                    return None;
                }
                let decode = AnyDecoder::new(&device, track)
                    .inspect_err(|error| {
                        log::warn!("track {} passes through: {error}", track.id)
                    })
                    .ok()?;
                let rate = track.video().and_then(|video| video.frame_rate);
                let encode =
                    Encoder::<H264>::new(&device, EncoderConfig::new(bitrate, rate))
                        .ok()?;
                Some(decode.then(encode))
            }))
        },
    );
    runtime.serve(
        SrtListener::bind(args.serve, caustic::srt::default_config()),
        route::fixed("live"),
        TsMux::new,
        &transcoded,
    );
    if let Some(path) = args.record {
        runtime.write("live", FileOutput::create(path), TsMux::new, &transcoded);
    }
    runtime.run().await?;
    Ok(())
}
