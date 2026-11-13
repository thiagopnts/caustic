//! mirage: live face swap on caustic.
//!
//! The faces in a video stream are replaced with the face in a photo, on an
//! NVIDIA GPU, and the stream goes on with its audio and cues as they came.
//! Streams come in over SRT, from MoQ relays, or from transport stream
//! files, and go out over SRT, to MoQ viewers, or to files.

mod spec;
mod swap;

use std::error::Error;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Duration;

use caustic::broadcast::{Disconnect, Hub, HubConfig, Lag, Publisher};
use caustic::codec::{H264, H265, Scte35};
use caustic::gpu::cuda::Device;
use caustic::runtime::{Backoff, FileInput, FileOutput, Shutdown, Supervisor, route};
use caustic::srt::waveguide::{SrtCaller, SrtListener};
use caustic::timeline::{Rebase, RebaseConfig};
use caustic::ts::framing::{TsDemux, TsMux};
use caustic::ts::waveguide::Paced;
use clap::{Parser, ValueEnum};
use retina::Precision;
use retina::face::{Detector, Faces, Recognizer, identity_of, open_rgb};
use tracing_subscriber::{EnvFilter, filter::LevelFilter};

use crate::spec::{Sink, Source};
use crate::swap::{DETECTOR, ENHANCER, RECOGNIZER, Settings, Swap, check_models};

/// Swaps the faces in a live video stream for the face in a photo, on an
/// NVIDIA GPU.
///
/// Sources and sinks: `srt://:6000` listens and `srt://host:6000` calls;
/// `moq+https://relay/path` pulls a MoQ relay and `moq://:4443` serves MoQ
/// viewers; anything else is a transport stream file.
#[derive(Parser, Debug)]
#[command(version)]
struct Args {
    /// A photo of the face to put on the stream's faces: JPEG or PNG.
    #[arg(long, value_name = "IMAGE")]
    face: PathBuf,
    /// The directory of InsightFace's det_10g.onnx and w600k_r50.onnx, and
    /// of the swapper's model.
    #[arg(long, value_name = "DIR")]
    models: PathBuf,
    /// Where the stream comes from.
    #[arg(long = "in", value_name = "SOURCE")]
    input: Source,
    /// Where the swapped stream goes; one or more.
    #[arg(long = "out", value_name = "SINK", required = true)]
    outputs: Vec<Sink>,
    /// The broadcast to swap, from a MoQ relay, which may have several.
    #[arg(long, default_value = "live")]
    name: String,
    /// The CUDA device.
    #[arg(long, default_value_t = 0)]
    gpu: usize,
    /// The video's bitrate after the swap, in bits per second.
    #[arg(long, default_value_t = 6_000_000)]
    bitrate: u32,
    /// The video's codec after the swap.
    #[arg(long, value_enum, default_value_t = Codec::H264)]
    codec: Codec,
    /// Which faces to swap.
    #[arg(long, value_enum, default_value_t = Which::All)]
    faces: Which,
    /// The model that swaps them, from the models directory.
    #[arg(long, value_enum, default_value_t = Swap::Inswapper)]
    swapper: Swap,
    /// The size of the frames DreamID-V sees: the video's, scaled down to
    /// fit.
    #[arg(long, value_enum, default_value_t = DreamSize::P720)]
    dreamid_size: DreamSize,
    /// Swaps each person in a DreamID-V sampling of their own, which takes
    /// as many times as long, rather than everyone in one, through the
    /// union of their masks.
    #[arg(long)]
    dreamid_apart: bool,
    /// The arithmetic the swapper and the enhancer run in.
    #[arg(long, value_enum, default_value_t = Arithmetic::Mixed)]
    precision: Arithmetic,
    /// Restores the swapped faces with GFPGAN, gfpgan_1.4.onnx in the models
    /// directory: all the way, or STRENGTH of the way, from 0 to 1.
    #[arg(
        long,
        value_name = "STRENGTH",
        num_args = 0..=1,
        default_missing_value = "1",
        value_parser = strength
    )]
    enhance: Option<f32>,
    /// How late a picture may run behind the wall clock, in milliseconds,
    /// before it is dropped rather than swapped: a live stream's latency
    /// when the GPU falls behind.
    #[arg(long, default_value_t = 200)]
    budget: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
enum Codec {
    H264,
    H265,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
enum Arithmetic {
    /// The models as saved, in single precision.
    Single,
    /// Their convolutions and matrix products in half precision: nearly
    /// twice as fast, and alike to within a level.
    Mixed,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
enum DreamSize {
    /// 832×480 at most: about four times as fast.
    #[value(name = "480")]
    P480,
    /// 1280×720 at most, as DreamID-V samples.
    #[value(name = "720")]
    P720,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, ValueEnum)]
enum Which {
    /// Every face in the picture.
    All,
    /// Only the largest.
    Largest,
}

/// A strength from 0 to 1.
fn strength(value: &str) -> Result<f32, String> {
    match value.parse::<f32>() {
        Ok(strength) if (0.0..=1.0).contains(&strength) => Ok(strength),
        _ => Err(format!("{value} is not a strength from 0 to 1")),
    }
}

/// The broadcast's name in mirage's own hubs.
const NAME: &str = "live";

fn main() -> ExitCode {
    init_logging();
    let args = Args::parse();
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            log::error!("no runtime: {error}");
            return ExitCode::FAILURE;
        }
    };
    match runtime.block_on(run(args)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("{error}");
            ExitCode::FAILURE
        }
    }
}

async fn run(args: Args) -> Result<(), Box<dyn Error + Send + Sync>> {
    // The face, before anything listens, so a missing model or a photo
    // without a face stops mirage at once.
    let identity = {
        let device = Device::open(args.gpu)?;
        let mut detector = Detector::load(&device, &args.models.join(DETECTOR))?;
        let mut recognizer = Recognizer::load(&device, &args.models.join(RECOGNIZER))?;
        identity_of(&device, &mut detector, &mut recognizer, &args.face)?
    };
    let photo = open_rgb(&args.face)?;
    check_models(&args.models, args.swapper)?;
    if args.enhance.is_some() {
        if args.swapper == Swap::Dreamid {
            return Err("DreamID-V's faces need no restoring: drop --enhance".into());
        }
        let enhancer = args.models.join(ENHANCER);
        if !enhancer.is_file() {
            return Err(format!("no {}", enhancer.display()).into());
        }
    }

    // A file into files is a job: every frame, as fast as the GPU goes.
    // Anything else is live.
    let job = matches!(args.input, Source::File(_))
        && args
            .outputs
            .iter()
            .all(|sink| matches!(sink, Sink::File(_)));
    if args.swapper == Swap::Dreamid && !job {
        return Err(
            "DreamID-V takes minutes a window of pictures: it swaps files into files, \
             not live streams"
                .into(),
        );
    }
    // Sources in one hub, the swapped broadcast in another, which is all
    // the outputs read, so the original faces never go out. The swapped
    // timeline only shifts the source's, which is continuous already.
    //
    // Live, a reconnecting source takes its broadcast back; a job's ends with
    // its file, which ends the swap, and the outputs after it.
    let disconnect = if job {
        Disconnect::End
    } else {
        Disconnect::Keep
    };
    let sources = Hub::with_timeline(
        HubConfig {
            disconnect,
            ..HubConfig::default()
        },
        || {
            Rebase::new(RebaseConfig::default())
                .retime::<Scte35>(caustic::scte35::framing::retime)
        },
    );
    let swapped = Hub::with_timeline(
        HubConfig {
            disconnect,
            ..HubConfig::default()
        },
        || {
            Rebase::new(RebaseConfig {
                max_step: Duration::from_secs(86_400),
                ..RebaseConfig::default()
            })
            .retime::<Scte35>(caustic::scte35::framing::retime)
        },
    );
    let mut runtime = Supervisor::new(shutdown_on_ctrl_c());
    let srt = caustic::srt::default_config;

    let from = match args.input {
        Source::SrtListen(address) => {
            runtime.ingest(
                SrtListener::bind(address, srt()),
                route::fixed(NAME),
                demux,
                &sources,
            );
            NAME.to_owned()
        }
        Source::SrtCall(address) => {
            let caller = SrtCaller::new(address, srt());
            runtime.pull(NAME, caller, Backoff::default(), demux, &sources);
            NAME.to_owned()
        }
        Source::Moq(relay) => {
            let client = caustic::moq::moq_tokio::connect::Config::default()
                .init(Default::default())?;
            caustic::moq::waveguide::pull(&mut runtime, client, relay, &sources);
            args.name.clone()
        }
        Source::File(path) if job => {
            runtime.read(NAME, FileInput::new(path), demux, &sources);
            NAME.to_owned()
        }
        Source::File(path) => {
            runtime.read(NAME, Paced::new(FileInput::new(path)), demux, &sources);
            NAME.to_owned()
        }
    };

    let settings = Settings {
        gpu: args.gpu,
        models: args.models.clone(),
        identity,
        photo,
        area: match args.dreamid_size {
            DreamSize::P480 => diffract::dreamid::Settings::AREA_480P,
            DreamSize::P720 => diffract::dreamid::Settings::AREA_720P,
        },
        together: !args.dreamid_apart,
        swap: args.swapper,
        precision: match args.precision {
            Arithmetic::Single => Precision::Single,
            Arithmetic::Mixed => Precision::Mixed,
        },
        bitrate: args.bitrate,
        faces: match args.faces {
            Which::All => Faces::All,
            Which::Largest => Faces::Largest,
        },
        enhance: args.enhance,
        budget: (!job).then(|| Duration::from_millis(args.budget)),
    };
    let lag = if job { Lag::Lossless } else { Lag::Live };
    match args.codec {
        Codec::H264 => {
            runtime.process((&sources, &from), (&swapped, NAME), lag, move || {
                swap::stage::<H264>(settings)
            })
        }
        Codec::H265 => {
            runtime.process((&sources, &from), (&swapped, NAME), lag, move || {
                swap::stage::<H265>(settings)
            })
        }
    }

    for sink in args.outputs {
        match sink {
            Sink::SrtListen(address) => {
                runtime.serve(
                    SrtListener::bind(address, srt()),
                    route::fixed(NAME),
                    TsMux::new,
                    &swapped,
                );
            }
            Sink::SrtCall(address) => {
                let caller = SrtCaller::new(address, srt());
                runtime.push(NAME, caller, Backoff::default(), TsMux::new, &swapped);
            }
            Sink::Moq(address) => {
                caustic::moq::waveguide::serve(
                    &mut runtime,
                    moq_server(address)?,
                    &swapped,
                );
            }
            Sink::File(path) => {
                runtime.write(NAME, FileOutput::create(path), TsMux::new, &swapped);
            }
        }
    }
    log::info!("swapping {from} into {NAME}");
    runtime.run().await?;
    Ok(())
}

/// The chain each session's transport stream goes through: a demux that
/// continues the tracks its broadcast lists, so a reconnect keeps them.
fn demux(publisher: &Publisher) -> TsDemux {
    TsDemux::new().continuing(publisher.tracks())
}

/// A MoQ server on `address`, with a certificate of its own for
/// `localhost`, whose fingerprint `RUST_LOG=info` logs for browsers to pin.
fn moq_server(
    address: SocketAddr,
) -> Result<caustic::moq::moq_tokio::Server, Box<dyn Error + Send + Sync>> {
    let mut listen = caustic::moq::moq_tokio::listen::Config::default();
    listen.bind = Some(caustic::moq::moq_tokio::listen::Bind::Addr(address));
    listen.tls.generate = vec!["localhost".into()];
    let server = listen.init(Default::default())?;
    log::info!(
        "MoQ on {}, certificate fingerprints {:?}",
        server.local_addr()?,
        server.certificates().fingerprints()
    );
    Ok(server)
}

/// Logs to stderr at `warn`, or as `RUST_LOG` says.
fn init_logging() {
    let directives = std::env::var(EnvFilter::DEFAULT_ENV).unwrap_or_default();
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::builder()
                .with_default_directive(LevelFilter::WARN.into())
                .parse_lossy(directives),
        )
        .with_writer(std::io::stderr)
        .init();
}

/// A shutdown that Ctrl-C triggers.
fn shutdown_on_ctrl_c() -> Shutdown {
    let shutdown = Shutdown::new();
    let trigger = shutdown.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            trigger.trigger();
        }
    });
    shutdown
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_command_line_parses() {
        let args = Args::try_parse_from([
            "mirage",
            "--face",
            "ref.jpg",
            "--models",
            "models",
            "--in",
            "srt://:6000",
            "--out",
            "srt://:7000",
            "--out",
            "swapped.ts",
            "--faces",
            "largest",
            "--codec",
            "h265",
        ])
        .expect("parsed");
        assert!(matches!(args.input, Source::SrtListen(_)));
        assert_eq!(args.outputs.len(), 2);
        assert_eq!((args.faces, args.codec), (Which::Largest, Codec::H265));
        assert_eq!(args.enhance, None, "no enhancer unless asked");
        assert_eq!(args.swapper, Swap::Inswapper, "inswapper unless asked");
        assert_eq!(
            args.precision,
            Arithmetic::Mixed,
            "mixed precision unless asked"
        );
        let alpha = Args::try_parse_from([
            "mirage",
            "--face",
            "f.jpg",
            "--models",
            "m",
            "--in",
            "a.ts",
            "--out",
            "b.ts",
            "--swapper",
            "alphaface",
        ])
        .expect("parsed");
        assert_eq!(alpha.swapper, Swap::Alphaface);
        assert!(
            Args::try_parse_from([
                "mirage", "--face", "f.jpg", "--models", "m", "--in", "a.ts"
            ])
            .is_err(),
            "no output"
        );
    }

    #[test]
    fn the_enhancer_takes_an_optional_strength() {
        let enhance = |extra: &[&str]| {
            let base = [
                "mirage", "--face", "f.jpg", "--models", "m", "--in", "a.ts", "--out",
                "b.ts",
            ];
            Args::try_parse_from(base.iter().chain(extra)).map(|args| args.enhance)
        };
        assert_eq!(enhance(&["--enhance"]).ok(), Some(Some(1.0)), "all the way");
        assert_eq!(enhance(&["--enhance", "0.6"]).ok(), Some(Some(0.6)));
        assert_eq!(
            enhance(&["--enhance", "--faces", "largest"]).ok(),
            Some(Some(1.0)),
            "a flag after it is not its strength"
        );
        for strength in ["1.5", "-0.1", "much"] {
            assert!(enhance(&["--enhance", strength]).is_err(), "{strength}");
        }
    }
}
