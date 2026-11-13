# caustic

The caustic media framework: live video in and out over SRT, MPEG-TS
files, and MoQ, as typed tracks on one exact timeline. This crate gathers
the framework's crates under paths that say what each holds.

## Usage

Encoders publish over SRT, players ask for broadcasts over SRT, MoQ
viewers get every broadcast, and one is recorded:

```rust
use caustic::broadcast::{Disconnect, Hub, HubConfig, Publisher};
use caustic::runtime::{FileOutput, Shutdown, Supervisor, route};
use caustic::srt::waveguide::SrtListener;
use caustic::ts::framing::{TsDemux, TsMux};

async fn run(moq: caustic::moq::moq_tokio::Server) -> Result<(), Box<dyn std::error::Error>> {
    // An encoder that reconnects takes its broadcast back, readers and all.
    let hub = Hub::new(HubConfig {
        disconnect: Disconnect::Keep,
        ..HubConfig::default()
    });
    let mut runtime = Supervisor::new(Shutdown::new());
    // Stream id `cam1` publishes `live/cam1`...
    runtime.ingest(
        SrtListener::bind("[::]:6000".parse()?, caustic::srt::default_config()),
        route::stream_id("live/"),
        |publisher: &Publisher| TsDemux::new().continuing(publisher.tracks()),
        &hub,
    );
    // ...and plays it.
    runtime.serve(
        SrtListener::bind("[::]:7000".parse()?, caustic::srt::default_config()),
        route::stream_id("live/"),
        TsMux::new,
        &hub,
    );
    caustic::moq::waveguide::serve(&mut runtime, moq, &hub);
    runtime.write("live/cam1", FileOutput::create("cam1.ts"), TsMux::new, &hub);
    runtime.run().await?;
    Ok(())
}
```

| Path | Crate | What it holds |
|---|---|---|
| `time`, `timecode`, `codec`, `frame`, `meta`, `picture`, `track`, `stage`, `timeline` | `lumen` | Exact time and frame rates, timecode, codecs, frames and their metadata, pictures, tracks, fused stages, and the rebase timeline |
| `broadcast` | `radiant` | Broadcasts, the hub, track selection, and the interleave |
| `runtime` | `waveguide` | Inputs, outputs, and the supervisor that runs them |
| `parse` | `cleave` | H.264, H.265, AV1, and AAC parsers, with timecode and captions |
| `ts` | `bdtss` | The MPEG-TS demux and mux, and inputs paced by their PCRs |
| `scte35` | `beacon` | SCTE-35 cues |
| `captions` | `insubs` | CEA-608/708 captions and teletext subtitles |
| `srt` | `surto` | SRT in pure Rust |
| `libsrt` | `libsrt-rs` | SRT over native libsrt, with the same API as `srt` |
| `moq` | `refract` | MoQ through moq-dev's crates |
| `gpu::cuda` | `lens-cuda` | NVDEC decoding, NVENC encoding, pictures in GPU memory, and kernels on them |
| `vision` | `retina` | ONNX models on GPU pictures, and face detection, recognition, swapping, and restoration as stages |

Switching SRT stacks is a change of path, from `caustic::srt` to
`caustic::libsrt`. The READMEs of the crates underneath describe each in
full.

## Examples

Nine examples run every input into every output:

| | SRT out | File out | MoQ out |
|---|---|---|---|
| **SRT in** | `srt_to_srt` | `srt_to_file` | `srt_to_moq` |
| **File in** | `file_to_srt` | `file_to_file` | `file_to_moq` |
| **MoQ in** | `moq_to_srt` | `moq_to_file` | `moq_to_moq` |

Each says at its top how to run it and what to point at it, such as
`cargo run -p caustic --example srt_to_moq` and ffmpeg pushing to it. The
files play out at the pace of their PCRs when their outputs are live, and
as fast as the disk allows into a file. `RUST_LOG=info` logs what they do,
including the fingerprint of the certificate a MoQ server makes, which
browsers pin.

`gpu_transcode`, with the `cuda` feature, transcodes the video of what an
encoder pushes over SRT to H.264 on the GPU, between two hubs: NVDEC and
NVENC under waveguide's `Supervisor::process`, with audio and cues passed
through. Its arguments go through clap; `--help` lists them. A test runs
the same transcode over bdtss's 1080p clip and checks every track is
shifted by the same amount, so the output plays in sync.

## Features

- `srt` (default): `caustic::srt`, SRT listeners and callers for the
  runtime, in pure Rust.
- `moq` (default): `caustic::moq`, MoQ servers and clients for the runtime,
  and the adapters between broadcasts and moq-dev's, over QUIC with
  aws-lc-rs.
- `libsrt`: `caustic::libsrt`, the same SRT listeners and callers over
  native libsrt, which it links; it needs libsrt's development headers.
- `cuda`: `caustic::gpu::cuda`, decoding on NVDEC and encoding on NVENC,
  with pictures in GPU memory. The NVIDIA driver is loaded at run time, so
  it builds anywhere, and opening a device says where there is no driver.
- `vision`: `caustic::vision`, ONNX models on GPU pictures, and face models,
  InsightFace's, AlphaFace, and GFPGAN, as stages. ONNX Runtime is loaded at
  run time too. It implies `cuda`.
- `serde`: serialization for the TS, SCTE-35, and caption types.
- `tracing`: spans from every crate underneath.

Diagnostics use `log`; applications configure the logger. The examples use
a tracing subscriber that defaults to `warn` and honors `RUST_LOG`.

## Development

Run `cargo test -p caustic --all-features`. The tests run the cases that
break pipelines end to end: PMT changes, a PID the PMT declares and never
fills, a reconnecting encoder, drop-frame timecode at 29.97 fps, and
audio-only and video-only feeds.

- `tests/srt.rs` runs each through a relay on the loopback: an encoder
  publishes over SRT at the pace of the feed's PCRs, a player asks for it
  over SRT, and what the player receives is held against the feed. The
  relay's listeners come from each SRT stack, so `libsrt` runs meet
  surto's encoder and player.
- `tests/moq.rs` runs each from one hub through an in-process moq-net
  origin into another, and out as TS, on Tokio's paused clock.

`make check` formats and tests the workspace and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
