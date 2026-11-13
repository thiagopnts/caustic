# lens-cuda

CUDA for caustic: pictures in GPU memory, decoded on NVDEC and encoded on
NVENC, with the NVIDIA driver loaded at run time.

## Usage

Transcode H.265 to H.264 on GPU 0, the pictures never leaving it:

```rust
use lens_cuda::{Decoder, Device, Encoder, EncoderConfig};
use lumen::codec::{H264, H265};
use lumen::frame::Frame;
use lumen::stage::{Stage, isolate_with};
use lumen::time::FrameRate;

fn transcode(frames: Vec<Frame<H265>>) -> Result<Vec<Frame<H264>>, Box<dyn std::error::Error>> {
    let config = EncoderConfig::new(6_000_000, Some(FrameRate::FPS_29_97));
    // The device, and the stages on it, are built on a worker of their own;
    // frames go in and out.
    let (mut transcode, worker) = isolate_with(
        "gpu0",
        move || {
            let device = Device::open(0).expect("a CUDA device");
            let decode = Decoder::<H265>::new(&device).expect("NVDEC");
            let encode = Encoder::<H264>::new(&device, config).expect("NVENC");
            decode.then(encode)
        },
        Vec::<Frame<H264>>::new(),
        8,
    )?;
    for frame in frames {
        transcode.push(frame, &mut Vec::new());
    }
    drop(transcode);
    Ok(worker.join().expect("the worker not to panic"))
}
```

- **Decoding.** A `Decoder` takes H.264, H.265, and AV1 frames to NVDEC and
  gives `Picture<Cuda>`s: NV12, or P010 for 10-bit streams, cropped to the
  display area, sample for sample what a software decoder makes.
  - Pictures come out in presentation order, each as soon as nothing still
    to come can be presented before it, whether or not the stream says how
    deep its B-frames reorder; H.264 may leave that out.
  - Each picture keeps its own frame's presentation time, flags, and
    metadata, such as timecode and captions. H.264 and H.265 pictures are
    matched to the frames NVDEC decodes them from, and AV1 pictures to the
    temporal units that show them, which may show hidden frames decoded
    before.
  - A stream whose times never go back, as cleave stamps an elementary
    stream without timestamps, has its pictures take those times in the
    order NVDEC shows them, so its B-frames still play in order.
  - Parameter sets carried out of band, as MoQ carries them, go in front of
    the frames they configure. `with_config` starts a decoder that joins a
    track mid-stream from the track's configuration.
  - `AnyDecoder` decodes whichever codec a track carries, chosen from its
    description: what a `lumen::stage::transcode` factory builds.
- **Encoding.** An `Encoder` encodes NV12 pictures on NVENC into H.264 or
  H.265 at a constant bitrate.
  - There are no B-frames, so each picture comes out as its frame at once.
  - A keyframe comes every `gop` frames and at each discontinuity, with the
    parameter sets in band.
  - The frames carry their configuration records and their pictures'
    metadata.
  - Without a frame rate, the encoder measures it from its first two
    pictures.
- **Kernels.** `kernel::Module` compiles CUDA C with NVRTC, at run time, for
  the device's own architecture, and `Device::module` compiles each module
  once a device. `ops` builds on them, for stages of any kind:
  - `warp` samples a picture into a normalized RGB tensor through an affine
    map, as OpenCV's crops and resizes sample, bilinear or averaged over
    each pixel's footprint where it shrinks;
  - `blend` pastes a tensor back, on the scale the same `Normalize` gave
    it, through a soft square mask, all or part of the way in;
  - `composite` lays a whole frame back over a picture through an alpha
    plane of its own, as a generated frame goes back over its source;
  - `ToNv12` turns 10-bit pictures to 8 for encoders that take NV12.
- **Device memory.** `DeviceMemory` is linear memory for tensors and
  scratch, and `slice` borrows part of it. `DeviceBytes` lets kernels and
  copies use another library's device buffers too, such as ONNX Runtime's
  tensors. `copy_rows` copies strided rows between them, such as a video's
  frames between tensors, and `zero` clears them, on the stream.
  `Device::blank` gives a stage a picture buffer to write, which `finish`
  shares once written.
- **Memory.** `Upload` and `Download` copy pictures between system and GPU
  memory, and the copy shows in the type: a `Picture<Cuda>` does not go
  where a `Picture<Host>` is expected. Device buffers come from per-format
  pools and carry the event their producer recorded, which work on the
  device waits for on the GPU. They go back to their pool when the last
  clone drops, on any thread.
- **Threads.** A `Device` and its stages are bound to the thread that
  builds them, so they are not `Send`: build them where they run, on a
  worker from `lumen::stage::isolate_with`. Pictures are `Send`.
- **Interop.** `Device::raw_context` and `raw_stream`, and a `CudaBuffer`'s
  `device_ptr`, `pitch`, `plane_offset`, and `raw_ready_event`, hand the
  device and its pictures to other CUDA code, such as an inference runtime,
  which reads and writes the pixels where they are.

A plain GPU transcode between broadcasts is `transcode` over `AnyDecoder` then `Encoder`, run by waveguide's `Supervisor::process`: see caustic's `gpu_transcode` example.

## Requirements

Linux on a 64-bit machine, with an NVIDIA GPU and driver 570 or newer, for
NVENC's API 13.0. Nothing links against CUDA: the driver's `libcuda.so.1`,
`libnvcuvid.so.1`, and `libnvidia-encode.so.1` are loaded when the first
device opens, so the crate builds anywhere, and `Device::open` returns
`Error::Load` where there is no driver. Each GPU decodes sizes within its
own limits, such as from 144x144 for H.265 and 128x128 for AV1; a stream
outside them is an error.

The kernels need NVRTC, which comes with the CUDA toolkit rather than the
driver (`libnvrtc.so.13`; on Arch, the `cuda` package), and loads when the
first module compiles.

## Features

All features are opt-in:

- `tracing`: spans around each picture decoded, encoded, uploaded, and
  downloaded.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p lens-cuda`. On an NVIDIA GPU, the tests:
- decode the fixtures in `testdata`, and bdtss's 1080p clip, sample for
  sample as FFmpeg's software decoders do: B-frames with and without their
  presentation times, and AV1's hidden frames;
- run NVENC's output back through NVDEC;
- transcode on a device worker, each picture keeping its own frame's
  timecode;
- check each kernel against a reference on the CPU.

Where there is no GPU, as on CI, or no NVRTC for the kernels, they return
early. The
layout of each struct passed to the driver is checked at compile time
against what a C compiler makes of NVIDIA's headers. `make check` formats
and tests the workspace and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and
[NOTICE](NOTICE), which also carries NVIDIA's notice for the declarations
transcribed from its headers.
