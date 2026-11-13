# mirage

Live face swap on caustic. The faces in a video stream are replaced with the face in a photo, on an NVIDIA GPU, and the stream goes on with its audio and cues as they came.

## Usage

Swap the faces in what an encoder pushes over SRT, and serve the result to players over SRT and MoQ:

```text
mirage --face photo.jpg --models ~/models/insightface \
    --in srt://:6000 --out srt://:7000 --out moq://:4443
ffmpeg -re -i clip.ts -c copy -f mpegts srt://127.0.0.1:6000
ffplay srt://127.0.0.1:7000
```

A transport stream file into another is a job, done as fast as the GPU goes:

```text
mirage --face photo.jpg --models ~/models/insightface --in clip.ts --out swapped.ts
```

**Sources:**
- `srt://:6000` listens for an encoder;
- `srt://host:6000` calls one;
- `moq+https://relay/path` pulls a MoQ relay's broadcast named by `--name`;
- anything else is a transport stream file, played at the pace of its PCRs unless the outputs are all files.

**Sinks, one or more:**
- `srt://:7000` listens for players;
- `srt://host:7000` pushes to a listener;
- `moq://:4443` serves MoQ viewers;
- anything else is a file.

**Other flags:**
- `--codec h264|h265`: the video's codec after the swap;
- `--bitrate`: its bitrate, in bits per second;
- `--faces all|largest`: which faces to swap;
- `--swapper inswapper|alphaface|dreamid`: the model that swaps them. inswapper's 128-pixel faces are fast; AlphaFace's 256-pixel faces keep far more detail and hold up as heads turn, at about three times the cost. DreamID-V remakes whole faces by video diffusion, for files only: see below;
- `--dreamid-size 480|720`: the size of the frames DreamID-V sees, the video's scaled down to fit, 720 unless asked;
- `--dreamid-apart`: swaps each person in a DreamID-V sampling of their own rather than everyone in one;
- `--enhance [STRENGTH]`: restores the swapped faces with GFPGAN, which sharpens what inswapper's 128-pixel faces blur: all the way, or STRENGTH of the way, from 0 to 1;
- `--precision mixed|single`: the arithmetic the swapper and the enhancer run in. Mixed, the default, runs their convolutions in half precision, nearly twice as fast, and swaps faces as single precision does to within a level or two;
- `--gpu`: the CUDA device;
- `--budget`: in milliseconds, how late a picture may run behind the wall clock before it is dropped rather than swapped, for live streams.

`RUST_LOG=info` logs what mirage does, including how many pictures it swaps a second.

How it works:

- **The photo comes first.** mirage finds the photo's largest face and takes its identity before anything listens. A missing model, or a photo without a face, stops it at once.
- **Two hubs, so the original faces never go out.** Sources go in one hub, and the swapped broadcast is published into another, which is all the outputs read.
  - A reconnecting source takes its broadcast back, and players stay connected.
  - Only the first video track goes on. If it cannot be swapped, its frames are withheld rather than passed on as they came.
- **The swap runs on the GPU, on a thread of its own:**
  1. NVDEC decodes the video, H.264, H.265, or AV1.
  2. Pictures more than the budget behind are dropped, while every frame is still decoded.
  3. Ten-bit pictures become eight.
  4. SCRFD finds the faces, and inswapper or AlphaFace puts the photo's face on them. With `--enhance`, GFPGAN restores them.
  5. NVENC encodes the result.
- **Timing is kept.** Audio and SCTE-35 cues pass through as they are. Timestamps shift as one, so the output plays in sync.

On an RTX 5090, a 1080p stream with one face takes, a picture, and for a 12-second clip as a job, models loaded included, in mixed precision and in single:

| Swap | A picture, mixed | Single | The job, mixed | Single |
|---|---|---|---|---|
| inswapper | 7 ms | 10 ms | 3.5 s | 4.2 s |
| inswapper, `--enhance` | 16 ms | 21 ms | 6.9 s | 8.4 s |
| AlphaFace | 17 ms | 26 ms | 7.0 s | 10.1 s |
| AlphaFace, `--enhance` | 25 ms | 36 ms | 10.2 s | 14.1 s |

So every combination keeps up with a 30 fps stream there in mixed precision; in single, AlphaFace with `--enhance` falls behind, and a live stream sheds the pictures that run past `--budget`.

### DreamID-V, for files

```text
mirage --face photo.jpg --models ~/models/dreamid --swapper dreamid --in clip.ts --out swapped.ts
```

`--swapper dreamid` swaps with DreamID-V, ByteDance's video diffusion model on Wan 2.1, run by diffract with no Python. It sees 81 pictures at a time, and remakes each person's face with the photo's, keeping their expression, head turns, and light, where a swapper of a frame at a time pastes a face over theirs.

- Each person is followed from picture to picture. Everyone whose faces are at least 70% the height of the largest person's is swapped, together, in one sampling; people further back, and faces on a poster or a screen behind them, are left alone.
- Each face is masked by the hull of its 106 landmarks, as DreamID-V masks it, and the model's frames go back over the pictures through each face's feathered outline. The rest of each picture is as it came, at the source's size.
- Windows share 8 pictures, over which one window's faces fade into the next's: each window's sampling makes a face a little differently, which would otherwise show at each seam.
- A window whose faces cannot be swapped is dropped, and logged, as a picture is.

It takes minutes a window, so it swaps files into files, never live streams. On an RTX 5090, a window of 81 pictures takes about 5 minutes at 720p, and under 2 at 480p.

DreamID-V's weights are for academic research and technical demonstration only, as its authors state. Swap faces only with the consent of the people whose faces they are.

## Setup

- **The CUDA stack:** an NVIDIA GPU and driver, with ONNX Runtime's CUDA backend, CUDA, and cuDNN. On Arch: `sudo pacman -S onnxruntime-cuda`.
- **The models,** in one directory: InsightFace's `det_10g.onnx` and `w600k_r50.onnx` from `buffalo_l.zip`, and `inswapper_128.onnx`; for `--swapper alphaface`, `alphaface_256.onnx`, and for `--enhance`, GFPGAN's `gfpgan_1.4.onnx`, both as FaceFusion exports them. InsightFace's and AlphaFace's are for non-commercial use only, and GFPGAN's come with no license of their own, so mirage neither ships nor downloads them. The [retina README](../retina/README.md#setup) lists them with their SHA-256s.
- **For `--swapper dreamid`,** beside them: DreamID-V's `dreamidv.pth` and `context.pth`, Wan 2.1's `Wan2.1_VAE.pth`, and InsightFace's `2d106det.onnx`, also from `buffalo_l.zip`. The [diffract README](../diffract/README.md#setup) lists them with their SHA-256s. They take about 22 GB of the GPU's memory at 720p.

## Features

- `tracing`: spans from the stages underneath.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
