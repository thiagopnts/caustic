# diffract

Video diffusion on caustic's GPU pictures. Wan's networks are built as ONNX graphs straight from their PyTorch checkpoints, in memory, and run with ONNX Runtime on a lens-cuda device. On them, DreamID-V's face swap is a stage.

## Usage

Swap every person's face in a video's decoded pictures for the face in a photo, as DreamID-V does, in windows of 81 pictures:

```rust
use std::path::Path;

use diffract::dreamid::{DreamSwap, Settings, Weights};
use lens_cuda::Device;
use lumen::stage::Stage;
use retina::face::{Detector, FaceDetector, open_rgb};
use retina::landmark::Landmarker;

fn swapping(device: &Device, models: &Path, photo: &Path) -> Result<impl Stage, Box<dyn std::error::Error>> {
    let detector = Detector::load(device, &models.join("det_10g.onnx"))?;
    let landmarker = Landmarker::load(device, &models.join("2d106det.onnx"))?;
    let swap = DreamSwap::new(
        device,
        Weights::open(models)?,
        landmarker,
        open_rgb(photo)?,
        Settings::default(),
    )?;
    // Picture<Cuda> → Detected → Picture<Cuda>, between a decoder and an encoder.
    Ok(FaceDetector::new(device, detector).then(swap))
}
```

- **Checkpoints as PyTorch saves them.** `checkpoint` reads `torch.save` files, a zip of a pickled index and raw storages, and safetensors. It reads one tensor at a time, so a checkpoint of several gigabytes never sits in memory whole. Views with strides and offsets, storages longer than their tensors, and lists of tensors all read as PyTorch reads them.
- **Wan's networks, as graphs.** `wan::vae` and `wan::dit` write each network's operators with retina's `Graph` builder, its weights from the checkpoint. ONNX Runtime takes the graph and its weights from memory, so no ONNX file is ever written.
  - `wan::vae` is Wan 2.1's causal 3D VAE: 1 + 4k frames to 1 + k latents of 16 channels, an eighth of the frames' size, and back.
    - It runs a stretch of a video at a time, as Wan does: the first frame, then four at a time; one latent at a time back.
    - Its causal convolutions' caches are the graphs' own inputs and outputs, in device memory the graphs share. Each run replaces them in place.
    - It runs in single precision, with TF32 as PyTorch's convolutions run.
  - `wan::dit` is Wan's diffusion transformer, its dimensions read from the checkpoint's shapes. It runs in half precision for its matrix products and attention, and single precision for its residual stream, norms, and modulation, as PyTorch's autocast runs it. Fused attention covers 3D rotary positions, text, and, for DreamID-V, a reference's tokens. Guidance's two passes run as one batch.
  - `unipc` is the flow-matching UniPC sampler Wan's pipelines use, on the CPU.
- **DreamID-V as a stage.** For each window of pictures, `DreamSwap`:
  1. follows each person from picture to picture;
  2. masks each one by the hull of their face's 106 landmarks, as DreamID-V draws a mask;
  3. samples the window with the photo's face;
  4. lays the result back over the pictures through each face's feathered outline, the rest of each picture as it came.

  Windows share 8 pictures, over which one window's faces fade into the next's, so their seams do not show. Faces less than 70% the height of the largest person's, such as people further back or faces on a poster behind the people, are left alone, and so are faces under a tenth of the pictures' height. Everyone else is swapped in one sampling, through the union of their masks, unless `Settings::together` is off.

Against PyTorch running DreamID-V's own code, under bfloat16 autocast:

- the VAE's latents and frames agree to within 0.07% and 0.02%;
- the transformer's first step agrees to within 0.6%, and 0.3% at 720p;
- the sampler agrees step by step to within 2 parts in a million;
- DreamSwap's masks, from InsightFace's landmarks, overlap DreamID-V's own, from DWPose's, by 93 to 95% of their union, and are as large to within 3%.

Over a whole sampling, guidance amplifies rounding. PyTorch's own sample, its transformer in half or single precision rather than bfloat16, lands 33 to 35 dB from the bfloat16 one. diffract's lands 31.6 dB from it, tracking single precision's step by step.

On an RTX 5090, at 720p, for a window of 81 pictures:

| Step | Time |
|---|---|
| Encoding the pictures, and each mask | 8 s each |
| A guided step of the transformer | 13.7 s |
| 20 steps | 4.6 min |
| Decoding | 13 s |

So a window takes about 5 minutes, about half of PyTorch's 11.4, and 2 minutes at 480p.

## Setup

ONNX Runtime with its CUDA backend, as retina needs it; see the [retina README](../retina/README.md#setup).

The weights, in one directory:

- DreamID-V's transformer and the T5 encoding of its prompt, from its repository. The weights are for academic research and technical demonstration only, as DreamID-V's own README says. Its code is Apache-2.0.
- Wan 2.1's VAE, Apache-2.0.
- InsightFace's 106-point landmarker, from `buffalo_l.zip`, for non-commercial research only.

diffract neither ships nor downloads them:

```text
https://huggingface.co/XuGuo699/DreamID-V/resolve/main/dreamidv.pth
    6855782629 bytes, sha256 640f2d55779123a97d72d9f35eafddbe2bfd943ae574d4a01545d3331193bb63
https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B/resolve/main/Wan2.1_VAE.pth
    507609880 bytes, sha256 38071ab59bd94681c686fa51d75a1968f64e470262043be31f7a094e442fd981
https://github.com/bytedance/DreamID-V, dreamidv_wan_faster/context.pth
    4195484 bytes, sha256 5e8d8e01f959ba085921f7848f460cf0c07b347ed0a1dc1bcb087f0d2f8508e7
https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip
    sha256 80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f
    holds 2d106det.onnx, sha256 f001b856447c413801ef5c42091ed0cd516fcd21f2d6b79635b1e733a7109dbf
```

At 720p the transformer and VAE need about 22 GB of the GPU's memory at a time, as each runs alone and returns what it worked in.

## Features

All features are opt-in:

- `tracing`: spans around each window, each VAE run, and each transformer step.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p diffract`. The tests that need no GPU check the checkpoint reader on files made byte by byte, the sampler against PyTorch's scheduler, and DreamSwap's geometry and noise. The rest return early unless these are set:

- `DIFFRACT_MODELS` names the weights' directory. The real checkpoints then read as PyTorch saved them.
- `DIFFRACT_GOLDEN` names a directory of reference tensors from DreamID-V's own code: `small.safetensors`, 9 frames of 256×144 sampled whole, and `big.safetensors`, a 720p window's first step. The VAE, the transformer, and a whole sampling are then checked against them, as above. They derive from the weights, so they are not part of the repository.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
