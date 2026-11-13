# retina

Neural networks on caustic's GPU pictures. ONNX models run with ONNX Runtime on a lens-cuda device, and face models are stages of their own: InsightFace's detection, recognition, and swapping, AlphaFace's swapping, and GFPGAN's restoration.

## Usage

Swap every face in a stream of decoded pictures for the face in a photo, and restore the swapped faces:

```rust
use std::path::Path;

use lens_cuda::Device;
use lumen::stage::Stage;
use retina::Precision;
use retina::face::{
    Detector, Enhancer, FaceDetector, FaceEnhancer, FaceSwapper, Faces, Pictures, Recognizer,
    SwapModel, Swapper, identity_of,
};

fn swapping(device: &Device, models: &Path, photo: &Path) -> Result<impl Stage, retina::Error> {
    let mut detector = Detector::load(device, &models.join("det_10g.onnx"))?;
    let mut recognizer = Recognizer::load(device, &models.join("w600k_r50.onnx"))?;
    let identity = identity_of(device, &mut detector, &mut recognizer, photo)?;
    let inswapper = models.join("inswapper_128.onnx");
    let swapper = Swapper::load(device, SwapModel::Inswapper, Precision::Mixed, &inswapper, &identity)?;
    let enhancer = Enhancer::load(device, &models.join("gfpgan_1.4.onnx"), Precision::Mixed)?;
    // Picture<Cuda> → Detected → … → Picture<Cuda>, between a decoder and an encoder.
    Ok(FaceDetector::new(device, detector)
        .then(FaceSwapper::new(device, swapper, Faces::All))
        .then(FaceEnhancer::new(device, enhancer, Faces::All).with_strength(0.8))
        .then(Pictures))
}
```

- **Models.** A `Model` is any ONNX model on a lens-cuda `Device`:
  - It runs on ONNX Runtime's CUDA backend, in the device's primary context and on its stream, so it is ordered with decoding, kernels, and encoding.
  - Its inputs and outputs are allocated once, on the device, by ONNX Runtime, and bound once. Kernels write and read them where they are, through lens-cuda's `DeviceBytes`.
  - Open dimensions get their sizes by name when the model loads, such as SCRFD's `?`. ONNX Runtime then folds the shape arithmetic, and a node it would run on the CPU is an error rather than a copy off the stream.
  - Each model runs once on zeros at load, so cuDNN's algorithm search never stalls a stream.
  - TF32 is on: it makes inswapper nearly four times faster on Ampere and later, and leaves identities as they were to the third decimal.
  - In `Precision::Mixed`, its convolutions and matrix products run in half precision, at twice TF32's rate, as PyTorch's autocast runs a model. The rest, normalization included, stays as saved, and so do its inputs and outputs. retina rewrites the model as it loads, in memory, with a cast on each such operator's inputs and outputs, so no other file is needed. ONNX Runtime folds the casts of the weights into half-precision weights.
- **Graphs built in Rust.** `graph::Graph` writes a network's operators and weights as an ONNX model, in memory, and `Model::build` runs it, as diffract builds Wan's networks from their checkpoints:
  - Large weights go beside the graph, as ONNX's external data, which ONNX Runtime takes from memory, so a graph may hold more than the 2 GB a protobuf may.
  - A `Placement` puts an input or output in device memory of the caller's: memory models share, or an output takes its input's place, such as a cache each run replaces.
  - Operators only outputs need go in a branch, written where ONNX Runtime's order runs them as soon as their inputs are ready, rather than last, holding their inputs.
  - A built model returns the memory it worked in after each run, so large models can take turns at a device.
- **Faces.** Each model is a part that stands alone:
  - `Detector` is SCRFD: faces, scores, and five landmarks. As a stage, `FaceDetector` turns `Picture<Cuda>` into `Detected`, which other face stages, a blur say, can take as well.
  - `Recognizer` is ArcFace: a face's `Identity`, an embedding of unit length, compared by cosine.
  - `Swapper` puts an identity on faces, with the model `SwapModel` names:
    - inswapper swaps 128×128 faces;
    - AlphaFace swaps 256×256 faces and is robust to pose, at about three times inswapper's cost.

    As a stage, `FaceSwapper` takes `Detected` and passes it on swapped, its faces where they were, so its type needs a detector before it.
  - `Enhancer` is GFPGAN v1.4: faces restored, from none of the way to all of it. As a stage, `FaceEnhancer` takes `Detected` too. After a swap, it puts back the detail that a swapped face leaves out, most of all inswapper's 128×128 one.
  - `Pictures` leaves the faces behind, for an encoder.
  - `identity_of` takes a photo's largest face, turned upright by its EXIF orientation, on the CPU in full RGB.
  - `landmark::Landmarker` is InsightFace's 106-point landmarker, which outlines a face, on a crop as InsightFace takes it.
  - `track::Tracker` follows faces from picture to picture by their boxes' overlap, so each person keeps a track.
  - `mask::hull`, `grow`, and `coverage` draw a face's outline as a mask on the CPU: the hull of its landmarks, grown as a square dilation grows it, antialiased or feathered.
- **Faithful to InsightFace.** Crops are aligned to ArcFace's template by a least-squares similarity. They are sampled as OpenCV samples them, and normalized as InsightFace's python package does. inswapper's face is blended back through InsightFace's own mask, computed in closed form, which matches its erode and blur to 0.1% on average.
- **AlphaFace as FaceFusion runs it.** Its crops are aligned and scaled as inswapper's, at 256×256. Its identity is ArcFace's embedding as it is, which the model normalizes itself. Its face is pasted back through FaceFusion's soft box, as FaceFusion pastes it.
- **Restored as GFPGAN restores.** Crops are aligned to the FFHQ template facexlib aligns them to, and scaled from −1 to 1 as GFPGAN's own helper scales them. GFPGAN's helper pastes a face back through a face-parsing model's mask. retina uses FaceFusion's soft box instead, which needs no model of its own: 38 pixels in from the 512-pixel crop's edge, blurred by 19.
- **Nothing goes out unswapped.** A picture the detector or the swap fails on is dropped, and logged, rather than passed on. One the enhancer fails on goes on as it came, swapped but not restored.

On an RTX 5090, detection takes 1.9 ms at 1080p. Each model below takes, a face, in mixed precision and in single:

| Model | Mixed | Single |
|---|---|---|
| inswapper | 3.8 ms | 6.3 ms |
| AlphaFace | 13 ms | 21 ms |
| GFPGAN | 8.4 ms | 11 ms |

Mixed precision changes a swapped or restored face by at most a level or two of 8 bits, and leaves its likeness to the photo as it was, to the third decimal.

## Setup

ONNX Runtime with its CUDA backend, and CUDA and cuDNN, from the system; on Arch, `sudo pacman -S onnxruntime-cuda`. `ORT_DYLIB_PATH` names another `libonnxruntime.so`.

Arch's build of the CUDA backend calls cuDNN without naming it as a library it needs, so retina loads `libcudnn.so.9` into the process first. Elsewhere, that loads what the backend would load anyway.

The models are InsightFace's, from its model zoo. They are for non-commercial research only, and are neither part of this crate nor fetched by it:

```text
https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip
    sha256 80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f
    holds det_10g.onnx, w600k_r50.onnx, and the landmarker's 2d106det.onnx
https://github.com/deepinsight/insightface/releases/download/model-zoo/inswapper_128.onnx
    sha256 e4a3f08c753cb72d04e10aa0f7dbe3deebbf39567d4ead6dce08e98aa49e16af
```

The enhancer takes FaceFusion's ONNX export of GFPGAN v1.4. GFPGAN's code is Apache-2.0, but for parts under non-commercial terms, and its models come with no license of their own. It too is neither part of this crate nor fetched by it:

```text
https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/gfpgan_1.4.onnx
    sha256 accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385
```

AlphaFace's swapper is FaceFusion's ONNX export too, for non-commercial use only, and likewise neither part of this crate nor fetched by it:

```text
https://github.com/facefusion/facefusion-assets/releases/download/models-3.9.0/alphaface_256.onnx
    sha256 efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2
```

## Features

All features are opt-in:

- `tracing`: spans around each picture the face stages work on.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p retina`. The tests that need no GPU check the alignment, SCRFD's decoding, the ONNX reader, the rewrite into mixed precision, the paste masks against InsightFace's and FaceFusion's own, the outline masks, and the tracker. Graphs are checked against the same arithmetic on the CPU, placements carrying state from run to run, and large weights loading from memory. The rest return early unless these are set:

- `RETINA_MODELS` names the models' directory. The models then load and run on GPU 0, and the swapper's latent is checked against InsightFace's. With `gfpgan_1.4.onnx` and `alphaface_256.onnx` beside them, the enhancer and AlphaFace load too, and AlphaFace takes identities as they are.
- `RETINA_FACES` names a directory of photos: `reference.jpg` and `same.jpg` of one person, and `stranger.jpg` of another. Faces are then found with their landmarks in place, and outlined by the landmarker with `2d106det.onnx` beside the models; one person is told from another, the GPU's view of a decoded picture matches the CPU's of the photo, and a swapped face takes the reference's identity, with each swapper there is. A blurred face comes back from the enhancer sharper and still the same person, at half the change for half the strength. Each swapper and the enhancer give, in mixed precision, what they give in single to within a level or two.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
