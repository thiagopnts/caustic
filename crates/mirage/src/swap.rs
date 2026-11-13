//! The stage mirage runs between its hubs: the faces of the first video
//! track swapped, any other video withheld, and everything else as it came.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use caustic::codec::{AnyFrame, Kind};
use caustic::frame::Frame;
use caustic::gpu::cuda::ops::ToNv12;
use caustic::gpu::cuda::{AnyDecoder, Device, Encodable, Encoder, EncoderConfig};
use caustic::stage::{Emit, Stage, drop_late, retain, transcode};
use caustic::track::{TrackEvent, TrackInfo};
use clap::ValueEnum;
use diffract::dreamid::{self, DreamSwap, Weights};
use retina::Precision;
use retina::face::{
    Detected, Detector, Enhancer, FaceDetector, FaceEnhancer, FaceSwapper, Faces,
    Identity, Pictures, SwapModel, Swapper,
};
use retina::image::RgbImage;
use retina::landmark::Landmarker;

/// InsightFace's model files, as buffalo_l and its model zoo name them.
pub const DETECTOR: &str = "det_10g.onnx";
pub const RECOGNIZER: &str = "w600k_r50.onnx";
/// GFPGAN v1.4, as FaceFusion exports it.
pub const ENHANCER: &str = "gfpgan_1.4.onnx";
/// InsightFace's 106-point landmarker, from buffalo_l, which outlines faces
/// for DreamID-V's masks.
pub const LANDMARKER: &str = "2d106det.onnx";

/// The model that swaps the faces.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, ValueEnum)]
pub enum Swap {
    /// InsightFace's inswapper_128.onnx: 128×128 faces, in about 6 ms.
    #[default]
    Inswapper,
    /// AlphaFace's alphaface_256.onnx, as FaceFusion exports it: 256×256
    /// faces, robust to pose, in about 21 ms.
    Alphaface,
    /// DreamID-V's video diffusion, from dreamidv.pth, Wan2.1_VAE.pth, and
    /// context.pth, with 2d106det.onnx to outline the faces: each person's
    /// face remade with its expression, pose, and light, a window of 81
    /// pictures at a time, in about 5 minutes a window and person at 720p
    /// on an RTX 5090. For files only.
    Dreamid,
}

impl Swap {
    /// The model's files, in the models' directory.
    pub fn files(self) -> &'static [&'static str] {
        match self {
            Self::Inswapper => &["inswapper_128.onnx"],
            Self::Alphaface => &["alphaface_256.onnx"],
            Self::Dreamid => &[
                dreamid::TRANSFORMER,
                dreamid::VAE,
                dreamid::TEXT,
                LANDMARKER,
            ],
        }
    }

    /// The swapper for a frame at a time, or `None` for a video model.
    fn model(self) -> Option<SwapModel> {
        match self {
            Self::Inswapper => Some(SwapModel::Inswapper),
            Self::Alphaface => Some(SwapModel::AlphaFace),
            Self::Dreamid => None,
        }
    }
}

/// What the swap is built from.
#[derive(Clone, Debug)]
pub struct Settings {
    /// The CUDA device.
    pub gpu: usize,
    /// The directory of InsightFace's models.
    pub models: PathBuf,
    /// The face to put on the stream's faces.
    pub identity: Identity,
    /// Its photo, for a video model.
    pub photo: RgbImage,
    /// The largest area of the frames a video model sees, in pixels.
    pub area: u32,
    /// Whether a video model swaps everyone at once.
    pub together: bool,
    /// The model that swaps them.
    pub swap: Swap,
    /// The arithmetic the swapper and the enhancer run in.
    pub precision: Precision,
    /// The video's bitrate after the swap.
    pub bitrate: u32,
    /// Which faces to swap.
    pub faces: Faces,
    /// How far GFPGAN restores the swapped faces, from 0 to 1, if at all.
    pub enhance: Option<f32>,
    /// How far behind the wall clock a picture may run before it is
    /// dropped, for live streams; `None` for a file job, which takes them
    /// all.
    pub budget: Option<Duration>,
}

/// The stage between mirage's hubs, re-encoding the swapped video as `D`.
/// It is built on the process's own thread, which opens the device.
///
/// Only the first video track goes on, swapped: another rendition would
/// carry the original faces. If that track cannot be decoded, or the models
/// do not load, its frames are withheld rather than passed on as they came.
pub fn stage<D: Encodable>(
    settings: Settings,
) -> Result<impl Stage<In = TrackEvent, Out = TrackEvent>, retina::Error> {
    let device = Device::open(settings.gpu)?;
    log::info!("swapping faces on {}", device.name());
    let mut video = None;
    let keep = move |track: &TrackInfo| match track.kind() {
        Kind::Video => *video.get_or_insert(track.id) == track.id,
        _ => true,
    };
    let swap = move |track: &TrackInfo| {
        (track.kind() == Kind::Video).then(|| {
            match chain::<D>(&device, track, &settings) {
                Ok(chain) => Video::Swapping(chain),
                Err(error) => {
                    log::error!(
                        "track {} cannot be swapped, so it is withheld: {error}",
                        track.id
                    );
                    Video::Withheld
                }
            }
        })
    };
    Ok(retain(keep).then(transcode::<D, _, _>(swap)))
}

/// Why a track's chain could not be built.
#[derive(Debug)]
enum ChainError {
    Faces(retina::Error),
    Video(diffract::Error),
}

impl std::fmt::Display for ChainError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Faces(error) => error.fmt(f),
            Self::Video(error) => error.fmt(f),
        }
    }
}

impl From<retina::Error> for ChainError {
    fn from(error: retina::Error) -> Self {
        Self::Faces(error)
    }
}

impl From<diffract::Error> for ChainError {
    fn from(error: diffract::Error) -> Self {
        Self::Video(error)
    }
}

impl From<caustic::gpu::cuda::Error> for ChainError {
    fn from(error: caustic::gpu::cuda::Error) -> Self {
        Self::Faces(error.into())
    }
}

/// A video track's chain, by the swapper: a frame at a time, or a window of
/// them.
fn chain<D: Encodable>(
    device: &Device,
    track: &TrackInfo,
    settings: &Settings,
) -> Result<
    Chain<
        impl Stage<In = AnyFrame, Out = Frame<D>> + use<D>,
        impl Stage<In = AnyFrame, Out = Frame<D>> + use<D>,
    >,
    ChainError,
> {
    match settings.swap.model() {
        Some(model) => Ok(Chain::Frames(frames::<D>(device, track, settings, model)?)),
        None => Ok(Chain::Windows(windows::<D>(device, track, settings)?)),
    }
}

/// The chain of a swapper of a frame at a time: decoded on NVDEC, late
/// pictures shed, ten bits turned to eight, faces found, swapped, and
/// restored if asked, and encoded on NVENC.
fn frames<D: Encodable>(
    device: &Device,
    track: &TrackInfo,
    settings: &Settings,
    model: SwapModel,
) -> Result<impl Stage<In = AnyFrame, Out = Frame<D>> + use<D>, retina::Error> {
    let decode = AnyDecoder::new(device, track)?;
    let detector = Detector::load(device, &settings.models.join(DETECTOR))?;
    let swapper = Swapper::load(
        device,
        model,
        settings.precision,
        &settings.models.join(settings.swap.files()[0]),
        &settings.identity,
    )?;
    let enhance = settings
        .enhance
        .map(|strength| {
            let enhancer = Enhancer::load(
                device,
                &settings.models.join(ENHANCER),
                settings.precision,
            )?;
            Ok::<_, retina::Error>(
                FaceEnhancer::new(device, enhancer, settings.faces)
                    .with_strength(strength),
            )
        })
        .transpose()?;
    let rate = track.video().and_then(|video| video.frame_rate);
    let encode = Encoder::<D>::new(device, EncoderConfig::new(settings.bitrate, rate))?;
    log::info!(
        "track {}: swapping faces with {:?} in {:?} precision{}, out as {}",
        track.id,
        settings.swap,
        settings.precision,
        if enhance.is_some() {
            " and restoring them"
        } else {
            ""
        },
        D::NAME
    );
    Ok(decode
        .then(drop_late(settings.budget.unwrap_or(Duration::MAX)))
        .then(ToNv12::new(device))
        .then(FaceDetector::new(device, detector))
        .then(Meter::new())
        .then(FaceSwapper::new(device, swapper, settings.faces))
        .then(enhance)
        .then(Pictures)
        .then(encode))
}

/// The chain of DreamID-V: decoded on NVDEC, ten bits turned to eight,
/// faces found, a window of pictures swapped at a time, and encoded on
/// NVENC.
fn windows<D: Encodable>(
    device: &Device,
    track: &TrackInfo,
    settings: &Settings,
) -> Result<impl Stage<In = AnyFrame, Out = Frame<D>> + use<D>, ChainError> {
    let decode = AnyDecoder::new(device, track)?;
    let detector = Detector::load(device, &settings.models.join(DETECTOR))?;
    let landmarker = Landmarker::load(device, &settings.models.join(LANDMARKER))?;
    let weights = Weights::open(&settings.models)?;
    let mut options = dreamid::Settings::default();
    options.area = settings.area;
    options.faces = settings.faces;
    options.together = settings.together;
    let swap =
        DreamSwap::new(device, weights, landmarker, settings.photo.clone(), options)?;
    let rate = track.video().and_then(|video| video.frame_rate);
    let encode = Encoder::<D>::new(device, EncoderConfig::new(settings.bitrate, rate))?;
    log::info!(
        "track {}: swapping faces with DreamID-V at up to {} pixels a frame, out as {}",
        track.id,
        settings.area,
        D::NAME
    );
    Ok(decode
        .then(ToNv12::new(device))
        .then(FaceDetector::new(device, detector))
        .then(Meter::new())
        .then(swap)
        .then(encode))
}

/// Checks that `models` holds every file `swap` takes.
///
/// # Errors
///
/// A file is missing, named in the message.
pub fn check_models(models: &Path, swap: Swap) -> Result<(), String> {
    for file in swap.files() {
        let path = models.join(file);
        if !path.is_file() {
            return Err(format!("no {}", path.display()));
        }
    }
    Ok(())
}

/// One of two chains, as the swapper needs.
enum Chain<F, W> {
    Frames(F),
    Windows(W),
}

impl<F, W> Stage for Chain<F, W>
where
    F: Stage<In = AnyFrame>,
    W: Stage<In = AnyFrame, Out = F::Out>,
{
    type In = AnyFrame;
    type Out = F::Out;

    fn push(&mut self, frame: AnyFrame, out: &mut impl Emit<F::Out>) {
        match self {
            Self::Frames(chain) => chain.push(frame, out),
            Self::Windows(chain) => chain.push(frame, out),
        }
    }

    fn flush(&mut self, out: &mut impl Emit<F::Out>) {
        match self {
            Self::Frames(chain) => chain.flush(out),
            Self::Windows(chain) => chain.flush(out),
        }
    }
}

/// A video track's frames: swapped, or withheld when they cannot be.
enum Video<S> {
    Swapping(S),
    Withheld,
}

impl<S: Stage<In = AnyFrame>> Stage for Video<S> {
    type In = AnyFrame;
    type Out = S::Out;

    fn push(&mut self, frame: AnyFrame, out: &mut impl Emit<S::Out>) {
        if let Self::Swapping(chain) = self {
            chain.push(frame, out);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<S::Out>) {
        if let Self::Swapping(chain) = self {
            chain.flush(out);
        }
    }
}

/// Counts the pictures and faces going by, and logs their rates every few
/// seconds.
struct Meter {
    since: Instant,
    pictures: u32,
    faces: usize,
}

/// How often [`Meter`] logs.
const EVERY: Duration = Duration::from_secs(5);

impl Meter {
    fn new() -> Self {
        Self {
            since: Instant::now(),
            pictures: 0,
            faces: 0,
        }
    }
}

impl Stage for Meter {
    type In = Detected;
    type Out = Detected;

    fn push(&mut self, detected: Detected, out: &mut impl Emit<Detected>) {
        self.pictures += 1;
        self.faces += detected.faces.len();
        let elapsed = self.since.elapsed();
        if elapsed >= EVERY {
            log::info!(
                "{:.1} pictures a second, {:.1} faces each",
                f64::from(self.pictures) / elapsed.as_secs_f64(),
                self.faces as f64 / f64::from(self.pictures)
            );
            *self = Self::new();
        }
        out.emit(detected);
    }
}
