//! Face models, each a part of its own, on pictures in GPU memory: from
//! InsightFace, SCRFD finds faces, ArcFace tells who they are, and inswapper
//! puts another identity on them; AlphaFace swaps them too, at twice the
//! size, and GFPGAN restores them.
//!
//! As stages, [`FaceDetector`], then [`FaceSwapper`] and [`FaceEnhancer`],
//! go between a decoder and an encoder, and [`Pictures`] leaves the faces
//! behind for the encoder. The faces travel with their picture in
//! [`Detected`], so any stage that works on faces, a blur say, can follow
//! the detector.

use std::path::Path;

use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use lens_cuda::ops::{
    Affine, Border, Colorimetry, Filter, Normalize, Paste, Warp, blend, warp,
};
use lens_cuda::{Blank, Cuda, CudaBuffer, Device, read, write};
use lumen::picture::Picture;
use lumen::stage::{Emit, Stage};

use crate::align::{ffhq, scale_and_angle, similarity, template};
use crate::mask::{box_mask, paste_mask};
use crate::model::Tensor;
use crate::onnx::last_initializer;
use crate::scrfd::{Face, decode, suppress};
use crate::{Error, Model, Precision};

/// SCRFD's input side, as InsightFace runs it.
const DETECTOR_SIDE: u32 = 640;
/// SCRFD's strides: its outputs are each one's scores, then each one's
/// boxes, then each one's landmarks.
const STRIDES: [u32; 3] = [8, 16, 32];
/// ArcFace's crop side, and GFPGAN's.
const RECOGNIZER_SIDE: u32 = 112;
const ENHANCER_SIDE: u32 = 512;
/// ArcFace's embedding, and inswapper's latent, are this long.
const EMBEDDING: usize = 512;

/// SCRFD, which finds faces and their five landmarks: InsightFace's
/// `det_10g.onnx`, from buffalo_l.
#[derive(Debug)]
pub struct Detector {
    model: Model,
    /// The least score a face is kept at.
    pub threshold: f32,
    /// How far two faces may overlap before only the better is kept, as a
    /// ratio of their union.
    pub overlap: f32,
}

impl Detector {
    /// SCRFD from `path` on `device`, at 640×640, keeping faces from a score
    /// of 0.5, and the better of two that overlap past 0.4, as InsightFace
    /// does.
    ///
    /// # Errors
    ///
    /// The model does not load, or is not an SCRFD with landmarks.
    pub fn load(device: &Device, path: &Path) -> Result<Self, Error> {
        let model = Model::load(
            device,
            path,
            &[("?", i64::from(DETECTOR_SIDE))],
            Precision::Single,
        )?;
        if model.inputs().len() != 1 || model.outputs().len() != 9 {
            return Err(Error::Model {
                path: path.to_owned(),
                message: "an SCRFD of one input and nine outputs, landmarks among them"
                    .into(),
            });
        }
        Ok(Self {
            model,
            threshold: 0.5,
            overlap: 0.4,
        })
    }

    /// The model under the detector.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The faces in `picture`, NV12 or P010, best first, in its pixels.
    ///
    /// # Errors
    ///
    /// The GPU or ONNX Runtime fails.
    pub fn detect(
        &mut self,
        device: &Device,
        picture: &CudaBuffer,
    ) -> Result<Vec<Face>, Error> {
        let format = picture.format();
        let (fit, scale) = letterbox(format.width, format.height);
        let sampling = Warp {
            map: Affine::resize((format.width, format.height), fit),
            size: (DETECTOR_SIDE, DETECTOR_SIDE),
            extent: fit,
            border: Border::Edge,
            filter: Filter::Bilinear,
            normalize: Normalize::uniform(127.5, 128.0),
            colors: Colorimetry::assumed(format.height),
        };
        warp(device, picture, &sampling, &self.model.inputs()[0])?;
        self.faces(device, scale)
    }

    /// The faces in `image`, best first, in its pixels.
    ///
    /// # Errors
    ///
    /// The GPU or ONNX Runtime fails.
    pub fn detect_rgb(
        &mut self,
        device: &Device,
        image: &RgbImage,
    ) -> Result<Vec<Face>, Error> {
        let (fit, scale) = letterbox(image.width(), image.height());
        let tensor = sample_rgb(
            image,
            Affine::resize(image.dimensions(), fit),
            (DETECTOR_SIDE, DETECTOR_SIDE),
            fit,
            Border::Edge,
            Normalize::uniform(127.5, 128.0),
        );
        write(device, &self.model.inputs()[0], &tensor)?;
        self.faces(device, scale)
    }

    /// Runs SCRFD on its input, and decodes its faces, in input pixels
    /// divided by `scale`.
    fn faces(&mut self, device: &Device, scale: f32) -> Result<Vec<Face>, Error> {
        self.model.run()?;
        let outputs = self.model.outputs();
        let fetch = |tensor: &Tensor| -> Result<Vec<f32>, Error> {
            let mut values = vec![0.0; tensor.len()];
            read(device, tensor, &mut values)?;
            Ok(values)
        };
        let mut faces = Vec::new();
        for (level, stride) in STRIDES.into_iter().enumerate() {
            let scores = fetch(&outputs[level])?;
            let boxes = fetch(&outputs[level + 3])?;
            let points = fetch(&outputs[level + 6])?;
            decode(
                stride,
                DETECTOR_SIDE,
                &scores,
                &boxes,
                &points,
                self.threshold,
                &mut faces,
            );
        }
        suppress(&mut faces, self.overlap);
        Ok(faces
            .into_iter()
            .map(|face| face.scaled(1.0 / scale))
            .collect())
    }
}

/// Where SCRFD's input holds a picture `width` × `height`: resized to fit
/// its square, its aspect kept, at the top left, as InsightFace places it;
/// and the scale from the picture to the input, as InsightFace takes it,
/// from the heights.
fn letterbox(width: u32, height: u32) -> ((u32, u32), f32) {
    let side = DETECTOR_SIDE as f32;
    let ratio = height as f32 / width.max(1) as f32;
    let (fit_width, fit_height) = if ratio > 1.0 {
        ((side / ratio) as u32, DETECTOR_SIDE)
    } else {
        (DETECTOR_SIDE, (side * ratio) as u32)
    };
    (
        (fit_width.max(1), fit_height.max(1)),
        fit_height.max(1) as f32 / height.max(1) as f32,
    )
}

/// A face's identity: ArcFace's embedding, of unit length.
#[derive(Clone, PartialEq, Debug)]
pub struct Identity(Vec<f32>);

impl Identity {
    /// The identity of `embedding`, an ArcFace embedding such as one stored
    /// earlier, scaled to unit length.
    ///
    /// # Errors
    ///
    /// The embedding has no length.
    pub fn new(embedding: Vec<f32>) -> Result<Self, Error> {
        Self::normalized(embedding)
    }

    /// The embedding, of unit length.
    pub fn embedding(&self) -> &[f32] {
        &self.0
    }

    /// How alike two faces are: the cosine of their embeddings, near 1 for
    /// the same person, and near 0 for strangers.
    pub fn similarity(&self, other: &Self) -> f32 {
        self.0.iter().zip(&other.0).map(|(a, b)| a * b).sum()
    }

    fn normalized(mut values: Vec<f32>) -> Result<Self, Error> {
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
        if !norm.is_normal() {
            return Err(Error::Face("an embedding of no length".into()));
        }
        for value in &mut values {
            *value /= norm;
        }
        Ok(Self(values))
    }
}

/// ArcFace, which tells who a face is: InsightFace's `w600k_r50.onnx`, from
/// buffalo_l.
#[derive(Debug)]
pub struct Recognizer {
    model: Model,
}

impl Recognizer {
    /// ArcFace from `path` on `device`.
    ///
    /// # Errors
    ///
    /// The model does not load, or is not an ArcFace of 512 dimensions.
    pub fn load(device: &Device, path: &Path) -> Result<Self, Error> {
        let model = Model::load(device, path, &[("None", 1)], Precision::Single)?;
        if model.outputs().first().map(Tensor::len) != Some(EMBEDDING) {
            return Err(Error::Model {
                path: path.to_owned(),
                message: format!("an ArcFace embedding {EMBEDDING} long"),
            });
        }
        Ok(Self { model })
    }

    /// The model under the recognizer.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The identity of `face`, in `picture`.
    ///
    /// # Errors
    ///
    /// The face cannot be aligned, or the GPU or ONNX Runtime fails.
    pub fn identify(
        &mut self,
        device: &Device,
        picture: &CudaBuffer,
        face: &Face,
    ) -> Result<Identity, Error> {
        let sampling = Warp {
            map: from_crop(face, RECOGNIZER_SIDE)?,
            size: (RECOGNIZER_SIDE, RECOGNIZER_SIDE),
            extent: (RECOGNIZER_SIDE, RECOGNIZER_SIDE),
            border: Border::Black,
            filter: Filter::Bilinear,
            normalize: Normalize::uniform(127.5, 127.5),
            colors: Colorimetry::assumed(picture.format().height),
        };
        warp(device, picture, &sampling, &self.model.inputs()[0])?;
        self.embedding(device)
    }

    /// The identity of `face`, in `image`.
    ///
    /// # Errors
    ///
    /// The face cannot be aligned, or the GPU or ONNX Runtime fails.
    pub fn identify_rgb(
        &mut self,
        device: &Device,
        image: &RgbImage,
        face: &Face,
    ) -> Result<Identity, Error> {
        let side = RECOGNIZER_SIDE;
        let tensor = sample_rgb(
            image,
            from_crop(face, side)?,
            (side, side),
            (side, side),
            Border::Black,
            Normalize::uniform(127.5, 127.5),
        );
        write(device, &self.model.inputs()[0], &tensor)?;
        self.embedding(device)
    }

    fn embedding(&mut self, device: &Device) -> Result<Identity, Error> {
        self.model.run()?;
        let mut embedding = vec![0.0; EMBEDDING];
        read(device, &self.model.outputs()[0], &mut embedding)?;
        Identity::normalized(embedding)
    }
}

/// The identity of the largest face in the image at `path`, a JPEG or PNG,
/// turned upright as its EXIF orientation says: the face to swap in.
///
/// A face that fills the photo, as in a tight crop, is larger than SCRFD's
/// anchors reach, so a photo without a face is looked at again in the middle
/// of a gray border half its size on every side.
///
/// # Errors
///
/// The image cannot be read or decoded, shows no face, or the GPU or ONNX
/// Runtime fails.
pub fn identity_of(
    device: &Device,
    detector: &mut Detector,
    recognizer: &mut Recognizer,
    path: &Path,
) -> Result<Identity, Error> {
    let largest = |faces: Vec<Face>| {
        faces
            .into_iter()
            .max_by(|a, b| a.area().total_cmp(&b.area()))
    };
    let image = open_rgb(path)?;
    let (image, face) = match largest(detector.detect_rgb(device, &image)?) {
        Some(face) => (image, face),
        None => {
            let framed = framed(&image);
            let face =
                largest(detector.detect_rgb(device, &framed)?).ok_or_else(|| {
                    Error::NoFace {
                        path: path.to_owned(),
                    }
                })?;
            (framed, face)
        }
    };
    log::info!(
        "{}: a face of {:.0} pixels, at a score of {:.2}",
        path.display(),
        face.area(),
        face.score
    );
    recognizer.identify_rgb(device, &image, &face)
}

/// `image` in the middle of a gray canvas twice its size each way.
fn framed(image: &RgbImage) -> RgbImage {
    let (width, height) = image.dimensions();
    let mut canvas = RgbImage::from_pixel(width * 2, height * 2, image::Rgb([128; 3]));
    image::imageops::replace(
        &mut canvas,
        image,
        i64::from(width / 2),
        i64::from(height / 2),
    );
    canvas
}

/// The image at `path`, a JPEG or PNG, in RGB, turned upright as its EXIF
/// orientation says: a photo of a face, for a swap.
///
/// # Errors
///
/// The image cannot be read or decoded.
pub fn open_rgb(path: &Path) -> Result<RgbImage, Error> {
    let read = |source| Error::Read {
        path: path.to_owned(),
        source,
    };
    let decoded = |source| Error::Image {
        path: path.to_owned(),
        source,
    };
    let mut decoder = ImageReader::open(path)
        .map_err(read)?
        .with_guessed_format()
        .map_err(read)?
        .into_decoder()
        .map_err(decoded)?;
    let orientation = decoder.orientation().map_err(decoded)?;
    let mut image = DynamicImage::from_decoder(decoder).map_err(decoded)?;
    image.apply_orientation(orientation);
    Ok(image.to_rgb8())
}

/// The face swapping models a [`Swapper`] runs. Each takes a face aligned to
/// InsightFace's template, in RGB from 0 to 1, and an identity of 512
/// values, and gives the face back swapped on the same scale.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum SwapModel {
    /// InsightFace's inswapper, `inswapper_128.onnx`: 128×128 faces. An
    /// identity goes through the matrix the model holds, and a face back
    /// through InsightFace's own paste mask.
    #[default]
    Inswapper,
    /// AlphaFace, as FaceFusion exports it, `alphaface_256.onnx`: 256×256
    /// faces, robust to pose. An identity goes in as ArcFace gives it, and a
    /// face back through FaceFusion's soft box, as FaceFusion pastes it.
    AlphaFace,
}

impl SwapModel {
    /// The side of the faces the model swaps.
    pub fn side(self) -> u32 {
        match self {
            Self::Inswapper => 128,
            Self::AlphaFace => 256,
        }
    }
}

/// A face swapping model, which puts an identity on faces: inswapper or
/// AlphaFace.
pub struct Swapper {
    model: Model,
    kind: Kind,
}

/// A swapper's model, and what it needs of its own.
enum Kind {
    /// inswapper, with its matrix from ArcFace's embeddings to its latent
    /// space, row by row: the model's last initializer.
    Inswapper { emap: Vec<f32> },
    /// AlphaFace, which takes ArcFace's embeddings as they are, and
    /// normalizes them itself.
    AlphaFace,
}

impl Swapper {
    /// The swapping model `swap` from `path` on `device`, in `precision`,
    /// putting `identity` on faces. Mixed precision swaps faces in about 60%
    /// of the time, and as single precision does to within a level.
    ///
    /// # Errors
    ///
    /// The model does not load, or is not such a model: inswapper of
    /// 128×128 faces with a 512×512 identity matrix, or AlphaFace of
    /// 256×256 faces.
    pub fn load(
        device: &Device,
        swap: SwapModel,
        precision: Precision,
        path: &Path,
        identity: &Identity,
    ) -> Result<Self, Error> {
        let malformed = |message: String| Error::Model {
            path: path.to_owned(),
            message,
        };
        let (model, kind) = match swap {
            SwapModel::Inswapper => {
                let model = Model::load(device, path, &[], precision)?;
                let emap = last_initializer(path)?;
                if emap.dims != [EMBEDDING as i64, EMBEDDING as i64] {
                    return Err(malformed(format!(
                        "an inswapper with a 512×512 identity matrix, not one of {:?}",
                        emap.dims
                    )));
                }
                (model, Kind::Inswapper { emap: emap.data })
            }
            // FaceFusion's export leaves its batch open.
            SwapModel::AlphaFace => {
                let model = Model::load(device, path, &[("batch", 1)], precision)?;
                (model, Kind::AlphaFace)
            }
        };
        let side = swap.side();
        let face = 3 * (side * side) as usize;
        let ready = model.input("target").is_some_and(|t| t.len() == face)
            && model.input("source").is_some_and(|t| t.len() == EMBEDDING)
            && model.output("output").is_some_and(|t| t.len() == face);
        if !ready {
            return Err(malformed(format!(
                "a {swap:?} of {side}×{side} faces and identities of {EMBEDDING}"
            )));
        }
        let mut swapper = Self { model, kind };
        swapper.set_identity(device, identity)?;
        Ok(swapper)
    }

    /// The model under the swapper.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Which swapping model it is.
    pub fn swap_model(&self) -> SwapModel {
        match self.kind {
            Kind::Inswapper { .. } => SwapModel::Inswapper,
            Kind::AlphaFace => SwapModel::AlphaFace,
        }
    }

    /// Puts `identity` on the faces swapped from now on: for inswapper, its
    /// embedding taken to inswapper's latent space, of unit length; for
    /// AlphaFace, the embedding itself.
    ///
    /// # Errors
    ///
    /// The GPU fails.
    pub fn set_identity(
        &mut self,
        device: &Device,
        identity: &Identity,
    ) -> Result<(), Error> {
        let latent = match &self.kind {
            Kind::Inswapper { emap } => Some(latent(emap, identity)?),
            Kind::AlphaFace => None,
        };
        if let Some(source) = self.model.input("source") {
            write(
                device,
                source,
                latent.as_ref().unwrap_or(identity).embedding(),
            )?;
        }
        Ok(())
    }

    /// Swaps `face`, found in `source`, into `frame`, which holds a copy of
    /// `source` or of what an earlier swap made of it.
    ///
    /// # Errors
    ///
    /// The face cannot be aligned, or the GPU or ONNX Runtime fails.
    pub fn swap(
        &mut self,
        device: &Device,
        source: &CudaBuffer,
        frame: &mut Blank,
        face: &Face,
    ) -> Result<(), Error> {
        let side = self.swap_model().side();
        let to_crop = to_crop(face, side)?;
        let from_crop = to_crop
            .invert()
            .ok_or_else(|| Error::Face("a crop with no inverse".into()))?;
        let colors = Colorimetry::assumed(source.format().height);
        // From 0 to 1, in and out.
        let unit = Normalize::uniform(0.0, 255.0);
        let sampling = Warp {
            map: from_crop,
            size: (side, side),
            extent: (side, side),
            border: Border::Black,
            filter: Filter::Bilinear,
            normalize: unit,
            colors,
        };
        let target = self
            .model
            .input("target")
            .ok_or_else(|| Error::Face("no target".into()))?;
        warp(device, source, &sampling, target)?;
        self.model.run()?;
        let mask = match self.kind {
            Kind::Inswapper { .. } => {
                let (scale, angle) = scale_and_angle(&to_crop);
                paste_mask(side, scale, angle)
            }
            Kind::AlphaFace => box_mask(side),
        };
        let paste = Paste {
            map: to_crop,
            size: side,
            normalize: unit,
            mask,
            opacity: 1.0,
            colors,
        };
        let output = self
            .model
            .output("output")
            .ok_or_else(|| Error::Face("no output".into()))?;
        blend(device, frame, output, &paste)?;
        Ok(())
    }
}

/// `identity` taken to inswapper's latent space through `emap`, its matrix
/// from ArcFace's embeddings, and normalized.
fn latent(emap: &[f32], identity: &Identity) -> Result<Identity, Error> {
    let mut latent = vec![0.0_f32; EMBEDDING];
    for (value, row) in identity
        .embedding()
        .iter()
        .zip(emap.as_chunks::<EMBEDDING>().0)
    {
        for (latent, weight) in latent.iter_mut().zip(row) {
            *latent += value * weight;
        }
    }
    Identity::normalized(latent)
}

impl std::fmt::Debug for Swapper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Swapper")
            .field("swap_model", &self.swap_model())
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

/// GFPGAN v1.4, which restores faces: a face aligned to FFHQ's template in a
/// 512×512 crop, in RGB from −1 to 1, comes back restored on the same scale.
/// FaceFusion's export, `gfpgan_1.4.onnx`, is one such model.
#[derive(Debug)]
pub struct Enhancer {
    model: Model,
}

impl Enhancer {
    /// GFPGAN from `path` on `device`, in `precision`. Mixed precision
    /// restores faces in about 80% of the time, and as single precision does
    /// to within a level.
    ///
    /// # Errors
    ///
    /// The model does not load, or does not take one 512×512 RGB face and
    /// give one back.
    pub fn load(
        device: &Device,
        path: &Path,
        precision: Precision,
    ) -> Result<Self, Error> {
        let model = Model::load(device, path, &[], precision)?;
        let face = 3 * (ENHANCER_SIDE * ENHANCER_SIDE) as usize;
        let ready = matches!(model.inputs(), [input] if input.len() == face)
            && matches!(model.outputs(), [output] if output.len() == face);
        if !ready {
            return Err(Error::Model {
                path: path.to_owned(),
                message: "a GFPGAN, of one 512×512 RGB face in and one out".into(),
            });
        }
        Ok(Self { model })
    }

    /// The model under the enhancer.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// Restores `face`, found in `source`, into `frame`, which holds a copy
    /// of `source` or of what an earlier stage made of it. The restored face
    /// goes in `strength` of the way, from 0 to 1: all of it at 1.
    ///
    /// # Errors
    ///
    /// The face cannot be aligned, or the GPU or ONNX Runtime fails.
    pub fn enhance(
        &mut self,
        device: &Device,
        source: &CudaBuffer,
        frame: &mut Blank,
        face: &Face,
        strength: f32,
    ) -> Result<(), Error> {
        let to_crop = aligned(face, &ffhq(ENHANCER_SIDE))?;
        let from_crop = to_crop
            .invert()
            .ok_or_else(|| Error::Face("a crop with no inverse".into()))?;
        let colors = Colorimetry::assumed(source.format().height);
        // From −1 to 1, in and out, as GFPGAN was trained.
        let signed = Normalize::uniform(127.5, 127.5);
        let sampling = Warp {
            map: from_crop,
            size: (ENHANCER_SIDE, ENHANCER_SIDE),
            extent: (ENHANCER_SIDE, ENHANCER_SIDE),
            border: Border::Black,
            filter: Filter::Bilinear,
            normalize: signed,
            colors,
        };
        warp(device, source, &sampling, &self.model.inputs()[0])?;
        self.model.run()?;
        let paste = Paste {
            map: to_crop,
            size: ENHANCER_SIDE,
            normalize: signed,
            mask: box_mask(ENHANCER_SIDE),
            opacity: strength,
            colors,
        };
        blend(device, frame, &self.model.outputs()[0], &paste)?;
        Ok(())
    }
}

/// The similarity from `face`'s landmarks to `template`'s: from picture
/// pixels to the crop's.
fn aligned(face: &Face, template: &[(f64, f64); 5]) -> Result<Affine, Error> {
    let landmarks = face.landmarks.map(|(x, y)| (f64::from(x), f64::from(y)));
    similarity(&landmarks, template)
        .ok_or_else(|| Error::Face("landmarks that coincide".into()))
}

/// The similarity from `face`'s landmarks to where InsightFace's crop
/// `side` pixels a side puts them: from picture pixels to crop pixels.
fn to_crop(face: &Face, side: u32) -> Result<Affine, Error> {
    aligned(face, &template(side))
}

/// The map from a crop's pixels to the picture's: what `warp` samples by.
fn from_crop(face: &Face, side: u32) -> Result<Affine, Error> {
    to_crop(face, side)?
        .invert()
        .ok_or_else(|| Error::Face("a crop with no inverse".into()))
}

/// `image` sampled through `map`, from each tensor pixel to the image's,
/// into a planar RGB tensor of `size`, as lens-cuda's `warp` samples
/// pictures: bilinear, rounded to 8 bits, then normalized; black past
/// `extent`.
fn sample_rgb(
    image: &RgbImage,
    map: Affine,
    size: (u32, u32),
    extent: (u32, u32),
    border: Border,
    normalize: Normalize,
) -> Vec<f32> {
    let (width, height) = (i64::from(image.width()), i64::from(image.height()));
    let (out_width, out_height) = (size.0 as usize, size.1 as usize);
    let plane = out_width * out_height;
    let mut tensor = vec![0.0_f32; plane * 3];
    for y in 0..out_height {
        for x in 0..out_width {
            let mut value = [0.0_f32; 3];
            if x < extent.0 as usize && y < extent.1 as usize {
                let (u, v) = map.apply((x as f64, y as f64));
                let (x0, y0) = (u.floor() as i64, v.floor() as i64);
                let (ax, ay) = ((u - u.floor()) as f32, (v - v.floor()) as f32);
                for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
                    for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                        let (mut px, mut py) = (x0 + dx, y0 + dy);
                        if border == Border::Edge {
                            px = px.clamp(0, width - 1);
                            py = py.clamp(0, height - 1);
                        } else if px < 0 || py < 0 || px >= width || py >= height {
                            continue;
                        }
                        let pixel = image.get_pixel(px as u32, py as u32).0;
                        for (value, channel) in value.iter_mut().zip(pixel) {
                            *value += wx * wy * f32::from(channel);
                        }
                    }
                }
                value = value.map(f32::round_ties_even);
            }
            for (channel, value) in value.iter().enumerate() {
                tensor[channel * plane + y * out_width + x] =
                    (value - normalize.mean[channel]) / normalize.std[channel];
            }
        }
    }
    tensor
}

/// A picture, and the faces found in it, best first.
#[derive(Debug)]
pub struct Detected {
    /// The picture.
    pub picture: Picture<Cuda>,
    /// Its faces, in its pixels.
    pub faces: Vec<Face>,
}

/// Finds the faces in each picture: SCRFD as a stage, from pictures, NV12 or
/// P010, to [`Detected`].
///
/// A picture its detector fails on is dropped, and logged, so a face never
/// goes on unseen.
#[derive(Debug)]
pub struct FaceDetector {
    detector: Detector,
    device: Device,
}

impl FaceDetector {
    /// A stage of `detector`, on `device`.
    pub fn new(device: &Device, detector: Detector) -> Self {
        Self {
            detector,
            device: device.clone(),
        }
    }
}

impl Stage for FaceDetector {
    type In = Picture<Cuda>;
    type Out = Detected;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "face_detect", level = "trace", skip_all)
    )]
    fn push(&mut self, picture: Picture<Cuda>, out: &mut impl Emit<Detected>) {
        match self.detector.detect(&self.device, &picture.buffer) {
            Ok(faces) => out.emit(Detected { picture, faces }),
            Err(error) => log::warn!(
                "dropping a picture that faces were not looked for in: {error}"
            ),
        }
    }
}

/// Which faces a stage works on: [`FaceSwapper`] and [`FaceEnhancer`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Faces {
    /// Every face found.
    #[default]
    All,
    /// Only the largest.
    Largest,
}

impl Faces {
    /// The faces of `found` this choice takes.
    fn of(self, found: &[Face]) -> &[Face] {
        match self {
            Self::All => found,
            Self::Largest => found
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.area().total_cmp(&b.area()))
                .map_or(&found[..0], |(at, _)| &found[at..=at]),
        }
    }
}

/// Puts an identity on the faces found in each picture: a [`Swapper`] as a
/// stage, from [`Detected`] NV12 pictures to the same, their faces where
/// they were.
///
/// A picture with no face goes on as it is. One whose faces do not swap is
/// dropped, and logged, so no face goes on unswapped.
#[derive(Debug)]
pub struct FaceSwapper {
    swapper: Swapper,
    device: Device,
    faces: Faces,
}

impl FaceSwapper {
    /// A stage of `swapper`, on `device`, swapping `faces`.
    pub fn new(device: &Device, swapper: Swapper, faces: Faces) -> Self {
        Self {
            swapper,
            device: device.clone(),
            faces,
        }
    }

    /// The swapper, to change the identity it puts on faces.
    pub fn swapper(&mut self) -> &mut Swapper {
        &mut self.swapper
    }

    fn swap(
        &mut self,
        picture: &Picture<Cuda>,
        faces: &[Face],
    ) -> Result<CudaBuffer, Error> {
        let mut frame = self.device.blank(picture.format)?;
        frame.copy_from(&self.device, &picture.buffer)?;
        for face in faces {
            self.swapper
                .swap(&self.device, &picture.buffer, &mut frame, face)?;
        }
        Ok(frame.finish(&self.device)?)
    }
}

impl Stage for FaceSwapper {
    type In = Detected;
    type Out = Detected;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "face_swap", level = "trace", skip_all)
    )]
    fn push(&mut self, detected: Detected, out: &mut impl Emit<Detected>) {
        let faces = self.faces.of(&detected.faces);
        if faces.is_empty() {
            out.emit(detected);
            return;
        }
        match self.swap(&detected.picture, faces) {
            Ok(buffer) => out.emit(Detected {
                picture: Picture {
                    buffer,
                    ..detected.picture
                },
                faces: detected.faces,
            }),
            Err(error) => {
                log::warn!("dropping a picture whose faces did not swap: {error}")
            }
        }
    }
}

/// Restores the faces found in each picture: GFPGAN as a stage, from
/// [`Detected`] NV12 pictures to the same, their faces where they were.
/// After [`FaceSwapper`], it restores the detail a swap's 128×128 face
/// leaves out.
///
/// A picture with no face, or restored at a strength of 0, goes on as it
/// is. One whose faces do not restore goes on as it came, and is logged.
#[derive(Debug)]
pub struct FaceEnhancer {
    enhancer: Enhancer,
    device: Device,
    faces: Faces,
    strength: f32,
}

impl FaceEnhancer {
    /// A stage of `enhancer`, on `device`, restoring `faces` all the way.
    pub fn new(device: &Device, enhancer: Enhancer, faces: Faces) -> Self {
        Self {
            enhancer,
            device: device.clone(),
            faces,
            strength: 1.0,
        }
    }

    /// Restores faces `strength` of the way, from 0, which leaves them as
    /// they were, to 1. A strength outside is taken to its nearer end, and
    /// NaN to 0.
    #[must_use]
    pub fn with_strength(mut self, strength: f32) -> Self {
        self.strength = if strength.is_nan() {
            0.0
        } else {
            strength.clamp(0.0, 1.0)
        };
        self
    }

    fn enhance(
        &mut self,
        picture: &Picture<Cuda>,
        faces: &[Face],
    ) -> Result<CudaBuffer, Error> {
        let mut frame = self.device.blank(picture.format)?;
        frame.copy_from(&self.device, &picture.buffer)?;
        for face in faces {
            self.enhancer.enhance(
                &self.device,
                &picture.buffer,
                &mut frame,
                face,
                self.strength,
            )?;
        }
        Ok(frame.finish(&self.device)?)
    }
}

impl Stage for FaceEnhancer {
    type In = Detected;
    type Out = Detected;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "face_enhance", level = "trace", skip_all)
    )]
    fn push(&mut self, detected: Detected, out: &mut impl Emit<Detected>) {
        let faces = self.faces.of(&detected.faces);
        if faces.is_empty() || self.strength <= 0.0 {
            out.emit(detected);
            return;
        }
        match self.enhance(&detected.picture, faces) {
            Ok(buffer) => out.emit(Detected {
                picture: Picture {
                    buffer,
                    ..detected.picture
                },
                faces: detected.faces,
            }),
            Err(error) => {
                log::warn!("passing on a picture whose faces were not restored: {error}");
                out.emit(detected);
            }
        }
    }
}

/// Leaves each picture's faces behind: from [`Detected`] to its picture, for
/// what follows the face stages, such as an encoder.
#[derive(Clone, Copy, Debug, Default)]
pub struct Pictures;

impl Stage for Pictures {
    type In = Detected;
    type Out = Picture<Cuda>;

    fn push(&mut self, detected: Detected, out: &mut impl Emit<Picture<Cuda>>) {
        out.emit(detected.picture);
    }
}
