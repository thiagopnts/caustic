//! InsightFace's 106 landmarks of a face: `2d106det.onnx`, from buffalo_l,
//! run on a crop around the box a detector found, as InsightFace crops it.

use std::path::Path;

use lens_cuda::ops::{Affine, Border, Colorimetry, Filter, Normalize, Warp, warp};
use lens_cuda::{CudaBuffer, Device, read};

use crate::scrfd::Face;
use crate::{Error, Model, Precision};

/// The landmarks of a face.
pub const LANDMARKS: usize = 106;
/// The landmarker's crop side, and how much wider than a face's box the crop
/// is.
const SIDE: u32 = 192;
const MARGIN: f32 = 1.5;

/// A face's 106 landmarks, in picture pixels, in InsightFace's order: its
/// contour first, in 33 points, the chin then one side's 16 and the
/// other's; then its brows, eyes, nose, and mouth. The contour and brows
/// outline the face.
#[derive(Clone, PartialEq, Debug)]
pub struct Landmarks(Vec<(f32, f32)>);

impl Landmarks {
    /// The 106 points, in InsightFace's order.
    ///
    /// # Errors
    ///
    /// There are not 106 of them.
    pub fn new(points: Vec<(f32, f32)>) -> Result<Self, Error> {
        if points.len() != LANDMARKS {
            return Err(Error::Face(format!(
                "{} landmarks, rather than {LANDMARKS}",
                points.len()
            )));
        }
        Ok(Self(points))
    }

    /// The points.
    pub fn points(&self) -> &[(f32, f32)] {
        &self.0
    }

    /// The contour's 33 points: the chin, then one side's from the ear down,
    /// then the other's.
    pub fn contour(&self) -> &[(f32, f32)] {
        &self.0[..33]
    }
}

/// InsightFace's 106-point landmarker: `2d106det.onnx`, from buffalo_l.
#[derive(Debug)]
pub struct Landmarker {
    model: Model,
}

impl Landmarker {
    /// The landmarker from `path` on `device`.
    ///
    /// # Errors
    ///
    /// The model does not load, or is not a landmarker of 106 points.
    pub fn load(device: &Device, path: &Path) -> Result<Self, Error> {
        let model = Model::load(device, path, &[("None", 1)], Precision::Single)?;
        let shapes = (model.inputs(), model.outputs());
        if shapes.0.len() != 1
            || shapes.1.len() != 1
            || shapes.1[0].len() != 2 * LANDMARKS
        {
            return Err(Error::Model {
                path: path.to_owned(),
                message: format!("a landmarker of one input, and {LANDMARKS} points out"),
            });
        }
        Ok(Self { model })
    }

    /// The model under the landmarker.
    pub fn model(&self) -> &Model {
        &self.model
    }

    /// The landmarks of `face`, found in `picture`, NV12 or P010, in its
    /// pixels.
    ///
    /// # Errors
    ///
    /// The face's box is empty, or the GPU or ONNX Runtime fails.
    pub fn mark(
        &mut self,
        device: &Device,
        picture: &CudaBuffer,
        face: &Face,
    ) -> Result<Landmarks, Error> {
        let map = crop(face)?;
        let sampling = Warp {
            map,
            size: (SIDE, SIDE),
            extent: (SIDE, SIDE),
            border: Border::Black,
            filter: Filter::Bilinear,
            // The model takes 0-255 RGB, and scales it itself.
            normalize: Normalize::uniform(0.0, 1.0),
            colors: Colorimetry::assumed(picture.format().height),
        };
        warp(device, picture, &sampling, &self.model.inputs()[0])?;
        self.model.run()?;
        let mut values = vec![0.0_f32; 2 * LANDMARKS];
        read(device, &self.model.outputs()[0], &mut values)?;
        let half = f64::from(SIDE / 2);
        Landmarks::new(
            values
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&[x, y]| {
                    let (x, y) = map.apply((
                        (f64::from(x) + 1.0) * half,
                        (f64::from(y) + 1.0) * half,
                    ));
                    (x as f32, y as f32)
                })
                .collect(),
        )
    }
}

/// From the landmarker's crop to the picture: a square around `face`'s box
/// center, half again as wide as the box's longer side, as InsightFace
/// crops it.
fn crop(face: &Face) -> Result<Affine, Error> {
    let [left, top, right, bottom] = face.bbox.map(f64::from);
    let side = (right - left).max(bottom - top) * f64::from(MARGIN);
    if side.is_nan() || side <= 0.0 {
        return Err(Error::Face(format!("an empty box: {:?}", face.bbox)));
    }
    let per = side / f64::from(SIDE);
    let half = f64::from(SIDE / 2);
    let (cx, cy) = ((left + right) / 2.0, (top + bottom) / 2.0);
    Ok(Affine([
        per,
        0.0,
        cx - half * per,
        0.0,
        per,
        cy - half * per,
    ]))
}
