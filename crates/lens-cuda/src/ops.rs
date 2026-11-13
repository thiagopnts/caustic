//! Picture operations on the GPU, for stages of any kind: pictures sampled
//! into tensors and tensors blended back, as models' pre- and post-processing
//! do, and ten-bit pictures turned to eight.
//!
//! They queue kernels on the device's stream, after the work that wrote
//! their pictures, and compile, once per device, the first time one runs.

use lumen::picture::{Picture, PictureFormat, PixelFormat};
use lumen::stage::{Emit, Stage};

use crate::kernel::{Param, grid};
use crate::memory::{Blank, Cuda, CudaBuffer, DeviceBytes};
use crate::{Device, Error};

const MODULE: &str = "lens-cuda ops";
const SOURCE: &str = include_str!("ops.cu");
const BLOCK: [u32; 3] = [16, 16, 1];

/// The YUV matrix of a picture's colours.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Matrix {
    /// BT.709, for HD and above.
    #[default]
    Bt709,
    /// BT.601, for SD.
    Bt601,
}

/// The range of a picture's samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Range {
    /// Luma 16–235 and chroma 16–240, as video has it.
    #[default]
    Limited,
    /// Every value, as JPEG has it.
    Full,
}

/// How a picture's YUV samples stand for RGB.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Colorimetry {
    /// The matrix.
    pub matrix: Matrix,
    /// The range.
    pub range: Range,
}

impl Colorimetry {
    /// What decoders assume of a picture `height` lines high when its stream
    /// says nothing: BT.709 from 720 lines, BT.601 below, limited range.
    pub fn assumed(height: u32) -> Self {
        Self {
            matrix: if height >= 720 {
                Matrix::Bt709
            } else {
                Matrix::Bt601
            },
            range: Range::Limited,
        }
    }

    /// From (R, G, B, 1) to (Y, U, V), on 0–255 scales: a 3×4 matrix, by
    /// rows.
    pub fn to_yuv(self) -> [f32; 12] {
        flat(self.yuv())
    }

    /// From (Y, U, V, 1) to (R, G, B), on 0–255 scales: a 3×4 matrix, by
    /// rows.
    pub fn to_rgb(self) -> [f32; 12] {
        flat(invert(self.yuv()))
    }

    fn yuv(self) -> [[f64; 4]; 3] {
        let (kr, kb) = match self.matrix {
            Matrix::Bt709 => (0.2126, 0.0722),
            Matrix::Bt601 => (0.299, 0.114),
        };
        let kg = 1.0 - kr - kb;
        let (luma, offset, chroma) = match self.range {
            Range::Limited => (219.0 / 255.0, 16.0, 224.0 / 255.0),
            Range::Full => (1.0, 0.0, 1.0),
        };
        let (cb, cr) = (chroma / (2.0 * (1.0 - kb)), chroma / (2.0 * (1.0 - kr)));
        [
            [luma * kr, luma * kg, luma * kb, offset],
            [-cb * kr, -cb * kg, cb * (1.0 - kb), 128.0],
            [cr * (1.0 - kr), -cr * kg, -cr * kb, 128.0],
        ]
    }
}

fn flat(m: [[f64; 4]; 3]) -> [f32; 12] {
    let mut out = [0.0; 12];
    for (value, from) in out.iter_mut().zip(m.iter().flatten()) {
        *value = *from as f32;
    }
    out
}

/// The inverse of an affine map, `[A | b]` to `[A⁻¹ | −A⁻¹·b]`; colour
/// matrices are never singular.
fn invert(m: [[f64; 4]; 3]) -> [[f64; 4]; 3] {
    let a = |r: usize, c: usize| m[r][c];
    let det = a(0, 0) * (a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1))
        - a(0, 1) * (a(1, 0) * a(2, 2) - a(1, 2) * a(2, 0))
        + a(0, 2) * (a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0));
    let inverse = [
        [
            a(1, 1) * a(2, 2) - a(1, 2) * a(2, 1),
            a(0, 2) * a(2, 1) - a(0, 1) * a(2, 2),
            a(0, 1) * a(1, 2) - a(0, 2) * a(1, 1),
        ],
        [
            a(1, 2) * a(2, 0) - a(1, 0) * a(2, 2),
            a(0, 0) * a(2, 2) - a(0, 2) * a(2, 0),
            a(0, 2) * a(1, 0) - a(0, 0) * a(1, 2),
        ],
        [
            a(1, 0) * a(2, 1) - a(1, 1) * a(2, 0),
            a(0, 1) * a(2, 0) - a(0, 0) * a(2, 1),
            a(0, 0) * a(1, 1) - a(0, 1) * a(1, 0),
        ],
    ];
    let mut out = [[0.0; 4]; 3];
    for (row, inverse) in out.iter_mut().zip(inverse) {
        for (value, from) in row.iter_mut().zip(inverse) {
            *value = from / det;
        }
        row[3] = -(row[0] * m[0][3] + row[1] * m[1][3] + row[2] * m[2][3]);
    }
    out
}

/// A 2×3 affine map of points, `(x, y) → (a·x + b·y + c, d·x + e·y + f)`, as
/// `[a, b, c, d, e, f]`. Pixels sit at whole coordinates, as in OpenCV.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Affine(pub [f64; 6]);

impl Affine {
    /// The map that leaves every point where it is.
    pub const IDENTITY: Self = Self([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);

    /// Where `point` goes.
    pub fn apply(&self, (x, y): (f64, f64)) -> (f64, f64) {
        let [a, b, c, d, e, f] = self.0;
        (a * x + b * y + c, d * x + e * y + f)
    }

    /// The map back, unless this one collapses the plane.
    pub fn invert(&self) -> Option<Self> {
        let [a, b, c, d, e, f] = self.0;
        let det = a * e - b * d;
        if det.abs() < 1e-12 {
            return None;
        }
        Some(Self([
            e / det,
            -b / det,
            (b * f - c * e) / det,
            -d / det,
            a / det,
            (c * d - a * f) / det,
        ]))
    }

    /// From a picture `to` pixels across to one `from` pixels across, with
    /// pixel centers aligned, as OpenCV's `resize` samples: what [`warp`]
    /// takes to resize a picture.
    pub fn resize(from: (u32, u32), to: (u32, u32)) -> Self {
        let sx = f64::from(from.0) / f64::from(to.0.max(1));
        let sy = f64::from(from.1) / f64::from(to.1.max(1));
        Self([sx, 0.0, 0.5 * sx - 0.5, 0.0, sy, 0.5 * sy - 0.5])
    }

    fn to_f32(self) -> [f32; 6] {
        self.0.map(|value| value as f32)
    }
}

/// What [`warp`] samples outside the picture.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Border {
    /// Black, as OpenCV's `warpAffine` gives by default: for crops.
    #[default]
    Black,
    /// The nearest edge pixel, as OpenCV's `resize` gives: for resizes.
    Edge,
}

/// How [`warp`] samples a picture between its pixels.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[non_exhaustive]
pub enum Filter {
    /// Bilinear, as OpenCV's `warpAffine` and `resize` sample by default:
    /// for crops, and resizes that shrink little.
    #[default]
    Bilinear,
    /// Each tensor pixel the average of the picture over its footprint, as
    /// OpenCV's `INTER_AREA` resize gives: for resizes that shrink, such as
    /// 1080p to 720p, where bilinear sampling would skip pixels. It applies
    /// where the map only scales and shrinks; elsewhere, sampling is
    /// bilinear.
    Area,
}

/// How a model's tensors stand for RGB on a 0–255 scale, per channel:
/// [`warp`] gives each value `v` as `(v − mean) / std`, and [`blend`] takes
/// each tensor value `t` back as `t × std + mean`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Normalize {
    /// The 0–255 value a tensor's 0 stands for, per channel.
    pub mean: [f32; 3],
    /// How many 0–255 levels a tensor's 1 spans, per channel.
    pub std: [f32; 3],
}

impl Normalize {
    /// The same `mean` and `std` for every channel.
    pub fn uniform(mean: f32, std: f32) -> Self {
        Self {
            mean: [mean; 3],
            std: [std; 3],
        }
    }
}

/// How [`warp`] samples a picture into a tensor.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Warp {
    /// From each tensor pixel to where it samples the picture.
    pub map: Affine,
    /// The tensor's width and height.
    pub size: (u32, u32),
    /// The tensor pixels the picture covers, from the top left; the rest are
    /// black, as a letterbox's are.
    pub extent: (u32, u32),
    /// What the picture is outside its edges.
    pub border: Border,
    /// How the picture is sampled between its pixels.
    pub filter: Filter,
    /// How the values are normalized.
    pub normalize: Normalize,
    /// How the picture's YUV stands for RGB.
    pub colors: Colorimetry,
}

/// Samples `picture`, NV12 or P010, into `tensor`: planar RGB `f32`, its
/// channels' rows in turn, as models take them.
///
/// Sampling matches OpenCV's on the picture converted to 8-bit RGB: bilinear,
/// as `warpAffine` and `resize` are, with the result rounded to 8 bits before
/// it is normalized, as models trained on OpenCV's crops expect. Each pixel's
/// chroma is that of its 2×2 block.
///
/// # Errors
///
/// The picture is neither NV12 nor P010, the tensor is too small, or the
/// kernel cannot run.
pub fn warp(
    device: &Device,
    picture: &CudaBuffer,
    warp: &Warp,
    tensor: &impl DeviceBytes,
) -> Result<(), Error> {
    let format = picture.format();
    let kernel = match format.pixels {
        PixelFormat::Nv12 => "warp_nv12",
        PixelFormat::P010 => "warp_p010",
        other => return Err(Error::Unsupported(format!("warping {other:?} pictures"))),
    };
    let (width, height) = warp.size;
    holds(tensor, width as usize * height as usize * 3)?;
    let function = device.module(MODULE, SOURCE)?.function(kernel)?;
    {
        let context = device.context();
        let _bound = context.bind()?;
        picture.surface().wait(context, device.stream())?;
    }
    let pitch = picture.pitch() as u64;
    let chroma = picture.plane_offset(1).unwrap_or_default() as u64;
    let (picture_width, picture_height) = dimensions(format)?;
    let to_rgb = warp.colors.to_rgb();
    let map = warp.map.to_f32();
    let edge = i32::from(warp.border == Border::Edge);
    let area = i32::from(warp.filter == Filter::Area);
    let (extent_width, extent_height) = (side(warp.extent.0)?, side(warp.extent.1)?);
    let (out_width, out_height) = (side(width)?, side(height)?);
    let mean = warp.normalize.mean;
    let scale = warp.normalize.std.map(|std| 1.0 / std);
    let (source, target) = (picture.device_ptr(), tensor.device_ptr());
    let params: [&dyn Param; 16] = [
        &source,
        &pitch,
        &chroma,
        &picture_width,
        &picture_height,
        &to_rgb,
        &map,
        &edge,
        &area,
        &extent_width,
        &extent_height,
        &out_width,
        &out_height,
        &mean,
        &scale,
        &target,
    ];
    // SAFETY: the parameters of `warp_nv12` and `warp_p010`, in order; the
    // picture holds its planes at its pitch, and the tensor its values.
    unsafe { function.launch(device, grid(width, height, BLOCK), BLOCK, &params) }
}

/// The edge of [`Paste`]'s square mask: inset, then blurred.
#[derive(Clone, Copy, PartialEq, Debug, Default)]
pub struct Mask {
    /// How far in from the tensor's edge the mask's edge is, in tensor
    /// pixels.
    pub inset: f32,
    /// How far the edge is blurred, a Gaussian's standard deviation in tensor
    /// pixels; none at 0.
    pub sigma: f32,
}

/// How [`blend`] pastes a square tensor into a picture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Paste {
    /// From each picture pixel to where it samples the tensor.
    pub map: Affine,
    /// The tensor's side, in pixels.
    pub size: u32,
    /// How the tensor's values stand for RGB: the model's own scale, as its
    /// input was given by [`warp`].
    pub normalize: Normalize,
    /// The square mask the tensor is pasted through.
    pub mask: Mask,
    /// How much of the tensor a pixel the mask covers fully takes, from 0 to
    /// 1: all of it at 1.
    pub opacity: f32,
    /// How the picture's YUV stands for RGB.
    pub colors: Colorimetry,
}

/// Blends `tensor`, planar RGB `f32` on the scale `paste.normalize` gives,
/// into `picture`, NV12, through `paste`'s map and mask: what a model's
/// output face takes back to its frame. Where the mask covers a pixel fully,
/// the pixel takes `paste.opacity` of the tensor; where it does not cover
/// it, or at an opacity of 0, the pixel stays as it was.
///
/// The blend is in YUV, where a linear blend matches RGB's, each chroma
/// sample taking its block's blended chroma on average.
///
/// # Errors
///
/// The picture is not NV12, the tensor is too small, the map has no inverse,
/// or the kernel cannot run.
pub fn blend(
    device: &Device,
    picture: &mut Blank,
    tensor: &impl DeviceBytes,
    paste: &Paste,
) -> Result<(), Error> {
    let format = picture.format();
    if format.pixels != PixelFormat::Nv12 {
        return Err(Error::Unsupported(format!(
            "blending into {:?} pictures, rather than NV12",
            format.pixels
        )));
    }
    let size = paste.size;
    holds(tensor, size as usize * size as usize * 3)?;
    if paste.opacity.is_nan() || paste.opacity <= 0.0 {
        return Ok(());
    }
    let opacity = paste.opacity.min(1.0);
    // Where the mask lands: its square, and three sigmas of blur past it,
    // beyond which a blend changes nothing at 8 bits; a pixel to spare, from
    // an even pixel.
    let back = paste
        .map
        .invert()
        .ok_or_else(|| Error::Unsupported("a paste whose map has no inverse".into()))?;
    let reach = 3.0 * f64::from(paste.mask.sigma.max(0.0));
    let near = f64::from(paste.mask.inset) - 0.5 - reach;
    let far = f64::from(size) - 0.5 - f64::from(paste.mask.inset) + reach;
    let corners =
        [(near, near), (far, near), (near, far), (far, far)].map(|p| back.apply(p));
    let (width, height) = (f64::from(format.width), f64::from(format.height));
    let low = |axis: fn(&(f64, f64)) -> f64, limit: f64| {
        let low = corners.iter().map(axis).fold(f64::INFINITY, f64::min);
        ((low.floor() - 1.0).clamp(0.0, limit) as i32) & !1
    };
    let high = |axis: fn(&(f64, f64)) -> f64, limit: f64| {
        let high = corners.iter().map(axis).fold(f64::NEG_INFINITY, f64::max);
        (high.ceil() + 2.0).clamp(0.0, limit) as i32
    };
    let (x_start, y_start) = (low(|p| p.0, width), low(|p| p.1, height));
    let (x_end, y_end) = (high(|p| p.0, width), high(|p| p.1, height));
    if x_end <= x_start || y_end <= y_start {
        return Ok(());
    }
    let blocks_wide = (x_end - x_start + 1) / 2;
    let blocks_high = (y_end - y_start + 1) / 2;
    let function = device.module(MODULE, SOURCE)?.function("blend_nv12")?;
    let target = picture.device_ptr();
    let pitch = picture.pitch() as u64;
    let chroma = picture.plane_offset(1).unwrap_or_default() as u64;
    let (picture_width, picture_height) = dimensions(format)?;
    let to_yuv = paste.colors.to_yuv();
    let map = paste.map.to_f32();
    let source = tensor.device_ptr();
    let tensor_side = side(size)?;
    let (mean, std) = (paste.normalize.mean, paste.normalize.std);
    let mask = [
        paste.mask.inset - 0.5,
        size as f32 - 0.5 - paste.mask.inset,
        paste.mask.sigma,
    ];
    let params: [&dyn Param; 17] = [
        &target,
        &pitch,
        &chroma,
        &picture_width,
        &picture_height,
        &to_yuv,
        &map,
        &source,
        &tensor_side,
        &mean,
        &std,
        &mask,
        &opacity,
        &x_start,
        &y_start,
        &blocks_wide,
        &blocks_high,
    ];
    let cover = grid(blocks_wide as u32, blocks_high as u32, BLOCK);
    // SAFETY: the parameters of `blend_nv12`, in order; the blank holds its
    // NV12 planes at its pitch, and the tensor its values.
    unsafe { function.launch(device, cover, BLOCK, &params) }
}

/// How [`composite`] lays a tensor over a picture.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Overlay {
    /// From each picture pixel to where it samples the tensor and its alpha.
    pub map: Affine,
    /// The tensor's width and height, and its alpha plane's.
    pub size: (u32, u32),
    /// How the tensor's values stand for RGB: the model's own scale.
    pub normalize: Normalize,
    /// How the picture's YUV stands for RGB.
    pub colors: Colorimetry,
}

/// Lays `tensor`, planar RGB `f32` on the scale `overlay.normalize` gives,
/// over `picture`, NV12, through `alpha`, a plane of `f32` weights from 0 to
/// 1 on the tensor's grid: each pixel takes the tensor at `overlay.map` of
/// it by the alpha there, bilinear both, as a generated frame goes back over
/// the picture it came from. Where the alpha is 0, or past the tensor, the
/// pixel stays as it was.
///
/// The blend is in YUV, as [`blend`]'s is.
///
/// # Errors
///
/// The picture is not NV12, the tensor or alpha plane is too small, or the
/// kernel cannot run.
pub fn composite(
    device: &Device,
    picture: &mut Blank,
    tensor: &impl DeviceBytes,
    alpha: &impl DeviceBytes,
    overlay: &Overlay,
) -> Result<(), Error> {
    let format = picture.format();
    if format.pixels != PixelFormat::Nv12 {
        return Err(Error::Unsupported(format!(
            "compositing over {:?} pictures, rather than NV12",
            format.pixels
        )));
    }
    let (width, height) = overlay.size;
    let plane = width as usize * height as usize;
    holds(tensor, plane * 3)?;
    holds(alpha, plane)?;
    let function = device.module(MODULE, SOURCE)?.function("composite_nv12")?;
    let target = picture.device_ptr();
    let pitch = picture.pitch() as u64;
    let chroma = picture.plane_offset(1).unwrap_or_default() as u64;
    let (picture_width, picture_height) = dimensions(format)?;
    let to_yuv = overlay.colors.to_yuv();
    let map = overlay.map.to_f32();
    let (source, weights) = (tensor.device_ptr(), alpha.device_ptr());
    let (tensor_width, tensor_height) = (side(width)?, side(height)?);
    let (mean, std) = (overlay.normalize.mean, overlay.normalize.std);
    let params: [&dyn Param; 13] = [
        &target,
        &pitch,
        &chroma,
        &picture_width,
        &picture_height,
        &to_yuv,
        &map,
        &source,
        &weights,
        &tensor_width,
        &tensor_height,
        &mean,
        &std,
    ];
    let blocks = grid(format.width.div_ceil(2), format.height.div_ceil(2), BLOCK);
    // SAFETY: the parameters of `composite_nv12`, in order; the blank holds
    // its NV12 planes at its pitch, the tensor its values, and the alpha
    // plane its weights.
    unsafe { function.launch(device, blocks, BLOCK, &params) }
}

/// Converts P010 pictures to NV12, ten bits rounded to eight, for stages and
/// encoders that take NV12; NV12 pictures pass through as they are.
///
/// A picture of another format, or one that cannot be converted, is
/// dropped, and logged.
pub struct ToNv12 {
    device: Device,
}

impl ToNv12 {
    /// A converter on `device`.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
        }
    }

    fn convert(&self, picture: &CudaBuffer) -> Result<CudaBuffer, Error> {
        let source_format = picture.format();
        let format = PictureFormat {
            pixels: PixelFormat::Nv12,
            ..source_format
        };
        let blank = self.device.blank(format)?;
        let function = self
            .device
            .module(MODULE, SOURCE)?
            .function("p010_to_nv12")?;
        {
            let context = self.device.context();
            let _bound = context.bind()?;
            picture.surface().wait(context, self.device.stream())?;
        }
        let (source, target) = (picture.device_ptr(), blank.device_ptr());
        let (source_pitch, target_pitch) = (picture.pitch() as u64, blank.pitch() as u64);
        let source_chroma = picture.plane_offset(1).unwrap_or_default() as u64;
        let target_chroma = blank.plane_offset(1).unwrap_or_default() as u64;
        let (width, height) = dimensions(format)?;
        let params: [&dyn Param; 8] = [
            &source,
            &source_pitch,
            &source_chroma,
            &target,
            &target_pitch,
            &target_chroma,
            &width,
            &height,
        ];
        let cover = grid(format.width.next_multiple_of(2), format.height, BLOCK);
        // SAFETY: the parameters of `p010_to_nv12`, in order; both buffers
        // hold their planes at their pitches, of one size.
        unsafe { function.launch(&self.device, cover, BLOCK, &params)? };
        blank.finish(&self.device)
    }
}

impl Stage for ToNv12 {
    type In = Picture<Cuda>;
    type Out = Picture<Cuda>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "cuda_to_nv12", level = "trace", skip_all)
    )]
    fn push(&mut self, picture: Picture<Cuda>, out: &mut impl Emit<Picture<Cuda>>) {
        match picture.format.pixels {
            PixelFormat::Nv12 => out.emit(picture),
            PixelFormat::P010 => match self.convert(&picture.buffer) {
                Ok(buffer) => out.emit(Picture {
                    format: PictureFormat {
                        pixels: PixelFormat::Nv12,
                        ..picture.format
                    },
                    buffer,
                    ..picture
                }),
                Err(error) => {
                    log::warn!("dropping a picture that did not convert: {error}")
                }
            },
            other => {
                log::warn!("dropping a {other:?} picture, which ToNv12 does not convert")
            }
        }
    }
}

/// Whether `tensor` holds `values` `f32`s.
fn holds(tensor: &impl DeviceBytes, values: usize) -> Result<(), Error> {
    let bytes = values * size_of::<f32>();
    if tensor.byte_len() < bytes {
        return Err(Error::Unsupported(format!(
            "a tensor of {values} values in {} bytes of device memory",
            tensor.byte_len()
        )));
    }
    Ok(())
}

fn side(pixels: u32) -> Result<i32, Error> {
    i32::try_from(pixels)
        .map_err(|_| Error::Unsupported(format!("{pixels} pixels across")))
}

fn dimensions(format: PictureFormat) -> Result<(i32, i32), Error> {
    Ok((side(format.width)?, side(format.height)?))
}
