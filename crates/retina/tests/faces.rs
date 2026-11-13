//! The face stages on real faces: photos from the directory `RETINA_FACES`
//! names, `reference.jpg` and `same.jpg` of one person and `stranger.jpg` of
//! another, with InsightFace's models from `RETINA_MODELS`, and GFPGAN's
//! `gfpgan_1.4.onnx` beside them for the enhancer. Each test returns early
//! without them, or without an NVIDIA GPU, as on CI.

use std::ops::Range;
use std::path::PathBuf;

use bytes::Bytes;
use image::RgbImage;
use image::imageops::{FilterType, resize};
use lens_cuda::ops::Colorimetry;
use lens_cuda::{Cuda, Device, Download, Error as CudaError, Upload};
use lumen::frame::FrameFlags;
use lumen::meta::Metadata;
use lumen::picture::{Host, HostBuffer, Picture, PictureFormat, PixelFormat};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use retina::Precision;
use retina::face::{
    Detector, Enhancer, FaceDetector, FaceEnhancer, FaceSwapper, Faces, Pictures,
    Recognizer, SwapModel, Swapper, identity_of,
};
use retina::landmark::Landmarker;
use retina::scrfd::Face;

struct Setup {
    device: Device,
    models: PathBuf,
    faces: PathBuf,
}

fn setup() -> Option<Setup> {
    let models = PathBuf::from(std::env::var_os("RETINA_MODELS")?);
    let faces = PathBuf::from(std::env::var_os("RETINA_FACES")?);
    match Device::open(0) {
        Ok(device) => Some(Setup {
            device,
            models,
            faces,
        }),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

impl Setup {
    fn detector(&self) -> Detector {
        Detector::load(&self.device, &self.models.join("det_10g.onnx")).expect("SCRFD")
    }

    fn recognizer(&self) -> Recognizer {
        Recognizer::load(&self.device, &self.models.join("w600k_r50.onnx"))
            .expect("ArcFace")
    }

    fn image(&self, name: &str) -> RgbImage {
        image::open(self.faces.join(name))
            .expect("a photo")
            .to_rgb8()
    }

    /// GFPGAN in `precision`, if it is beside InsightFace's models.
    fn enhancer(&self, precision: Precision) -> Option<Enhancer> {
        let path = self.models.join("gfpgan_1.4.onnx");
        path.is_file()
            .then(|| Enhancer::load(&self.device, &path, precision).expect("GFPGAN"))
    }
}

fn run<S: Stage>(mut stage: S, inputs: impl IntoIterator<Item = S::In>) -> Vec<S::Out> {
    let mut out = Vec::new();
    for input in inputs {
        stage.push(input, &mut out);
    }
    stage.flush(&mut out);
    out
}

fn largest(faces: &[Face]) -> Face {
    *faces
        .iter()
        .max_by(|a, b| a.area().total_cmp(&b.area()))
        .expect("a face")
}

/// `image` as a decoder would give it: NV12, BT.709 limited for HD, each
/// chroma sample its block's average; its sides cut to even.
fn nv12(image: &RgbImage) -> Picture<Host> {
    let (width, height) = (image.width() & !1, image.height() & !1);
    let (w, h) = (width as usize, height as usize);
    let m = Colorimetry::assumed(height).to_yuv();
    let yuv = |x: u32, y: u32, row: usize| {
        let [r, g, b] = image.get_pixel(x, y).0.map(f32::from);
        m[row * 4] * r + m[row * 4 + 1] * g + m[row * 4 + 2] * b + m[row * 4 + 3]
    };
    let luma: Vec<u8> = (0..height)
        .flat_map(|y| (0..width).map(move |x| (x, y)))
        .map(|(x, y)| yuv(x, y, 0).round().clamp(0.0, 255.0) as u8)
        .collect();
    let mut chroma = vec![0_u8; w * h / 2];
    for y in (0..height).step_by(2) {
        for x in (0..width).step_by(2) {
            for row in [1, 2] {
                let sum: f32 = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)]
                    .iter()
                    .map(|(x, y)| yuv(*x, *y, row))
                    .sum();
                chroma[(y as usize / 2) * w + x as usize + row - 1] =
                    (sum / 4.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Picture {
        pts: Timestamp::new(0, Timescale::MPEG),
        flags: FrameFlags::KEY,
        format: PictureFormat {
            pixels: PixelFormat::Nv12,
            width,
            height,
        },
        meta: Metadata::default(),
        buffer: HostBuffer {
            planes: vec![Bytes::from(luma), Bytes::from(chroma)],
            strides: vec![w, w],
        },
    }
}

fn upload(setup: &Setup, picture: Picture<Host>) -> Picture<Cuda> {
    run(Upload::new(&setup.device), [picture]).remove(0)
}

#[test]
fn faces_are_found_with_their_landmarks_in_place() {
    let Some(setup) = setup() else { return };
    let mut detector = setup.detector();
    for name in ["reference.jpg", "same.jpg", "stranger.jpg"] {
        let faces = detector
            .detect_rgb(&setup.device, &setup.image(name))
            .expect("detected");
        let face = largest(&faces);
        assert!(face.score > 0.6, "{name}: {face:?}");
        let [left_eye, right_eye, nose, left_mouth, right_mouth] = face.landmarks;
        assert!(
            left_eye.0 < right_eye.0 && left_mouth.0 < right_mouth.0,
            "{name}: left to right: {face:?}"
        );
        assert!(
            left_eye.1.max(right_eye.1) < nose.1
                && nose.1 < left_mouth.1.min(right_mouth.1),
            "{name}: eyes, nose, mouth, top to bottom: {face:?}"
        );
        let [left, top, right, bottom] = face.bbox;
        for (x, y) in face.landmarks {
            assert!(
                left <= x && x <= right && top <= y && y <= bottom,
                "{name}: {face:?}"
            );
        }
    }
}

#[test]
fn the_landmarker_outlines_each_face() {
    let Some(setup) = setup() else { return };
    let path = setup.models.join("2d106det.onnx");
    if !path.is_file() {
        return;
    }
    let mut detector = setup.detector();
    let mut landmarker = Landmarker::load(&setup.device, &path).expect("2d106det");
    for name in ["reference.jpg", "same.jpg", "stranger.jpg"] {
        let image = setup.image(name);
        let face = largest(
            &detector
                .detect_rgb(&setup.device, &image)
                .expect("detected"),
        );
        let picture = upload(&setup, nv12(&image));
        let marks = landmarker
            .mark(&setup.device, &picture.buffer, &face)
            .expect("marked");
        let [left, top, right, bottom] = face.bbox;
        let (width, height) = (right - left, bottom - top);
        let contour = marks.contour();
        // The chin about lowest, at the box's bottom; each side's points on its own
        // side, the contour spanning the box.
        let chin = contour[0];
        let lowest = contour.iter().map(|point| point.1).fold(f32::MIN, f32::max);
        assert!(
            lowest - chin.1 < 0.03 * height && (chin.1 - bottom).abs() < 0.15 * height,
            "{name}: the chin at {chin:?}, in {:?}",
            face.bbox
        );
        let middle = (left + right) / 2.0;
        let sides = [&contour[1..17], &contour[17..]].map(|side| {
            side.iter().map(|point| point.0).sum::<f32>() / side.len() as f32
        });
        assert!(
            (sides[0] - middle) * (sides[1] - middle) < 0.0,
            "{name}: the sides at {sides:?}, around {middle}"
        );
        let xs = contour.iter().map(|point| point.0);
        let span = xs.clone().fold(f32::MIN, f32::max) - xs.fold(f32::MAX, f32::min);
        assert!(
            (0.75 * width..1.25 * width).contains(&span),
            "{name}: the contour spans {span} of a {width} box"
        );
        // Every point near the face, and the eyes SCRFD found among them.
        for (x, y) in marks.points() {
            assert!(
                (left - 0.2 * width..right + 0.2 * width).contains(x)
                    && (top - 0.3 * height..bottom + 0.2 * height).contains(y),
                "{name}: ({x}, {y}) outside {:?}",
                face.bbox
            );
        }
        for eye in &face.landmarks[..2] {
            let nearest = marks
                .points()
                .iter()
                .map(|(x, y)| (x - eye.0).hypot(y - eye.1))
                .fold(f32::MAX, f32::min);
            assert!(
                nearest < 0.06 * width,
                "{name}: no point near the eye at {eye:?}"
            );
        }
    }
}

#[test]
fn one_person_is_alike_and_strangers_are_not() {
    let Some(setup) = setup() else { return };
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let mut identity = |name: &str| {
        identity_of(
            &setup.device,
            &mut detector,
            &mut recognizer,
            &setup.faces.join(name),
        )
        .expect("an identity")
    };
    let (reference, same, stranger) = (
        identity("reference.jpg"),
        identity("same.jpg"),
        identity("stranger.jpg"),
    );
    assert!((reference.similarity(&reference) - 1.0).abs() < 1e-5);
    let alike = reference.similarity(&same);
    let strangers = reference.similarity(&stranger);
    assert!(alike > 0.5, "one person, two photos: {alike}");
    assert!(strangers < 0.25, "two people: {strangers}");
}

#[test]
fn a_face_cropped_tight_is_found_all_the_same() {
    let Some(setup) = setup() else { return };
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let reference = identity_of(
        &setup.device,
        &mut detector,
        &mut recognizer,
        &setup.faces.join("reference.jpg"),
    )
    .expect("the reference");
    // The reference cropped to its face's box: a face that fills the photo,
    // beyond SCRFD's reach as it is.
    let image = setup.image("reference.jpg");
    let [left, top, right, bottom] = largest(
        &detector
            .detect_rgb(&setup.device, &image)
            .expect("detected"),
    )
    .bbox;
    let side = (right - left).max(bottom - top);
    let (x, y) = (
        ((left + right - side) / 2.0).max(0.0) as u32,
        ((top + bottom - side) / 2.0).max(0.0) as u32,
    );
    let side = (side as u32).min(image.width() - x).min(image.height() - y);
    let tight = resize(
        &image::imageops::crop_imm(&image, x, y, side, side).to_image(),
        512,
        512,
        FilterType::Triangle,
    );
    assert!(
        detector
            .detect_rgb(&setup.device, &tight)
            .expect("detected")
            .is_empty(),
        "too tight for SCRFD as it is"
    );
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("tight_face.png");
    tight.save(&path).expect("saved");
    let found = identity_of(&setup.device, &mut detector, &mut recognizer, &path)
        .expect("found within a border");
    let alike = found.similarity(&reference);
    assert!(alike > 0.7, "the same face, cropped tight: {alike}");
}

#[test]
fn the_gpu_sees_in_a_decoded_picture_what_the_cpu_sees_in_rgb() {
    let Some(setup) = setup() else { return };
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let image = setup.image("stranger.jpg");
    let picture = upload(&setup, nv12(&image));
    let on_cpu = largest(
        &detector
            .detect_rgb(&setup.device, &image)
            .expect("detected"),
    );
    let on_gpu = largest(
        &detector
            .detect(&setup.device, &picture.buffer)
            .expect("detected"),
    );
    let off = on_cpu
        .bbox
        .iter()
        .zip(on_gpu.bbox)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    // A pixel of SCRFD's input spans nearly five of this 3000-line photo's.
    assert!(
        off < 10.0,
        "boxes {off} pixels apart: {on_cpu:?} {on_gpu:?}"
    );
    let cpu = recognizer
        .identify_rgb(&setup.device, &image, &on_cpu)
        .expect("identified");
    let gpu = recognizer
        .identify(&setup.device, &picture.buffer, &on_gpu)
        .expect("identified");
    let alike = cpu.similarity(&gpu);
    assert!(alike > 0.9, "one face, through 4:2:0 and back: {alike}");
}

#[test]
fn a_swapped_face_takes_the_references_identity() {
    let Some(setup) = setup() else { return };
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let reference = identity_of(
        &setup.device,
        &mut detector,
        &mut recognizer,
        &setup.faces.join("reference.jpg"),
    )
    .expect("the reference");
    let picture = upload(&setup, nv12(&setup.image("stranger.jpg")));
    let face = largest(
        &detector
            .detect(&setup.device, &picture.buffer)
            .expect("detected"),
    );
    let before = recognizer
        .identify(&setup.device, &picture.buffer, &face)
        .expect("identified");
    let original = run(Download::new(&setup.device), [picture.clone()]).remove(0);

    for (swap, file) in [
        (SwapModel::Inswapper, "inswapper_128.onnx"),
        (SwapModel::AlphaFace, "alphaface_256.onnx"),
    ] {
        // AlphaFace comes from elsewhere than InsightFace's models, so it
        // may not be there.
        let path = setup.models.join(file);
        if swap == SwapModel::AlphaFace && !path.is_file() {
            continue;
        }
        let swapper =
            Swapper::load(&setup.device, swap, Precision::Single, &path, &reference)
                .expect("a swapper");
        let chain = FaceDetector::new(&setup.device, setup.detector())
            .then(FaceSwapper::new(&setup.device, swapper, Faces::Largest))
            .then(Pictures);
        let swapped = run(chain, [picture.clone()]);
        assert_eq!(swapped.len(), 1, "{swap:?}: the picture comes through");
        let face = largest(
            &detector
                .detect(&setup.device, &swapped[0].buffer)
                .expect("detected"),
        );
        let after = recognizer
            .identify(&setup.device, &swapped[0].buffer, &face)
            .expect("identified");
        let (was, is) = (before.similarity(&reference), after.similarity(&reference));
        assert!(
            is > 0.4 && is > was + 0.3,
            "{swap:?}: the reference's identity: {was} before, {is} after"
        );

        // Away from the face, every pixel is as it was.
        let changed = run(Download::new(&setup.device), swapped).remove(0);
        let width = original.format.width as usize;
        let [left, top, right, bottom] = face.bbox.map(|value| value as usize);
        let margin = (right - left).max(bottom - top);
        let far = |x: usize, y: usize| {
            x + margin < left
                || x > right + margin
                || y + margin < top
                || y > bottom + margin
        };
        let moved = (0..original.format.height as usize)
            .flat_map(|y| (0..width).map(move |x| (x, y)))
            .filter(|(x, y)| far(*x, *y))
            .filter(|(x, y)| {
                original.buffer.planes[0][y * width + x]
                    != changed.buffer.planes[0][y * width + x]
            })
            .count();
        assert_eq!(moved, 0, "{swap:?}: luma changed away from the face");
    }
}

/// The pixels of `face`'s box in `picture`, but for the picture's outermost
/// rows and columns: its xs and its ys.
fn inside(picture: &Picture<Host>, face: &Face) -> (Range<usize>, Range<usize>) {
    let [left, top, right, bottom] = face.bbox.map(|value| value.max(1.0) as usize);
    let (width, height) = (
        picture.format.width as usize,
        picture.format.height as usize,
    );
    (left..right.min(width - 1), top..bottom.min(height - 1))
}

/// How sharp the luma inside `face`'s box is: the mean energy of its
/// Laplacian.
fn sharpness(picture: &Picture<Host>, face: &Face) -> f64 {
    let (luma, stride) = (&picture.buffer.planes[0], picture.buffer.strides[0]);
    let at = |x: usize, y: usize| f64::from(luma[y * stride + x]);
    let (xs, ys) = inside(picture, face);
    let mut energy = 0.0;
    for y in ys.clone() {
        for x in xs.clone() {
            let laplacian = 4.0 * at(x, y)
                - at(x - 1, y)
                - at(x + 1, y)
                - at(x, y - 1)
                - at(x, y + 1);
            energy += laplacian * laplacian;
        }
    }
    energy / (xs.len() * ys.len()) as f64
}

/// How far `after`'s luma is from `before`'s inside `face`'s box, on
/// average.
fn change(before: &Picture<Host>, after: &Picture<Host>, face: &Face) -> f64 {
    let stride = before.buffer.strides[0];
    let (xs, ys) = inside(before, face);
    let mut total = 0_u64;
    for y in ys.clone() {
        for x in xs.clone() {
            let at = y * stride + x;
            total += u64::from(
                before.buffer.planes[0][at].abs_diff(after.buffer.planes[0][at]),
            );
        }
    }
    total as f64 / (xs.len() * ys.len()) as f64
}

/// The reference at an eighth of its size, and back: soft, as a small face
/// in a stream is, or a swapped one.
fn soft_reference(setup: &Setup) -> Picture<Cuda> {
    let image = setup.image("reference.jpg");
    let (width, height) = (image.width(), image.height());
    let small = resize(&image, width / 8, height / 8, FilterType::Triangle);
    upload(
        setup,
        nv12(&resize(&small, width, height, FilterType::Triangle)),
    )
}

#[test]
fn an_enhanced_face_is_sharper_and_still_the_same_person() {
    let Some(setup) = setup() else { return };
    if setup.enhancer(Precision::Single).is_none() {
        return;
    }
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let reference = identity_of(
        &setup.device,
        &mut detector,
        &mut recognizer,
        &setup.faces.join("reference.jpg"),
    )
    .expect("the reference");
    let soft = soft_reference(&setup);
    let face = largest(
        &detector
            .detect(&setup.device, &soft.buffer)
            .expect("detected"),
    );

    let enhanced = |strength: f32| -> Picture<Cuda> {
        let enhancer = setup.enhancer(Precision::Single).expect("GFPGAN");
        let chain = FaceDetector::new(&setup.device, setup.detector())
            .then(
                FaceEnhancer::new(&setup.device, enhancer, Faces::Largest)
                    .with_strength(strength),
            )
            .then(Pictures);
        let mut out = run(chain, [soft.clone()]);
        assert_eq!(out.len(), 1, "the picture comes through");
        out.remove(0)
    };
    let full = enhanced(1.0);
    let after = largest(
        &detector
            .detect(&setup.device, &full.buffer)
            .expect("detected"),
    );
    let alike = recognizer
        .identify(&setup.device, &full.buffer, &after)
        .expect("identified")
        .similarity(&reference);
    assert!(alike > 0.8, "still the reference: {alike}");

    let download =
        |picture: Picture<Cuda>| run(Download::new(&setup.device), [picture]).remove(0);
    let (soft, full, half, none) = (
        download(soft.clone()),
        download(full),
        download(enhanced(0.5)),
        download(enhanced(0.0)),
    );
    let (was, is) = (sharpness(&soft, &face), sharpness(&full, &face));
    assert!(is > 3.0 * was, "sharper: {was:.1} before, {is:.1} after");
    let (all, part) = (change(&soft, &full, &face), change(&soft, &half, &face));
    assert!(
        (0.4..0.6).contains(&(part / all)),
        "half the strength, half the change: {part:.2} of {all:.2}"
    );
    assert_eq!(
        none.buffer.planes, soft.buffer.planes,
        "a strength of 0 leaves the picture as it was"
    );

    // Away from the face, every pixel is as it was.
    let stride = soft.buffer.strides[0];
    let [left, top, right, bottom] = face.bbox.map(|value| value as usize);
    let margin = (right - left).max(bottom - top);
    let moved = (0..soft.format.height as usize)
        .flat_map(|y| (0..soft.format.width as usize).map(move |x| (x, y)))
        .filter(|&(x, y)| {
            x + margin < left
                || x > right + margin
                || y + margin < top
                || y > bottom + margin
        })
        .filter(|&(x, y)| {
            soft.buffer.planes[0][y * stride + x] != full.buffer.planes[0][y * stride + x]
        })
        .count();
    assert_eq!(moved, 0, "luma changed away from the face");
}

/// Asserts two pictures are alike to within a level, as rounding leaves them.
fn alike(a: &Picture<Host>, b: &Picture<Host>, what: &str) {
    let (mut total, mut furthest, mut count) = (0_u64, 0_u8, 0_usize);
    for (a, b) in a.buffer.planes.iter().zip(&b.buffer.planes) {
        for (x, y) in a.iter().zip(b.iter()) {
            let off = x.abs_diff(*y);
            total += u64::from(off);
            furthest = furthest.max(off);
            count += 1;
        }
    }
    let mean = total as f64 / count as f64;
    assert!(
        furthest <= 2 && mean < 0.05,
        "{what}: {mean:.4} levels apart on average, {furthest} at most"
    );
}

#[test]
fn mixed_precision_swaps_and_restores_as_single_precision_does() {
    let Some(setup) = setup() else { return };
    let (mut detector, mut recognizer) = (setup.detector(), setup.recognizer());
    let reference = identity_of(
        &setup.device,
        &mut detector,
        &mut recognizer,
        &setup.faces.join("reference.jpg"),
    )
    .expect("the reference");
    let download =
        |picture: Picture<Cuda>| run(Download::new(&setup.device), [picture]).remove(0);

    let stranger = upload(&setup, nv12(&setup.image("stranger.jpg")));
    for (swap, file) in [
        (SwapModel::Inswapper, "inswapper_128.onnx"),
        (SwapModel::AlphaFace, "alphaface_256.onnx"),
    ] {
        let path = setup.models.join(file);
        if !path.is_file() {
            continue;
        }
        let [single, mixed] = [Precision::Single, Precision::Mixed].map(|precision| {
            let swapper =
                Swapper::load(&setup.device, swap, precision, &path, &reference)
                    .expect("a swapper");
            assert_eq!(swapper.model().precision(), precision);
            let chain = FaceDetector::new(&setup.device, setup.detector())
                .then(FaceSwapper::new(&setup.device, swapper, Faces::Largest))
                .then(Pictures);
            download(run(chain, [stranger.clone()]).remove(0))
        });
        alike(&single, &mixed, &format!("{swap:?}"));
    }

    let soft = soft_reference(&setup);
    let restored = |precision: Precision| {
        let enhancer = setup.enhancer(precision)?;
        let chain = FaceDetector::new(&setup.device, setup.detector())
            .then(FaceEnhancer::new(&setup.device, enhancer, Faces::Largest))
            .then(Pictures);
        Some(download(run(chain, [soft.clone()]).remove(0)))
    };
    if let (Some(single), Some(mixed)) =
        (restored(Precision::Single), restored(Precision::Mixed))
    {
        alike(&single, &mixed, "GFPGAN");
    }
}
