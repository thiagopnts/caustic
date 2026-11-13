//! InsightFace's models on the GPU, from the directory `RETINA_MODELS`
//! names: `det_10g.onnx` and `w600k_r50.onnx` from buffalo_l, and
//! `inswapper_128.onnx`. Each test returns early without them, or without
//! an NVIDIA GPU, as on CI.

use std::path::PathBuf;

use bytes::Bytes;
use image::{Rgb, RgbImage};
use lens_cuda::{Device, Error as CudaError, Upload, read, write};
use lumen::frame::FrameFlags;
use lumen::meta::Metadata;
use lumen::picture::{Host, HostBuffer, Picture, PictureFormat, PixelFormat};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use retina::face::{Detector, Enhancer, Identity, SwapModel, Swapper};
use retina::onnx::last_initializer;
use retina::{Model, Precision};

/// GPU 0 and the models' directory, if both are there.
fn models() -> Option<(Device, PathBuf)> {
    let dir = PathBuf::from(std::env::var_os("RETINA_MODELS")?);
    match Device::open(0) {
        Ok(device) => Some((device, dir)),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

#[test]
fn the_face_models_load_and_run_on_the_gpu() {
    let Some((device, dir)) = models() else {
        return;
    };
    // SCRFD at 640×640: scores, boxes, and landmarks at strides 8, 16, 32,
    // two anchors a location.
    let detector = Model::load(
        &device,
        &dir.join("det_10g.onnx"),
        &[("?", 640)],
        Precision::Single,
    )
    .expect("SCRFD");
    assert_eq!(detector.outputs().len(), 9);
    assert_eq!(
        detector.input("input.1").map(|t| t.shape()),
        Some(&[1_i64, 3, 640, 640][..])
    );
    let recognizer = Model::load(
        &device,
        &dir.join("w600k_r50.onnx"),
        &[("None", 1)],
        Precision::Single,
    )
    .expect("ArcFace");
    assert_eq!(
        recognizer.output("683").map(|t| t.shape()),
        Some(&[1_i64, 512][..])
    );
    let mut swapper = Model::load(
        &device,
        &dir.join("inswapper_128.onnx"),
        &[],
        Precision::Single,
    )
    .expect("inswapper");
    assert_eq!(
        swapper.input("target").map(|t| t.shape()),
        Some(&[1_i64, 3, 128, 128][..])
    );
    assert_eq!(
        swapper.input("source").map(|t| t.shape()),
        Some(&[1_i64, 512][..])
    );

    // A run on a gray face and a unit latent gives values in range.
    let target = swapper.input("target").expect("target");
    write(&device, target, &vec![0.5_f32; target.len()]).expect("written");
    let source = swapper.input("source").expect("source");
    let latent: Vec<f32> = (0..512).map(|i| if i == 0 { 1.0 } else { 0.0 }).collect();
    write(&device, source, &latent).expect("written");
    swapper.run().expect("a run");
    let output = swapper.output("output").expect("output");
    let mut face = vec![0.0_f32; output.len()];
    read(&device, output, &mut face).expect("read");
    assert!(face.iter().all(|value| value.is_finite()));
    let mean = face.iter().sum::<f32>() / face.len() as f32;
    assert!((0.0..=1.0).contains(&mean), "a face's values: {mean}");
}

#[test]
fn gfpgan_loads_as_the_enhancer_and_other_models_do_not() {
    let Some((device, dir)) = models() else {
        return;
    };
    // GFPGAN comes from elsewhere than InsightFace's models, so it may not
    // be there.
    let path = dir.join("gfpgan_1.4.onnx");
    if !path.is_file() {
        return;
    }
    let enhancer = Enhancer::load(&device, &path, Precision::Single).expect("GFPGAN");
    let model = enhancer.model();
    for tensor in [&model.inputs()[0], &model.outputs()[0]] {
        assert_eq!(
            tensor.shape(),
            &[1_i64, 3, 512, 512][..],
            "{}",
            tensor.name()
        );
    }
    assert!(
        Enhancer::load(&device, &dir.join("inswapper_128.onnx"), Precision::Single)
            .is_err(),
        "inswapper, of two inputs, is no enhancer"
    );
}

#[test]
fn alphaface_loads_as_a_swapper_and_takes_identities_as_they_are() {
    let Some((device, dir)) = models() else {
        return;
    };
    // AlphaFace comes from elsewhere than InsightFace's models, so it may not
    // be there.
    let path = dir.join("alphaface_256.onnx");
    if !path.is_file() {
        return;
    }
    let embedding: Vec<f32> = (0..512).map(|i| ((i * 37) % 101) as f32 - 50.0).collect();
    let identity = Identity::new(embedding).expect("an identity");
    let swapper = Swapper::load(
        &device,
        SwapModel::AlphaFace,
        Precision::Single,
        &path,
        &identity,
    )
    .expect("AlphaFace");
    assert_eq!(swapper.swap_model(), SwapModel::AlphaFace);
    let model = swapper.model();
    for tensor in [model.input("target"), model.output("output")] {
        assert_eq!(
            tensor.map(|t| t.shape()),
            Some(&[1_i64, 3, 256, 256][..]),
            "256×256 faces"
        );
    }
    let mut source = vec![0.0_f32; 512];
    read(&device, model.input("source").expect("source"), &mut source).expect("read");
    assert_eq!(source, identity.embedding(), "the identity as it is");
    assert!(
        Swapper::load(
            &device,
            SwapModel::AlphaFace,
            Precision::Single,
            &dir.join("inswapper_128.onnx"),
            &identity
        )
        .is_err(),
        "inswapper is no AlphaFace"
    );
}

/// A gray NV12 picture.
fn gray(width: u32, height: u32) -> Picture<Host> {
    let (w, h) = (width as usize, height as usize);
    Picture {
        pts: Timestamp::new(0, Timescale::MPEG),
        flags: FrameFlags::NONE,
        format: PictureFormat {
            pixels: PixelFormat::Nv12,
            width,
            height,
        },
        meta: Metadata::default(),
        buffer: HostBuffer {
            planes: vec![
                Bytes::from(vec![128_u8; w * h]),
                Bytes::from(vec![128_u8; w * h.div_ceil(2)]),
            ],
            strides: vec![w, w],
        },
    }
}

#[test]
fn a_picture_without_a_face_has_none() {
    let Some((device, dir)) = models() else {
        return;
    };
    let mut detector = Detector::load(&device, &dir.join("det_10g.onnx")).expect("SCRFD");
    let mut upload = Upload::new(&device);
    let mut on_gpu = Vec::new();
    upload.push(gray(1280, 720), &mut on_gpu);
    let faces = detector
        .detect(&device, &on_gpu[0].buffer)
        .expect("detected");
    assert!(faces.is_empty(), "{faces:?}");
    let image = RgbImage::from_pixel(800, 600, Rgb([120, 120, 120]));
    assert!(
        detector
            .detect_rgb(&device, &image)
            .expect("detected")
            .is_empty()
    );
}

#[test]
fn the_swappers_latent_is_insightfaces() {
    let Some((device, dir)) = models() else {
        return;
    };
    let path = dir.join("inswapper_128.onnx");
    let embedding: Vec<f32> = (0..512).map(|i| ((i * 37) % 101) as f32 - 50.0).collect();
    let identity = Identity::new(embedding).expect("an identity");
    let swapper = Swapper::load(
        &device,
        SwapModel::Inswapper,
        Precision::Single,
        &path,
        &identity,
    )
    .expect("inswapper");
    let source = swapper.model().input("source").expect("source");
    let mut latent = vec![0.0_f32; 512];
    read(&device, source, &mut latent).expect("read");

    // normalize(embedding · emap), as InsightFace computes it.
    let emap = last_initializer(&path).expect("the identity matrix");
    assert_eq!(emap.dims, [512, 512]);
    let mut want = vec![0.0_f64; 512];
    for (i, value) in identity.embedding().iter().enumerate() {
        for (j, want) in want.iter_mut().enumerate() {
            *want += f64::from(*value) * f64::from(emap.data[i * 512 + j]);
        }
    }
    let norm = want.iter().map(|value| value * value).sum::<f64>().sqrt();
    let off = latent
        .iter()
        .zip(&want)
        .map(|(got, want)| (f64::from(*got) - want / norm).abs())
        .fold(0.0, f64::max);
    assert!(off < 1e-5, "{off} from InsightFace's latent");
}
