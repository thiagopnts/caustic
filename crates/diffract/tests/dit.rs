//! Wan's transformer against PyTorch's, as DreamID-V runs it: its first
//! step's velocities, with the reference and without, for a small clip,
//! 9 frames of 256x144, and for a 720p window of 81, from the reference
//! tensors in `$DIFFRACT_GOLDEN`, with DreamID-V's weights in
//! `$DIFFRACT_MODELS/dreamidv.pth`. Without both, or without an NVIDIA GPU,
//! the test returns early.

use std::path::PathBuf;
use std::time::Instant;

use diffract::checkpoint::Checkpoint;
use diffract::wan::dit::{Latents, Transformer};
use lens_cuda::{Device, DeviceMemory, Error as CudaError, write};

fn device() -> Option<Device> {
    match Device::open(0) {
        Ok(device) => Some(device),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

fn directories() -> Option<(PathBuf, PathBuf)> {
    let models = std::env::var_os("DIFFRACT_MODELS")?;
    let golden = std::env::var_os("DIFFRACT_GOLDEN")?;
    Some((models.into(), golden.into()))
}

fn upload(device: &Device, values: &[f32]) -> DeviceMemory {
    let memory = DeviceMemory::new(device, size_of_val(values)).expect("allocated");
    write(device, &memory, values).expect("written");
    memory
}

/// The root mean square of the differences over that of the reference.
fn relative(values: &[f32], reference: &[f32]) -> f64 {
    assert_eq!(values.len(), reference.len());
    let square = |sum: f64, value: f32| sum + f64::from(value) * f64::from(value);
    let difference = values
        .iter()
        .zip(reference)
        .map(|(a, b)| a - b)
        .fold(0.0, square);
    (difference / reference.iter().copied().fold(0.0, square)).sqrt()
}

/// Runs the first step of `case` and checks its velocities against
/// `references`, the passes' named reference tensors, within `tolerance`.
fn first_step(
    device: &Device,
    weights: &Checkpoint,
    case: &Checkpoint,
    condition: Vec<f32>,
    references: &[&str],
    tolerance: f64,
) {
    let tensor = |name: &str| case.read(name).expect(name).to_f32().expect("floats");
    let shape = case.entry("noise").expect("noise").shape.clone();
    let latents = Latents {
        frames: shape[1],
        height: shape[2],
        width: shape[3],
    };
    let mut transformer = Transformer::new(device, weights, latents).expect("built");
    transformer
        .set_condition(&upload(device, &condition))
        .expect("conditioned");
    let mut reference = tensor("ref_latent");
    reference.resize(2 * reference.len(), 0.0);
    transformer
        .set_reference(&upload(device, &reference))
        .expect("referenced");
    transformer.set_text(&tensor("context")).expect("text");
    let noise = tensor("noise");
    let mut velocity = vec![0.0_f32; 2 * noise.len()];
    let started = Instant::now();
    transformer
        .predict(999.0, &noise, &mut velocity)
        .expect("predicted");
    let elapsed = started.elapsed();
    let errors: Vec<(&str, f64)> = references
        .iter()
        .enumerate()
        .map(|(pass, name)| {
            let got = &velocity[pass * noise.len()..(pass + 1) * noise.len()];
            (*name, relative(got, &tensor(name)))
        })
        .collect();
    assert!(
        errors.iter().all(|(_, error)| *error < tolerance),
        "{latents:?}: relative errors {errors:?}, a step in {elapsed:?}"
    );
}

#[test]
fn wans_transformer_predicts_as_pytorch_does() {
    let Some((models, golden)) = directories() else {
        return;
    };
    let Some(device) = device() else { return };
    let weights = Checkpoint::open(&models.join("dreamidv.pth")).expect("DreamID-V");

    let small = Checkpoint::open(&golden.join("small.safetensors")).expect("small case");
    let read = |name: &str| small.read(name).expect(name).to_f32().expect("floats");
    let mut condition = read("video_latent");
    condition.extend(read("mask_latent"));
    first_step(
        &device,
        &weights,
        &small,
        condition,
        &["cond0", "uncond0"],
        1e-2,
    );

    let big = golden.join("big.safetensors");
    if big.exists() {
        let big = Checkpoint::open(&big).expect("720p case");
        let condition = big.read("y").expect("y").to_f32().expect("floats");
        first_step(&device, &weights, &big, condition, &["cond0"], 1e-2);
    }
}
