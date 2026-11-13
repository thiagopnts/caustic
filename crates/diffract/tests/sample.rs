//! DreamID-V's whole sampling of a small clip, 9 frames of 256x144, against
//! PyTorch's: 20 guided steps of the transformer and UniPC from the same
//! noise, then the VAE's decoding, compared with the reference tensors in
//! `$DIFFRACT_GOLDEN/small.safetensors`, with the weights in
//! `$DIFFRACT_MODELS`. Without both, or without an NVIDIA GPU, the test
//! returns early.
//!
//! Guidance amplifies rounding step by step: PyTorch's own sample, its
//! transformer in half or single precision rather than bfloat16, ends 4 to
//! 6% from the reference's latents, and its frames 33 to 35 dB from them.
//! So the early steps, before rounding grows, are held to 1%, every step to
//! 10%, and the frames to 30 dB.

use std::path::PathBuf;

use diffract::checkpoint::Checkpoint;
use diffract::unipc::Sampler;
use diffract::wan::dit::{Latents, Transformer};
use diffract::wan::vae::Decoder;
use lens_cuda::{Device, DeviceMemory, Error as CudaError, read, write};

fn device() -> Option<Device> {
    match Device::open(0) {
        Ok(device) => Some(device),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

fn upload(device: &Device, values: &[f32]) -> DeviceMemory {
    let memory = DeviceMemory::new(device, size_of_val(values)).expect("allocated");
    write(device, &memory, values).expect("written");
    memory
}

fn relative(values: &[f32], reference: &[f32]) -> f64 {
    let square = |sum: f64, value: f32| sum + f64::from(value) * f64::from(value);
    let difference = values
        .iter()
        .zip(reference)
        .map(|(a, b)| a - b)
        .fold(0.0, square);
    (difference / reference.iter().copied().fold(0.0, square)).sqrt()
}

/// The peak signal-to-noise ratio of frames in [-1, 1], in decibels.
fn psnr(values: &[f32], reference: &[f32]) -> f64 {
    let error: f64 = values
        .iter()
        .zip(reference)
        .map(|(a, b)| (f64::from(*a) - f64::from(*b)) / 2.0)
        .map(|difference| difference * difference)
        .sum::<f64>()
        / values.len() as f64;
    -10.0 * error.log10()
}

#[test]
fn a_small_clip_samples_as_pytorch_does() {
    let (Some(models), Some(golden)) = (
        std::env::var_os("DIFFRACT_MODELS").map(PathBuf::from),
        std::env::var_os("DIFFRACT_GOLDEN").map(PathBuf::from),
    ) else {
        return;
    };
    let Some(device) = device() else { return };
    let weights = Checkpoint::open(&models.join("dreamidv.pth")).expect("DreamID-V");
    let vae = Checkpoint::open(&models.join("Wan2.1_VAE.pth")).expect("Wan's VAE");
    let case = Checkpoint::open(&golden.join("small.safetensors")).expect("reference");
    let tensor = |name: &str| case.read(name).expect(name).to_f32().expect("floats");

    let latents = Latents {
        frames: 3,
        height: 18,
        width: 32,
    };
    let mut transformer = Transformer::new(&device, &weights, latents).expect("built");
    let mut condition = tensor("video_latent");
    condition.extend(tensor("mask_latent"));
    transformer
        .set_condition(&upload(&device, &condition))
        .expect("conditioned");
    let mut reference = tensor("ref_latent");
    reference.resize(2 * reference.len(), 0.0);
    transformer
        .set_reference(&upload(&device, &reference))
        .expect("referenced");
    transformer.set_text(&tensor("context")).expect("text");

    let mut sampler = Sampler::new(20, 5.0);
    let mut sample = tensor("noise");
    let mut velocities = vec![0.0_f32; 2 * sample.len()];
    let mut errors = Vec::new();
    while let Some(timestep) = sampler.timestep() {
        transformer
            .predict(timestep as f64, &sample, &mut velocities)
            .expect("predicted");
        let (with, without) = velocities.split_at(sample.len());
        let guided: Vec<f32> = with
            .iter()
            .zip(without)
            .map(|(c, u)| c + 4.0 * (c - u))
            .collect();
        sampler.step(&guided, &mut sample);
        let step = sampler.steps_taken();
        errors.push(relative(&sample, &tensor(&format!("latents{step}"))));
    }
    assert!(
        errors[..10].iter().all(|error| *error < 1e-2)
            && errors.iter().all(|error| *error < 0.1),
        "the latents' relative errors, step by step: {errors:?}"
    );

    let mut decoder = Decoder::new(&device, &vae, 256, 144).expect("decoder");
    let reference = tensor("decoded");
    let frames = DeviceMemory::new(&device, reference.len() * 4).expect("allocated");
    decoder
        .decode(&upload(&device, &sample), 3, &frames)
        .expect("decoded");
    let mut decoded = vec![0.0_f32; reference.len()];
    read(&device, &frames, &mut decoded).expect("read");
    let quality = psnr(&decoded, &reference);
    assert!(
        quality > 30.0,
        "decoded frames at {quality:.1} dB; latents' errors {errors:?}"
    );
}
