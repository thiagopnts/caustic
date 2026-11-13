//! Wan's VAE against PyTorch's: DreamID-V's own code encoded and decoded a
//! small clip, 9 frames of 256x144, for the reference tensors in
//! `$DIFFRACT_GOLDEN/small.safetensors`, with the weights in
//! `$DIFFRACT_MODELS/Wan2.1_VAE.pth`. Without both, or without an NVIDIA
//! GPU, the test returns early.

use std::path::PathBuf;

use diffract::checkpoint::Checkpoint;
use diffract::wan::vae::{Decoder, Encoder};
use lens_cuda::{Device, DeviceMemory, Error as CudaError, read, write};

fn device() -> Option<Device> {
    match Device::open(0) {
        Ok(device) => Some(device),
        Err(CudaError::Load { .. } | CudaError::NoDevice { .. }) => None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    }
}

/// The models' and reference tensors' directories, when both are set.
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

fn download(device: &Device, memory: &DeviceMemory) -> Vec<f32> {
    let mut values = vec![0.0_f32; memory.len() / 4];
    read(device, memory, &mut values).expect("read");
    values
}

/// The largest difference, and the root mean square of the differences over
/// that of the reference.
fn errors(values: &[f32], reference: &[f32]) -> (f32, f32) {
    assert_eq!(values.len(), reference.len());
    let largest = values
        .iter()
        .zip(reference)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);
    let square = |sum: f64, value: f32| sum + f64::from(value) * f64::from(value);
    let difference = values
        .iter()
        .zip(reference)
        .map(|(a, b)| a - b)
        .fold(0.0, square);
    let magnitude = reference.iter().copied().fold(0.0, square);
    (largest, (difference / magnitude).sqrt() as f32)
}

#[test]
fn wans_vae_encodes_and_decodes_as_pytorch_does() {
    let Some((models, golden)) = directories() else {
        return;
    };
    let Some(device) = device() else { return };
    let vae = Checkpoint::open(&models.join("Wan2.1_VAE.pth")).expect("Wan's VAE");
    let golden = Checkpoint::open(&golden.join("small.safetensors")).expect("reference");
    let tensor = |name: &str| {
        golden
            .read(name)
            .expect(name)
            .to_f32()
            .expect("floating point")
    };
    let (width, height) = (256, 144);

    let mut encoder = Encoder::new(&device, &vae, width, height).expect("encoder");
    for (input, frames, reference) in [
        ("video", 9, "video_latent"),
        ("mask", 9, "mask_latent"),
        ("ref", 1, "ref_latent"),
    ] {
        let frames_in = upload(&device, &tensor(input));
        let reference = tensor(reference);
        let latents = DeviceMemory::new(&device, reference.len() * 4).expect("allocated");
        encoder
            .encode(&frames_in, frames, &latents)
            .expect("encoded");
        let (largest, relative) = errors(&download(&device, &latents), &reference);
        assert!(
            largest < 2e-2 && relative < 2e-3,
            "{input}'s latents: {largest}, {relative}"
        );
    }

    let mut decoder = Decoder::new(&device, &vae, width, height).expect("decoder");
    let latents = upload(&device, &tensor("video_latent"));
    let reference = tensor("video_decoded");
    let frames = DeviceMemory::new(&device, reference.len() * 4).expect("allocated");
    decoder.decode(&latents, 3, &frames).expect("decoded");
    let (largest, relative) = errors(&download(&device, &frames), &reference);
    assert!(
        largest < 2e-2 && relative < 2e-3,
        "decoded frames: {largest}, {relative}"
    );

    assert!(encoder.encode(&frames, 8, &latents).is_err(), "8 frames");
    assert!(Encoder::new(&device, &vae, 250, 144).is_err(), "250 wide");
}
