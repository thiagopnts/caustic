//! The picture operations, and the kernels and memory under them, against
//! references on the CPU. Each test returns early where there is no NVIDIA
//! driver or device, as on CI, or no NVRTC, which comes with the CUDA
//! toolkit rather than the driver.

use bytes::Bytes;
use lens_cuda::kernel::{Module, Param, grid};
use lens_cuda::ops::{
    Affine, Border, Colorimetry, Filter, Mask, Normalize, Overlay, Paste, ToNv12, Warp,
    blend, composite, warp,
};
use lens_cuda::{Device, DeviceMemory, Download, Error, Upload};
use lumen::frame::FrameFlags;
use lumen::meta::Metadata;
use lumen::picture::{Host, HostBuffer, Picture, PictureFormat, PixelFormat};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};

/// GPU 0, if it is there and NVRTC compiles for it.
fn device() -> Option<Device> {
    let device = match Device::open(0) {
        Ok(device) => device,
        Err(Error::Load { .. } | Error::NoDevice { .. }) => return None,
        Err(error) => panic!("the driver loads, but the device fails: {error}"),
    };
    match Module::compile(&device, "probe", "extern \"C\" __global__ void probe() {}") {
        Ok(_) => Some(device),
        // NVRTC comes with the CUDA toolkit, which a machine with only the
        // driver lacks.
        Err(Error::Load { .. }) => None,
        Err(error) => panic!("NVRTC loads, but does not compile: {error}"),
    }
}

/// Runs `stage` over `inputs` and flushes it.
fn run<S: Stage>(mut stage: S, inputs: impl IntoIterator<Item = S::In>) -> Vec<S::Out> {
    let mut out = Vec::new();
    for input in inputs {
        stage.push(input, &mut out);
    }
    stage.flush(&mut out);
    out
}

fn picture(
    format: PictureFormat,
    planes: [Vec<u8>; 2],
    strides: [usize; 2],
) -> Picture<Host> {
    Picture {
        pts: Timestamp::new(0, Timescale::MPEG),
        flags: FrameFlags::NONE,
        format,
        meta: Metadata::default(),
        buffer: HostBuffer {
            planes: planes.map(Bytes::from).to_vec(),
            strides: strides.to_vec(),
        },
    }
}

/// An NV12 picture of smooth gradients, with chroma that varies too.
fn nv12(width: u32, height: u32) -> Picture<Host> {
    let (w, h) = (width as usize, height as usize);
    let luma = (0..h)
        .flat_map(|y| (0..w).map(move |x| (16 + (x * 3 + y * 2) % 220) as u8))
        .collect();
    let chroma = (0..h.div_ceil(2))
        .flat_map(|y| {
            (0..w.next_multiple_of(2)).map(move |x| match x % 2 {
                0 => (40 + (x + y * 3) % 180) as u8,
                _ => (200 - (x * 2 + y) % 170) as u8,
            })
        })
        .collect();
    let format = PictureFormat {
        pixels: PixelFormat::Nv12,
        width,
        height,
    };
    picture(format, [luma, chroma], [w, w.next_multiple_of(2)])
}

/// A P010 picture of ten-bit gradients at the top of sixteen bits.
fn p010(width: u32, height: u32) -> Picture<Host> {
    let (w, h) = (width as usize, height as usize);
    let sample = |value: usize| ((value % 1024) as u16) << 6;
    let luma = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| sample(64 + x * 7 + y * 5).to_le_bytes()))
        .collect();
    let chroma = (0..h.div_ceil(2))
        .flat_map(|y| {
            (0..w.next_multiple_of(2))
                .flat_map(move |x| sample(200 + x * 3 + y * 11).to_le_bytes())
        })
        .collect();
    let format = PictureFormat {
        pixels: PixelFormat::P010,
        width,
        height,
    };
    picture(format, [luma, chroma], [w * 2, w.next_multiple_of(2) * 2])
}

/// A sample of `plane` on an 8-bit scale.
fn load(picture: &Picture<Host>, plane: usize, row: usize, index: usize) -> f32 {
    let (bytes, stride) = (&picture.buffer.planes[plane], picture.buffer.strides[plane]);
    match picture.format.pixels {
        PixelFormat::P010 => {
            let at = row * stride + index * 2;
            f32::from(u16::from_le_bytes([bytes[at], bytes[at + 1]])) / 256.0
        }
        _ => f32::from(bytes[row * stride + index]),
    }
}

/// Pixel (x, y) in RGB, rounded and clipped, as the kernels have it.
fn rgb(picture: &Picture<Host>, to_rgb: &[f32; 12], x: usize, y: usize) -> [f32; 3] {
    let yuv = [
        load(picture, 0, y, x),
        load(picture, 1, y / 2, x / 2 * 2),
        load(picture, 1, y / 2, x / 2 * 2 + 1),
    ];
    [0, 1, 2].map(|row| {
        let m = &to_rgb[row * 4..row * 4 + 4];
        (m[0] * yuv[0] + m[1] * yuv[1] + m[2] * yuv[2] + m[3])
            .clamp(0.0, 255.0)
            .round_ties_even()
    })
}

/// What `warp` makes of `picture`, on the CPU.
fn warp_cpu(picture: &Picture<Host>, warp: &Warp) -> Vec<f32> {
    let (width, height) = (picture.format.width as i64, picture.format.height as i64);
    let (out_width, out_height) = (warp.size.0 as usize, warp.size.1 as usize);
    let to_rgb = warp.colors.to_rgb();
    let map = warp.map.0.map(|value| value as f32);
    let plane = out_width * out_height;
    let mut tensor = vec![0.0_f32; plane * 3];
    for y in 0..out_height {
        for x in 0..out_width {
            let mut value = [0.0_f32; 3];
            if x < warp.extent.0 as usize && y < warp.extent.1 as usize {
                let (fx, fy) = (x as f32, y as f32);
                let u = map[0] * fx + map[1] * fy + map[2];
                let v = map[3] * fx + map[4] * fy + map[5];
                let (x0, y0) = (u.floor() as i64, v.floor() as i64);
                let (ax, ay) = (u - u.floor(), v - v.floor());
                for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
                    for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                        let (mut px, mut py) = (x0 + dx, y0 + dy);
                        if warp.border == Border::Edge {
                            px = px.clamp(0, width - 1);
                            py = py.clamp(0, height - 1);
                        } else if px < 0 || py < 0 || px >= width || py >= height {
                            continue;
                        }
                        let c = rgb(picture, &to_rgb, px as usize, py as usize);
                        for (value, c) in value.iter_mut().zip(c) {
                            *value += wx * wy * c;
                        }
                    }
                }
                value = value.map(f32::round_ties_even);
            }
            for (channel, value) in value.iter().enumerate() {
                let normalize = warp.normalize;
                tensor[channel * plane + y * out_width + x] =
                    (value - normalize.mean[channel]) / normalize.std[channel];
            }
        }
    }
    tensor
}

/// The largest difference between two tensors' values.
fn furthest(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

#[test]
fn kernels_compile_for_the_device_and_run() {
    let Some(device) = device() else { return };
    let source = r#"extern "C" __global__ void fill(float *out, float value, int n) {
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) out[i] = value * i;
    }"#;
    let module = device.module("fill", source).expect("compiled");
    let fill = module.function("fill").expect("the kernel");
    let memory = DeviceMemory::new(&device, 1_000 * 4).expect("memory");
    let (out, value, n) = (memory.ptr(), 0.5_f32, 1_000_i32);
    let params: [&dyn Param; 3] = [&out, &value, &n];
    let block = [128, 1, 1];
    // SAFETY: `fill`'s parameters, in order, and memory for its 1000 floats.
    unsafe { fill.launch(&device, grid(1_000, 1, block), block, &params) }
        .expect("launched");
    let mut back = vec![0.0_f32; 1_000];
    memory.read(&device, &mut back).expect("read");
    assert!(back.iter().enumerate().all(|(i, v)| *v == 0.5 * i as f32));
    assert!(module.function("missing").is_err());
}

#[test]
fn a_kernel_that_does_not_compile_says_why() {
    let Some(device) = device() else { return };
    let error =
        Module::compile(&device, "broken", "this is not CUDA").expect_err("refused");
    let Error::Compile { module, log } = error else {
        panic!("a compile error: {error}");
    };
    assert_eq!(module, "broken");
    assert!(log.contains("error"), "NVRTC's log: {log}");
}

#[test]
fn device_memory_holds_what_is_written() {
    let Some(device) = device() else { return };
    let memory = DeviceMemory::new(&device, 16).expect("memory");
    memory
        .write(&device, &[1.5_f32, -2.0, 3.25, 4.0])
        .expect("written");
    let mut back = [0.0_f32; 4];
    memory.read(&device, &mut back).expect("read");
    assert_eq!(back, [1.5, -2.0, 3.25, 4.0]);
    let mut bytes = [0_u8; 4];
    memory.read(&device, &mut bytes).expect("read as bytes");
    assert_eq!(bytes, 1.5_f32.to_le_bytes());
    assert!(memory.write(&device, &[0_u8; 17]).is_err(), "too many");
    assert!(memory.read(&device, &mut [0_u8; 17]).is_err(), "too few");
}

#[test]
fn a_blank_is_what_is_copied_into_it() {
    let Some(device) = device() else { return };
    let source = nv12(64, 36);
    let on_gpu = run(Upload::new(&device), [source.clone()]).remove(0);
    let mut blank = device.blank(source.format).expect("a blank");
    blank.copy_from(&device, &on_gpu.buffer).expect("copied");
    let copy = Picture {
        buffer: blank.finish(&device).expect("finished"),
        ..on_gpu
    };
    let back = run(Download::new(&device), [copy]).remove(0);
    assert_eq!(back.buffer.planes, source.buffer.planes);
}

#[test]
fn warp_samples_as_opencv_does_on_the_cpu() {
    let Some(device) = device() else { return };
    for source in [nv12(320, 180), p010(320, 180)] {
        let on_gpu = run(Upload::new(&device), [source.clone()]).remove(0);
        let colors = Colorimetry::assumed(source.format.height);
        // A crop that turns, scales, and runs off the picture, and a
        // letterbox: a resize into the corner of a black square.
        let (c, s) = (0.3_f64.cos() * 1.7, 0.3_f64.sin() * 1.7);
        let crop = Warp {
            map: Affine([c, -s, 150.0, s, c, -40.0]),
            size: (112, 112),
            extent: (112, 112),
            border: Border::Black,
            filter: Filter::Bilinear,
            normalize: Normalize::uniform(127.5, 127.5),
            colors,
        };
        let letterbox = Warp {
            map: Affine::resize((320, 180), (128, 72)),
            size: (128, 128),
            extent: (128, 72),
            border: Border::Edge,
            filter: Filter::Bilinear,
            normalize: Normalize::uniform(0.0, 1.0),
            colors,
        };
        for (name, sampling, unit) in
            [("crop", crop, 127.5), ("letterbox", letterbox, 1.0)]
        {
            let (width, height) = sampling.size;
            let tensor = DeviceMemory::new(&device, (width * height * 3 * 4) as usize)
                .expect("memory");
            warp(&device, &on_gpu.buffer, &sampling, &tensor).expect("warped");
            let mut gpu = vec![0.0_f32; (width * height * 3) as usize];
            tensor.read(&device, &mut gpu).expect("read");
            let cpu = warp_cpu(&source, &sampling);
            let off = furthest(&gpu, &cpu) * unit;
            assert!(
                off <= 1.0 + 1e-3,
                "{:?} {name}: {off} levels from the CPU's",
                source.format.pixels
            );
        }
    }
}

/// What `blend` makes of `picture`, on the CPU.
fn blend_cpu(picture: &Picture<Host>, tensor: &[f32], paste: &Paste) -> [Vec<u8>; 2] {
    let (width, height) = (
        picture.format.width as usize,
        picture.format.height as usize,
    );
    let size = paste.size as usize;
    let plane = size * size;
    let to_yuv = paste.colors.to_yuv();
    let map = paste.map.0.map(|value| value as f32);
    let Normalize { mean, std } = paste.normalize;
    let (low, high, sigma) = (
        paste.mask.inset - 0.5,
        size as f32 - 0.5 - paste.mask.inset,
        paste.mask.sigma,
    );
    let cover = |t: f32| {
        let k = std::f32::consts::FRAC_1_SQRT_2 / sigma;
        0.5 * (erf((t - low) * k) - erf((t - high) * k))
    };
    let at = |u: f32, v: f32| -> [f32; 3] {
        let (x0, y0) = (u.floor() as i64, v.floor() as i64);
        let (ax, ay) = (u - u.floor(), v - v.floor());
        let mut sum = [0.0_f32; 3];
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                let px = (x0 + dx).clamp(0, size as i64 - 1) as usize;
                let py = (y0 + dy).clamp(0, size as i64 - 1) as usize;
                for (channel, sum) in sum.iter_mut().enumerate() {
                    *sum += wx * wy * tensor[channel * plane + py * size + px];
                }
            }
        }
        [0, 1, 2].map(|channel| {
            (sum[channel] * std[channel] + mean[channel]).clamp(0.0, 255.0)
        })
    };
    let [mut luma, mut chroma] =
        [0, 1].map(|plane| picture.buffer.planes[plane].to_vec());
    let stride = picture.buffer.strides[0];
    for y0 in (0..height).step_by(2) {
        for x0 in (0..width).step_by(2) {
            let (mut alpha_sum, mut u_sum, mut v_sum, mut pixels) =
                (0.0_f32, 0.0_f32, 0.0_f32, 0);
            for (x, y) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)] {
                if x >= width || y >= height {
                    continue;
                }
                pixels += 1;
                let (fx, fy) = (x as f32, y as f32);
                let u = map[0] * fx + map[1] * fy + map[2];
                let v = map[3] * fx + map[4] * fy + map[5];
                let alpha = cover(u) * cover(v) * paste.opacity;
                if alpha <= 0.0 {
                    continue;
                }
                let c = at(u, v);
                let yuv = [0, 1, 2].map(|row| {
                    let m = &to_yuv[row * 4..row * 4 + 4];
                    m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3]
                });
                let sample = &mut luma[y * stride + x];
                *sample = (alpha * yuv[0] + (1.0 - alpha) * f32::from(*sample))
                    .clamp(0.0, 255.0)
                    .round_ties_even() as u8;
                alpha_sum += alpha;
                u_sum += alpha * yuv[1];
                v_sum += alpha * yuv[2];
            }
            if pixels == 0 || alpha_sum <= 0.0 {
                continue;
            }
            let a = alpha_sum / pixels as f32;
            let uv = (y0 / 2) * picture.buffer.strides[1] + x0;
            for (index, sum) in [(uv, u_sum), (uv + 1, v_sum)] {
                let sample = &mut chroma[index];
                *sample = (a * (sum / alpha_sum) + (1.0 - a) * f32::from(*sample))
                    .clamp(0.0, 255.0)
                    .round_ties_even() as u8;
            }
        }
    }
    [luma, chroma]
}

/// The error function, to well within a level of 8 bits (Abramowitz and
/// Stegun 7.1.26).
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t
        * (0.254_829_6
            + t * (-0.284_496_7
                + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    (1.0 - poly * (-x * x).exp()).copysign(x)
}

#[test]
fn blend_pastes_through_its_mask_as_the_cpu_does() {
    let Some(device) = device() else { return };
    let frame = nv12(320, 180);
    let on_gpu = run(Upload::new(&device), [frame.clone()]).remove(0);
    let size = 64_u32;
    let plane = (size * size) as usize;
    // On a 0–1 scale, as inswapper gives faces.
    let tensor: Vec<f32> = (0..3 * plane)
        .map(|i| {
            let (channel, at) = (i / plane, i % plane);
            ((at % 64) as f32 / 63.0 * 0.6 + channel as f32 * 0.2).min(1.0)
        })
        .collect();
    // The picture to the tensor: a face 1.6 times the tensor, turned a
    // little, at (120, 40).
    let (c, s) = (0.2_f64.cos() / 1.6, 0.2_f64.sin() / 1.6);
    let paste = Paste {
        map: Affine([c, s, -120.0 * c - 40.0 * s, -s, c, 120.0 * s - 40.0 * c]),
        size,
        normalize: Normalize::uniform(0.0, 255.0),
        mask: Mask {
            inset: 6.0,
            sigma: 2.0,
        },
        opacity: 1.0,
        colors: Colorimetry::assumed(180),
    };
    // The same face on GFPGAN's scale, from −1 to 1, part of the way in; and
    // none of the way, which leaves the picture as it was.
    let scaled: Vec<f32> = tensor.iter().map(|value| 2.0 * value - 1.0).collect();
    let gfpgan = Paste {
        normalize: Normalize::uniform(127.5, 127.5),
        opacity: 0.6,
        ..paste
    };
    let cases = [
        (&tensor, paste),
        (&scaled, gfpgan),
        (
            &scaled,
            Paste {
                opacity: 0.0,
                ..gfpgan
            },
        ),
    ];
    for (tensor, paste) in cases {
        let memory = DeviceMemory::new(&device, tensor.len() * 4).expect("memory");
        memory.write(&device, tensor).expect("written");
        let mut blank = device.blank(frame.format).expect("a blank");
        blank.copy_from(&device, &on_gpu.buffer).expect("copied");
        blend(&device, &mut blank, &memory, &paste).expect("blended");
        let blended = Picture {
            buffer: blank.finish(&device).expect("finished"),
            ..on_gpu.clone()
        };
        let gpu = run(Download::new(&device), [blended]).remove(0);
        let cpu = blend_cpu(&frame, tensor, &paste);
        for (plane, (gpu, cpu)) in gpu.buffer.planes.iter().zip(&cpu).enumerate() {
            let off = gpu
                .iter()
                .zip(cpu)
                .map(|(a, b)| a.abs_diff(*b))
                .max()
                .unwrap_or(0);
            assert!(
                off <= 1,
                "opacity {}, plane {plane}: {off} levels from the CPU's",
                paste.opacity
            );
        }
        let changed = gpu.buffer.planes[0]
            .iter()
            .zip(frame.buffer.planes[0].iter())
            .filter(|(a, b)| a.abs_diff(**b) > 1)
            .count();
        if paste.opacity > 0.0 {
            assert!(
                changed > 2_000,
                "opacity {}: the face landed, {changed} pixels changed",
                paste.opacity
            );
        } else {
            assert_eq!(
                gpu.buffer.planes, frame.buffer.planes,
                "an opacity of 0 leaves the picture as it was"
            );
        }
    }
}

#[test]
fn ten_bit_pictures_turn_to_eight_bits() {
    let Some(device) = device() else { return };
    let source = p010(66, 37);
    let on_gpu = run(Upload::new(&device), [source.clone()]);
    let converted = run(ToNv12::new(&device), on_gpu);
    assert_eq!(converted[0].format.pixels, PixelFormat::Nv12);
    let back = run(Download::new(&device), converted).remove(0);
    for (plane, (eight, ten)) in back
        .buffer
        .planes
        .iter()
        .zip(&source.buffer.planes)
        .enumerate()
    {
        let want: Vec<u8> = ten
            .as_chunks::<2>()
            .0
            .iter()
            .map(|sample| {
                ((u32::from(u16::from_le_bytes(*sample)) + 128) >> 8).min(255) as u8
            })
            .collect();
        assert_eq!(&eight[..], &want[..], "plane {plane}");
    }
}

/// What `warp` makes of `picture` with the area filter and a map that only
/// scales, on the CPU: each tensor pixel the average over its footprint.
fn warp_area_cpu(picture: &Picture<Host>, warp: &Warp) -> Vec<f32> {
    let (width, height) = (picture.format.width as i64, picture.format.height as i64);
    let (out_width, out_height) = (warp.size.0 as usize, warp.size.1 as usize);
    let to_rgb = warp.colors.to_rgb();
    let map = warp.map.0.map(|value| value as f32);
    let (half_u, half_v) = (0.5 * map[0].abs(), 0.5 * map[4].abs());
    let overlap = |i: i64, low: f32, high: f32| {
        ((i as f32 + 0.5).min(high) - (i as f32 - 0.5).max(low)).max(0.0)
    };
    let plane = out_width * out_height;
    let mut tensor = vec![0.0_f32; plane * 3];
    for y in 0..out_height {
        for x in 0..out_width {
            let u = map[0] * x as f32 + map[2];
            let v = map[4] * y as f32 + map[5];
            let (mut sum, mut total) = ([0.0_f32; 3], 0.0_f32);
            let rows =
                (v - half_v - 0.5).ceil() as i64..=(v + half_v + 0.5).floor() as i64;
            for py in rows {
                let wy = overlap(py, v - half_v, v + half_v);
                let columns =
                    (u - half_u - 0.5).ceil() as i64..=(u + half_u + 0.5).floor() as i64;
                for px in columns {
                    let w = wy * overlap(px, u - half_u, u + half_u);
                    if w <= 0.0 {
                        continue;
                    }
                    total += w;
                    let (sx, sy) = (px.clamp(0, width - 1), py.clamp(0, height - 1));
                    let c = rgb(picture, &to_rgb, sx as usize, sy as usize);
                    for (sum, c) in sum.iter_mut().zip(c) {
                        *sum += w * c;
                    }
                }
            }
            for (channel, sum) in sum.iter().enumerate() {
                let normalize = warp.normalize;
                tensor[channel * plane + y * out_width + x] =
                    ((sum / total).round_ties_even() - normalize.mean[channel])
                        / normalize.std[channel];
            }
        }
    }
    tensor
}

#[test]
fn an_area_warp_averages_what_it_shrinks_as_the_cpu_does() {
    let Some(device) = device() else { return };
    let source = nv12(320, 180);
    let on_gpu = run(Upload::new(&device), [source.clone()]).remove(0);
    // A third smaller, as 1080p to 720p, and a quarter the size.
    for size in [(213, 120), (80, 45)] {
        let sampling = Warp {
            map: Affine::resize((320, 180), size),
            size,
            extent: size,
            border: Border::Edge,
            filter: Filter::Area,
            normalize: Normalize::uniform(127.5, 127.5),
            colors: Colorimetry::assumed(180),
        };
        let (width, height) = size;
        let tensor = DeviceMemory::new(&device, (width * height * 3 * 4) as usize)
            .expect("memory");
        warp(&device, &on_gpu.buffer, &sampling, &tensor).expect("warped");
        let mut gpu = vec![0.0_f32; (width * height * 3) as usize];
        tensor.read(&device, &mut gpu).expect("read");
        let off = furthest(&gpu, &warp_area_cpu(&source, &sampling)) * 127.5;
        assert!(off <= 1.0 + 1e-3, "{size:?}: {off} levels from the CPU's");
        // Bilinear sampling of the same resize skips pixels the average takes.
        let bilinear = Warp {
            filter: Filter::Bilinear,
            ..sampling
        };
        warp(&device, &on_gpu.buffer, &bilinear, &tensor).expect("warped");
        let mut skipping = vec![0.0_f32; gpu.len()];
        tensor.read(&device, &mut skipping).expect("read");
        assert!(furthest(&gpu, &skipping) > 0.0, "{size:?}: no different");
    }
}

/// What `composite` makes of `picture`, on the CPU.
fn composite_cpu(
    picture: &Picture<Host>,
    tensor: &[f32],
    alpha: &[f32],
    overlay: &Overlay,
) -> [Vec<u8>; 2] {
    let (width, height) = (
        picture.format.width as usize,
        picture.format.height as usize,
    );
    let (tensor_width, tensor_height) =
        (overlay.size.0 as usize, overlay.size.1 as usize);
    let plane = tensor_width * tensor_height;
    let to_yuv = overlay.colors.to_yuv();
    let map = overlay.map.0.map(|value| value as f32);
    let Normalize { mean, std } = overlay.normalize;
    let bilinear = |u: f32, v: f32, sample: &dyn Fn(i64, i64) -> Option<f32>| {
        let (x0, y0) = (u.floor() as i64, v.floor() as i64);
        let (ax, ay) = (u - u.floor(), v - v.floor());
        let mut sum = 0.0_f32;
        for (dy, wy) in [(0, 1.0 - ay), (1, ay)] {
            for (dx, wx) in [(0, 1.0 - ax), (1, ax)] {
                if let Some(value) = sample(x0 + dx, y0 + dy) {
                    sum += wx * wy * value;
                }
            }
        }
        sum
    };
    let [mut luma, mut chroma] =
        [0, 1].map(|plane| picture.buffer.planes[plane].to_vec());
    let stride = picture.buffer.strides[0];
    for y0 in (0..height).step_by(2) {
        for x0 in (0..width).step_by(2) {
            let (mut alpha_sum, mut u_sum, mut v_sum, mut pixels) =
                (0.0_f32, 0.0_f32, 0.0_f32, 0);
            for (x, y) in [(x0, y0), (x0 + 1, y0), (x0, y0 + 1), (x0 + 1, y0 + 1)] {
                if x >= width || y >= height {
                    continue;
                }
                pixels += 1;
                let (fx, fy) = (x as f32, y as f32);
                let u = map[0] * fx + map[1] * fy + map[2];
                let v = map[3] * fx + map[4] * fy + map[5];
                let inside = |px: i64, py: i64| {
                    (px >= 0
                        && py >= 0
                        && px < tensor_width as i64
                        && py < tensor_height as i64)
                        .then(|| alpha[py as usize * tensor_width + px as usize])
                };
                let a = bilinear(u, v, &inside).clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                let c = [0, 1, 2].map(|channel| {
                    let edge = |px: i64, py: i64| {
                        let px = px.clamp(0, tensor_width as i64 - 1) as usize;
                        let py = py.clamp(0, tensor_height as i64 - 1) as usize;
                        Some(tensor[channel * plane + py * tensor_width + px])
                    };
                    (bilinear(u, v, &edge) * std[channel] + mean[channel])
                        .clamp(0.0, 255.0)
                });
                let yuv = [0, 1, 2].map(|row| {
                    let m = &to_yuv[row * 4..row * 4 + 4];
                    m[0] * c[0] + m[1] * c[1] + m[2] * c[2] + m[3]
                });
                let sample = &mut luma[y * stride + x];
                *sample = (a * yuv[0] + (1.0 - a) * f32::from(*sample))
                    .clamp(0.0, 255.0)
                    .round_ties_even() as u8;
                alpha_sum += a;
                u_sum += a * yuv[1];
                v_sum += a * yuv[2];
            }
            if pixels == 0 || alpha_sum <= 0.0 {
                continue;
            }
            let a = alpha_sum / pixels as f32;
            let uv = (y0 / 2) * picture.buffer.strides[1] + x0;
            for (index, sum) in [(uv, u_sum), (uv + 1, v_sum)] {
                let sample = &mut chroma[index];
                *sample = (a * (sum / alpha_sum) + (1.0 - a) * f32::from(*sample))
                    .clamp(0.0, 255.0)
                    .round_ties_even() as u8;
            }
        }
    }
    [luma, chroma]
}

#[test]
fn composite_lays_a_frame_over_a_picture_through_its_alpha_as_the_cpu_does() {
    let Some(device) = device() else { return };
    let frame = nv12(320, 180);
    let on_gpu = run(Upload::new(&device), [frame.clone()]).remove(0);
    // A generated frame two fifths the picture's size, from -1 to 1, and an
    // alpha that rises across it, and is zero along its left edge.
    let (width, height) = (128_u32, 72_u32);
    let plane = (width * height) as usize;
    let tensor: Vec<f32> = (0..3 * plane)
        .map(|i| {
            let (channel, at) = (i / plane, i % plane);
            ((at % width as usize) as f32 / 64.0 - 0.9 + channel as f32 * 0.3)
                .clamp(-1.0, 1.0)
        })
        .collect();
    let alpha: Vec<f32> = (0..plane)
        .map(|at| ((at % width as usize) as f32 - 10.0) / 100.0)
        .collect();
    let overlay = Overlay {
        map: Affine::resize((width, height), (320, 180)),
        size: (width, height),
        normalize: Normalize::uniform(127.5, 127.5),
        colors: Colorimetry::assumed(180),
    };
    let tensor_memory = DeviceMemory::new(&device, tensor.len() * 4).expect("memory");
    tensor_memory.write(&device, &tensor).expect("written");
    let alpha_memory = DeviceMemory::new(&device, alpha.len() * 4).expect("memory");
    alpha_memory.write(&device, &alpha).expect("written");
    let mut blank = device.blank(frame.format).expect("a blank");
    blank.copy_from(&device, &on_gpu.buffer).expect("copied");
    composite(&device, &mut blank, &tensor_memory, &alpha_memory, &overlay)
        .expect("composited");
    let composited = Picture {
        buffer: blank.finish(&device).expect("finished"),
        ..on_gpu
    };
    let gpu = run(Download::new(&device), [composited]).remove(0);
    let cpu = composite_cpu(&frame, &tensor, &alpha, &overlay);
    for (plane, (gpu, cpu)) in gpu.buffer.planes.iter().zip(&cpu).enumerate() {
        let off = gpu
            .iter()
            .zip(cpu)
            .map(|(a, b)| a.abs_diff(*b))
            .max()
            .unwrap_or(0);
        assert!(off <= 1, "plane {plane}: {off} levels from the CPU's");
    }
    // Where the alpha is zero, the picture is as it was.
    let stride = frame.buffer.strides[0];
    assert_eq!(gpu.buffer.planes[0][..20], frame.buffer.planes[0][..20]);
    assert_ne!(
        gpu.buffer.planes[0][stride * 90 + 300],
        frame.buffer.planes[0][stride * 90 + 300]
    );
}
