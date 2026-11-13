//! Wan 2.1's VAE: a causal 3D autoencoder between 1 + 4k frames and 1 + k
//! latents of 16 channels, each an eighth of the frames' width and height.
//! DreamID-V and Wan 2.2's Animate share it.
//!
//! It sees a video a stretch at a time, as Wan's own code runs it: the
//! encoder takes the first frame alone and then four at a time, the decoder
//! one latent at a time. Each causal convolution carries the last two frames
//! of its input over to the next stretch, and each temporal downsampling its
//! last one. Those caches are the graphs' explicit inputs and outputs, in
//! device memory the graphs share, where each run replaces them. So each
//! direction is two graphs: one for the first stretch, whose convolutions
//! see zeros before it, and one for any later stretch, which reads the
//! caches.

use std::sync::Arc;
use std::time::Instant;

use lens_cuda::{Device, DeviceBytes, DeviceMemory, Rows, copy_rows};
use retina::graph::{Attribute, DataType, Graph, Value};
use retina::{Model, Placement, Tensor};

use crate::Error;
use crate::checkpoint::Checkpoint;

/// A latent's channels.
pub const CHANNELS: usize = 16;
/// How many times smaller latents are than frames, across and down.
pub const SCALE: usize = 8;
/// How many frames each latent after the first stands for.
pub const STRIDE: usize = 4;

/// The base width of the network's features, and its multiples at each of
/// the four scales.
const DIM: i64 = 96;
const MULTIPLIERS: [i64; 4] = [1, 2, 4, 4];
/// Residual blocks at each scale of the encoder; the decoder has one more.
const BLOCKS: usize = 2;
/// Whether each of the encoder's three downsamplings halves the frames too;
/// the decoder's upsamplings mirror them.
const TEMPORAL: [bool; 3] = [false, true, true];

/// The latents' mean and standard deviation, per channel, which encoding
/// takes out and decoding puts back.
const MEAN: [f32; CHANNELS] = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715,
    0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
];
const STD: [f32; CHANNELS] = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526,
    2.8652, 1.5579, 1.6382, 1.1253, 2.8251, 1.9160,
];

/// Wan 2.1's VAE encoder, on a device, for frames of one size.
pub struct Encoder {
    device: Device,
    stretches: Stretches,
    size: Size,
}

impl Encoder {
    /// The encoder of `vae`, Wan 2.1's `Wan2.1_VAE.pth`, on `device`, for
    /// frames `width` by `height` pixels, each a multiple of [`SCALE`].
    ///
    /// # Errors
    ///
    /// The size is not such multiples, the checkpoint lacks the encoder's
    /// weights or holds them in other shapes, or ONNX Runtime refuses its
    /// graphs.
    pub fn new(
        device: &Device,
        vae: &Checkpoint,
        width: usize,
        height: usize,
    ) -> Result<Self, Error> {
        let size = Size::new(width, height)?;
        let started = Instant::now();
        let stretches = Stretches::build(
            device,
            encoder(vae, size, Stretch::First)?,
            encoder(vae, size, Stretch::Later)?,
        )?;
        log::info!(
            "built Wan 2.1's VAE encoder for {width}x{height} frames in {:?}",
            started.elapsed()
        );
        Ok(Self {
            device: device.clone(),
            stretches,
            size,
        })
    }

    /// Encodes the first `frames` frames of `video`, 1 + 4k of them, as
    /// `f32`s in [-1, 1] in the order `[3, frames, height, width]`, into the
    /// 1 + k latents `latents` then holds, `[16, 1 + k, height / 8, width /
    /// 8]`. It runs on the device's stream; the work queued after it sees
    /// the latents.
    ///
    /// # Errors
    ///
    /// `frames` is not 1 + 4k, the memory does not hold the frames or
    /// latents, or the device or ONNX Runtime fails.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "vae_encode", level = "debug", skip_all, fields(frames = frames))
    )]
    pub fn encode(
        &mut self,
        video: &impl DeviceBytes,
        frames: usize,
        latents: &impl DeviceBytes,
    ) -> Result<(), Error> {
        let count = latents_for(frames)?;
        let (plane, latent) = (self.size.plane(), self.size.latent());
        fits("frames", video, 3 * frames * plane)?;
        fits("latents", latents, CHANNELS * count * latent)?;
        let started = Instant::now();
        for index in 0..count {
            let (model, start, span) = self.stretches.at(index);
            copy_rows(
                &self.device,
                (
                    video,
                    Rows {
                        offset: start * plane,
                        pitch: frames * plane,
                    },
                ),
                (
                    tensor(model.input("frames")),
                    Rows {
                        offset: 0,
                        pitch: span * plane,
                    },
                ),
                span * plane,
                3,
            )?;
            model.run()?;
            copy_rows(
                &self.device,
                (
                    tensor(model.output("latent")),
                    Rows {
                        offset: 0,
                        pitch: latent,
                    },
                ),
                (
                    latents,
                    Rows {
                        offset: index * latent,
                        pitch: count * latent,
                    },
                ),
                latent,
                CHANNELS,
            )?;
        }
        log::debug!("encoded {frames} frames in {:?}", started.elapsed());
        Ok(())
    }
}

/// Wan 2.1's VAE decoder, on a device, for frames of one size.
pub struct Decoder {
    device: Device,
    stretches: Stretches,
    size: Size,
}

impl Decoder {
    /// The decoder of `vae`, Wan 2.1's `Wan2.1_VAE.pth`, on `device`, for
    /// frames `width` by `height` pixels, each a multiple of [`SCALE`].
    ///
    /// # Errors
    ///
    /// The size is not such multiples, the checkpoint lacks the decoder's
    /// weights or holds them in other shapes, or ONNX Runtime refuses its
    /// graphs.
    pub fn new(
        device: &Device,
        vae: &Checkpoint,
        width: usize,
        height: usize,
    ) -> Result<Self, Error> {
        let size = Size::new(width, height)?;
        let started = Instant::now();
        let stretches = Stretches::build(
            device,
            decoder(vae, size, Stretch::First)?,
            decoder(vae, size, Stretch::Later)?,
        )?;
        log::info!(
            "built Wan 2.1's VAE decoder for {width}x{height} frames in {:?}",
            started.elapsed()
        );
        Ok(Self {
            device: device.clone(),
            stretches,
            size,
        })
    }

    /// Decodes the first `count` latents of `latents`, `[16, count, height /
    /// 8, width / 8]`, into the 1 + 4 (`count` - 1) frames `video` then
    /// holds, as `f32`s in [-1, 1] in the order `[3, frames, height,
    /// width]`. It runs on the device's stream; the work queued after it
    /// sees the frames.
    ///
    /// # Errors
    ///
    /// `count` is zero, the memory does not hold the latents or frames, or
    /// the device or ONNX Runtime fails.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "vae_decode", level = "debug", skip_all, fields(latents = count))
    )]
    pub fn decode(
        &mut self,
        latents: &impl DeviceBytes,
        count: usize,
        video: &impl DeviceBytes,
    ) -> Result<(), Error> {
        if count == 0 {
            return Err(Error::Shape("no latents to decode".to_owned()));
        }
        let frames = 1 + STRIDE * (count - 1);
        let (plane, latent) = (self.size.plane(), self.size.latent());
        fits("latents", latents, CHANNELS * count * latent)?;
        fits("frames", video, 3 * frames * plane)?;
        let started = Instant::now();
        // The first stretch writes every cache but the temporal
        // upsamplings', which start as zeros.
        lens_cuda::zero(&self.device, &*self.stretches.caches)?;
        for index in 0..count {
            let (model, start, span) = self.stretches.at(index);
            copy_rows(
                &self.device,
                (
                    latents,
                    Rows {
                        offset: index * latent,
                        pitch: count * latent,
                    },
                ),
                (
                    tensor(model.input("latent")),
                    Rows {
                        offset: 0,
                        pitch: latent,
                    },
                ),
                latent,
                CHANNELS,
            )?;
            model.run()?;
            copy_rows(
                &self.device,
                (
                    tensor(model.output("frames")),
                    Rows {
                        offset: 0,
                        pitch: span * plane,
                    },
                ),
                (
                    video,
                    Rows {
                        offset: start * plane,
                        pitch: frames * plane,
                    },
                ),
                span * plane,
                3,
            )?;
        }
        log::debug!("decoded {count} latents in {:?}", started.elapsed());
        Ok(())
    }
}

/// How many latents `frames` frames encode to.
fn latents_for(frames: usize) -> Result<usize, Error> {
    if frames % STRIDE != 1 {
        return Err(Error::Shape(format!(
            "{frames} frames: Wan's VAE encodes 1 + {STRIDE}k"
        )));
    }
    Ok(1 + frames / STRIDE)
}

fn fits(what: &str, memory: &impl DeviceBytes, bytes: usize) -> Result<(), Error> {
    if memory.byte_len() < bytes {
        return Err(Error::Shape(format!(
            "{what} take {bytes} bytes, in {} of device memory",
            memory.byte_len()
        )));
    }
    Ok(())
}

/// One of the graphs' own inputs or outputs.
fn tensor(tensor: Option<&Tensor>) -> &Tensor {
    tensor.expect("the VAE's graphs name their frames and latent")
}

/// Frames' width and height, in pixels.
#[derive(Clone, Copy, Debug)]
struct Size {
    width: usize,
    height: usize,
}

impl Size {
    fn new(width: usize, height: usize) -> Result<Self, Error> {
        if width == 0
            || height == 0
            || !width.is_multiple_of(SCALE)
            || !height.is_multiple_of(SCALE)
        {
            return Err(Error::Shape(format!(
                "frames of {width}x{height}: Wan's VAE takes multiples of {SCALE}"
            )));
        }
        Ok(Self { width, height })
    }

    /// The bytes of a frame's channel, as `f32`s.
    fn plane(self) -> usize {
        self.width * self.height * size_of::<f32>()
    }

    /// The bytes of a latent's channel.
    fn latent(self) -> usize {
        self.plane() / (SCALE * SCALE)
    }

    /// A stretch of `frames` frames, `[1, channels, frames, height, width]`.
    fn frames(self, channels: i64, frames: i64) -> [i64; 5] {
        [1, channels, frames, self.height as i64, self.width as i64]
    }

    /// A latent, `[1, 16, 1, height / 8, width / 8]`.
    fn latent_shape(self) -> [i64; 5] {
        let scale = SCALE as i64;
        [
            1,
            CHANNELS as i64,
            1,
            self.height as i64 / scale,
            self.width as i64 / scale,
        ]
    }
}

/// Which stretch of a video a graph runs on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Stretch {
    /// The first: zeros come before it.
    First,
    /// Any later one: the caches the one before left come before it.
    Later,
}

/// One direction of the VAE, built: its models for the first stretch and
/// for later ones, and the memory their caches share.
struct Stretches {
    first: Model,
    later: Model,
    caches: Arc<DeviceMemory>,
}

impl Stretches {
    /// The models of `first` and `later`, with each cache in one place, which
    /// `first` writes and `later` reads and replaces.
    fn build(device: &Device, first: Net, later: Net) -> Result<Self, Error> {
        let mut offsets = Vec::with_capacity(later.caches.len());
        let mut bytes = 0;
        for cache in &later.caches {
            offsets.push(bytes);
            bytes += cache.bytes().next_multiple_of(Placement::ALIGNMENT);
        }
        let caches = Arc::new(DeviceMemory::new(device, bytes)?);
        let place = |layer: &str| {
            let index = later
                .caches
                .iter()
                .position(|cache| cache.layer == layer)
                .expect("a later stretch carries every cache the first does");
            Placement::new(caches.clone(), offsets[index])
        };
        let placed: Vec<(String, Placement)> = first
            .caches
            .iter()
            .map(|cache| (cache.output(), place(&cache.layer)))
            .collect();
        let first = first.build(device, "first stretch", &placed)?;
        let placed: Vec<(String, Placement)> = later
            .caches
            .iter()
            .flat_map(|cache| {
                [
                    (cache.input(), place(&cache.layer)),
                    (cache.output(), place(&cache.layer)),
                ]
            })
            .collect();
        let later = later.build(device, "later stretches", &placed)?;
        log::debug!("the VAE's caches take {bytes} bytes");
        Ok(Self {
            first,
            later,
            caches,
        })
    }

    /// The model for stretch `index`, its first frame, and its frames.
    fn at(&mut self, index: usize) -> (&mut Model, usize, usize) {
        match index {
            0 => (&mut self.first, 0, 1),
            _ => (&mut self.later, 1 + STRIDE * (index - 1), STRIDE),
        }
    }
}

/// The encoder's graph for `stretch`: its frames in, `[1, 3, frames,
/// height, width]` in [-1, 1], as `frames`, and their latent out,
/// normalized, as `latent`.
fn encoder(weights: &Checkpoint, size: Size, stretch: Stretch) -> Result<Net<'_>, Error> {
    let frames = match stretch {
        Stretch::First => 1,
        Stretch::Later => STRIDE as i64,
    };
    let mut net = Net::new("Wan 2.1 VAE encoder", weights, stretch);
    let shape = size.frames(3, frames);
    let mut x = Video {
        value: net.graph.input("frames", DataType::Float, &shape),
        shape,
    };
    let dims: Vec<i64> = [1]
        .into_iter()
        .chain(MULTIPLIERS)
        .map(|m| DIM * m)
        .collect();
    x = net.causal(&x, "encoder.conv1", dims[0])?;
    let mut index = 0;
    for (level, &out) in dims[1..].iter().enumerate() {
        for _ in 0..BLOCKS {
            x = net.residual(&x, &format!("encoder.downsamples.{index}"), out)?;
            index += 1;
        }
        if let Some(&temporal) = TEMPORAL.get(level) {
            x = net.down(&x, &format!("encoder.downsamples.{index}"), temporal)?;
            index += 1;
        }
    }
    x = net.middle(&x, "encoder.middle")?;
    x = net.head(&x, "encoder.head", 2 * CHANNELS as i64)?;
    // The latent distribution's mean is the first half of the channels.
    x = net.conv3d(&x, "conv1", 2 * CHANNELS as i64, [1; 3], [1; 3], [0; 6])?;
    let mean = net.slice(&x.value, 1, 0, CHANNELS as i64);
    let shift = net
        .graph
        .constant_f32(&[1, CHANNELS as i64, 1, 1, 1], &MEAN);
    let scale = net
        .graph
        .constant_f32(&[1, CHANNELS as i64, 1, 1, 1], &STD.map(|std| 1.0 / std));
    let centered = net.graph.op("Sub", &[&mean, &shift], &[]);
    let latent = net.graph.op("Mul", &[&centered, &scale], &[]);
    let shape = size.latent_shape();
    debug_assert_eq!(&x.shape[2..], &shape[2..]);
    net.graph.output(&latent, "latent", DataType::Float, &shape);
    Ok(net)
}

/// The decoder's graph for `stretch`: a normalized latent in, `[1, 16, 1,
/// height / 8, width / 8]`, as `latent`, and its frames out, `[1, 3,
/// frames, height, width]` in [-1, 1], as `frames`.
fn decoder(weights: &Checkpoint, size: Size, stretch: Stretch) -> Result<Net<'_>, Error> {
    let frames = match stretch {
        Stretch::First => 1,
        Stretch::Later => STRIDE as i64,
    };
    let mut net = Net::new("Wan 2.1 VAE decoder", weights, stretch);
    let shape = size.latent_shape();
    let latent = net.graph.input("latent", DataType::Float, &shape);
    // Wan divides by the reciprocal it multiplied by.
    let scale = net
        .graph
        .constant_f32(&[1, CHANNELS as i64, 1, 1, 1], &STD.map(|std| 1.0 / std));
    let shift = net
        .graph
        .constant_f32(&[1, CHANNELS as i64, 1, 1, 1], &MEAN);
    let spread = net.graph.op("Div", &[&latent, &scale], &[]);
    let mut x = Video {
        value: net.graph.op("Add", &[&spread, &shift], &[]),
        shape,
    };
    x = net.conv3d(&x, "conv2", CHANNELS as i64, [1; 3], [1; 3], [0; 6])?;
    let dims: Vec<i64> = [MULTIPLIERS[3]]
        .into_iter()
        .chain(MULTIPLIERS.into_iter().rev())
        .map(|m| DIM * m)
        .collect();
    x = net.causal(&x, "decoder.conv1", dims[0])?;
    x = net.middle(&x, "decoder.middle")?;
    let mut index = 0;
    for (level, &out) in dims[1..].iter().enumerate() {
        for _ in 0..=BLOCKS {
            x = net.residual(&x, &format!("decoder.upsamples.{index}"), out)?;
            index += 1;
        }
        if let Some(&temporal) = TEMPORAL.iter().rev().nth(level) {
            x = net.up(&x, &format!("decoder.upsamples.{index}"), temporal)?;
            index += 1;
        }
    }
    x = net.head(&x, "decoder.head", 3)?;
    let low = net.graph.constant_f32(&[], &[-1.0]);
    let high = net.graph.constant_f32(&[], &[1.0]);
    let clamped = net.graph.op("Clip", &[&x.value, &low, &high], &[]);
    let shape = size.frames(3, frames);
    debug_assert_eq!(x.shape, shape);
    net.graph
        .output(&clamped, "frames", DataType::Float, &shape);
    Ok(net)
}

/// `x`'s values from `start` to `end` along `axis`.
fn slice(graph: &mut Graph, x: &Value, axis: i64, start: i64, end: i64) -> Value {
    let starts = graph.constant_i64(&[1], &[start]);
    let ends = graph.constant_i64(&[1], &[end]);
    let axes = graph.constant_i64(&[1], &[axis]);
    graph.op("Slice", &[x, &starts, &ends, &axes], &[])
}

/// A stretch of video in a graph, `[1, channels, frames, height, width]`.
#[derive(Clone, Debug)]
struct Video {
    value: Value,
    shape: [i64; 5],
}

impl Video {
    fn channels(&self) -> i64 {
        self.shape[1]
    }

    /// `value`, of this video's shape.
    fn with(&self, value: Value) -> Self {
        Self {
            value,
            shape: self.shape,
        }
    }
}

/// A cache a graph carries to the next stretch: the layer it is for, and
/// its shape.
#[derive(Clone, PartialEq, Debug)]
struct Cache {
    layer: String,
    shape: [i64; 5],
}

impl Cache {
    /// The input that holds it in a later stretch.
    fn input(&self) -> String {
        format!("cache:{}", self.layer)
    }

    /// The output that replaces it.
    fn output(&self) -> String {
        format!("next:{}", self.layer)
    }

    fn bytes(&self) -> usize {
        self.shape.iter().product::<i64>() as usize * size_of::<f32>()
    }
}

/// A graph of the VAE under construction for one stretch, and the caches it
/// carries to the next.
struct Net<'a> {
    name: &'static str,
    graph: Graph,
    weights: &'a Checkpoint,
    stretch: Stretch,
    caches: Vec<Cache>,
}

impl<'a> Net<'a> {
    fn new(name: &'static str, weights: &'a Checkpoint, stretch: Stretch) -> Self {
        Self {
            name,
            graph: Graph::new(name),
            weights,
            stretch,
            caches: Vec::new(),
        }
    }

    /// The graph's model on `device`, with `placed` placing its caches.
    fn build(
        self,
        device: &Device,
        stretch: &str,
        placed: &[(String, Placement)],
    ) -> Result<Model, Error> {
        let placements: Vec<(&str, Placement)> = placed
            .iter()
            .map(|(name, placement)| (name.as_str(), placement.clone()))
            .collect();
        let name = format!("{}, {stretch}", self.name);
        Ok(Model::build(device, &name, &self.graph, &placements)?)
    }

    /// The checkpoint's tensor `name`, of the shape `stored`, as `f32`s.
    fn floats(&self, name: &str, stored: &[i64]) -> Result<Vec<f32>, Error> {
        let bytes = self.weight_bytes(name, stored)?;
        let (values, _) = bytes.as_chunks::<4>();
        Ok(values
            .iter()
            .map(|value| f32::from_le_bytes(*value))
            .collect())
    }

    fn weight_bytes(&self, name: &str, stored: &[i64]) -> Result<Vec<u8>, Error> {
        let malformed = |message: String| Error::Weights {
            path: self.weights.path().to_owned(),
            message,
        };
        let tensor = self.weights.read(name)?;
        if !tensor
            .shape
            .iter()
            .map(|dim| *dim as i64)
            .eq(stored.iter().copied())
        {
            return Err(malformed(format!(
                "{name} is {:?}, rather than {stored:?}",
                tensor.shape
            )));
        }
        tensor.to_f32_bytes().ok_or_else(|| {
            malformed(format!("{name} holds {:?}, not floats", tensor.dtype))
        })
    }

    /// The checkpoint's tensor `name`, of the shape `stored`, as a weight of
    /// `shape`, which holds as many values.
    fn weight(
        &mut self,
        name: &str,
        stored: &[i64],
        shape: &[i64],
    ) -> Result<Value, Error> {
        let bytes = self.weight_bytes(name, stored)?;
        Ok(self.graph.initializer(name, DataType::Float, shape, &bytes))
    }

    /// `x`'s values from `start` to `end` along `axis`.
    fn slice(&mut self, x: &Value, axis: i64, start: i64, end: i64) -> Value {
        slice(&mut self.graph, x, axis, start, end)
    }

    fn reshape(&mut self, x: &Value, shape: &[i64]) -> Value {
        let shape = self.graph.constant_i64(&[shape.len() as i64], shape);
        self.graph.op("Reshape", &[x, &shape], &[])
    }

    fn transpose(&mut self, x: &Value, perm: &[i64]) -> Value {
        self.graph.op(
            "Transpose",
            &[x],
            &[("perm", Attribute::Ints(perm.to_vec()))],
        )
    }

    /// `x` convolved by the layer `layer`'s weights and bias into `out`
    /// channels, over `kernel` frames, rows, and columns, with `stride`, and
    /// `pads` zeros before each of those axes, then after each.
    fn conv3d(
        &mut self,
        x: &Video,
        layer: &str,
        out: i64,
        kernel: [i64; 3],
        stride: [i64; 3],
        pads: [i64; 6],
    ) -> Result<Video, Error> {
        let shape = [out, x.channels(), kernel[0], kernel[1], kernel[2]];
        self.convolve(x, layer, &shape, kernel, stride, pads)
    }

    /// Each frame of `x` convolved by the 2D layer `layer`'s 3x3 weights and
    /// bias into `out` channels, with `stride` across and down, and `pads`
    /// zeros above, left, below, and right.
    fn conv2d(
        &mut self,
        x: &Video,
        layer: &str,
        out: i64,
        stride: i64,
        pads: [i64; 4],
    ) -> Result<Video, Error> {
        let [top, left, bottom, right] = pads;
        self.convolve(
            x,
            layer,
            &[out, x.channels(), 3, 3],
            [1, 3, 3],
            [1, stride, stride],
            [0, top, left, 0, bottom, right],
        )
    }

    fn convolve(
        &mut self,
        x: &Video,
        layer: &str,
        stored: &[i64],
        kernel: [i64; 3],
        stride: [i64; 3],
        pads: [i64; 6],
    ) -> Result<Video, Error> {
        let out = stored[0];
        let shape = [out, x.channels(), kernel[0], kernel[1], kernel[2]];
        let weight = self.weight(&format!("{layer}.weight"), stored, &shape)?;
        let bias = self.weight(&format!("{layer}.bias"), &[out], &[out])?;
        let value = self.graph.op(
            "Conv",
            &[&x.value, &weight, &bias],
            &[
                ("kernel_shape", Attribute::Ints(kernel.to_vec())),
                ("strides", Attribute::Ints(stride.to_vec())),
                ("pads", Attribute::Ints(pads.to_vec())),
            ],
        );
        let along = |axis: usize| {
            (x.shape[2 + axis] + pads[axis] + pads[3 + axis] - kernel[axis])
                / stride[axis]
                + 1
        };
        Ok(Video {
            value,
            shape: [1, out, along(0), along(1), along(2)],
        })
    }

    /// `x` and what comes before it, for the layer `layer`, which sees
    /// `frames` frames back: in the first stretch, `x` alone, and how many
    /// zero frames to pad it with; in a later one, the cache of the layer's
    /// input from the stretch before, then `x`. Either way, the cache it
    /// leaves for the next stretch is the last `frames` frames of the two.
    fn carry(
        &mut self,
        x: &Video,
        layer: &str,
        frames: i64,
    ) -> Result<(Video, i64), Error> {
        let [_, channels, length, height, width] = x.shape;
        let cache = Cache {
            layer: layer.to_owned(),
            shape: [1, channels, frames, height, width],
        };
        let (before, pad) = match self.stretch {
            Stretch::First => {
                self.graph.branch(|graph| {
                    let next = if length >= frames {
                        slice(graph, &x.value, 2, length - frames, length)
                    } else {
                        let pads = graph.constant_i64(
                            &[10],
                            &[0, 0, frames - length, 0, 0, 0, 0, 0, 0, 0],
                        );
                        graph.op("Pad", &[&x.value, &pads], &[])
                    };
                    graph.output(&next, &cache.output(), DataType::Float, &cache.shape);
                });
                (x.clone(), frames)
            }
            Stretch::Later => {
                let held =
                    self.graph
                        .input(&cache.input(), DataType::Float, &cache.shape);
                let joined = self.graph.op(
                    "Concat",
                    &[&held, &x.value],
                    &[("axis", Attribute::Int(2))],
                );
                // Computed from the concatenation, which reads the cache, so
                // the cache's replacement, which takes its place, comes after.
                self.graph.branch(|graph| {
                    let next = slice(graph, &joined, 2, length, length + frames);
                    graph.output(&next, &cache.output(), DataType::Float, &cache.shape);
                });
                let joined = Video {
                    value: joined,
                    shape: [1, channels, frames + length, height, width],
                };
                (joined, 0)
            }
        };
        self.caches.push(cache);
        Ok((before, pad))
    }

    /// Wan's causal 3x3x3 convolution `layer` of `x` into `out` channels,
    /// which sees two frames back, and pads across and down by one.
    fn causal(&mut self, x: &Video, layer: &str, out: i64) -> Result<Video, Error> {
        let (x, front) = self.carry(x, layer, 2)?;
        self.conv3d(&x, layer, out, [3; 3], [1; 3], [front, 1, 1, 0, 1, 1])
    }

    /// `x` scaled to unit length across its channels, then by the square
    /// root of their number and the weight `gamma`, of the shape `stored`:
    /// Wan's RMS norm.
    fn rms(&mut self, x: &Video, gamma: &str, stored: &[i64]) -> Result<Video, Error> {
        let channels = x.channels();
        let root = (channels as f32).sqrt();
        let scale: Vec<f32> = self
            .floats(gamma, stored)?
            .into_iter()
            .map(|gamma| gamma * root)
            .collect();
        let scale = self.graph.constant_f32(&[1, channels, 1, 1, 1], &scale);
        let axes = self.graph.constant_i64(&[1], &[1]);
        let length = self.graph.op(
            "ReduceL2",
            &[&x.value, &axes],
            &[("keepdims", Attribute::Int(1))],
        );
        let floor = self.graph.constant_f32(&[], &[1e-12]);
        let length = self.graph.op("Max", &[&length, &floor], &[]);
        let unit = self.graph.op("Div", &[&x.value, &length], &[]);
        Ok(x.with(self.graph.op("Mul", &[&unit, &scale], &[])))
    }

    fn silu(&mut self, x: &Video) -> Video {
        let gate = self.graph.op("Sigmoid", &[&x.value], &[]);
        x.with(self.graph.op("Mul", &[&x.value, &gate], &[]))
    }

    /// The RMS norm `{prefix}.{index}` of `x`, then SiLU.
    fn norm_silu(
        &mut self,
        x: &Video,
        prefix: &str,
        index: usize,
    ) -> Result<Video, Error> {
        let normed = self.rms(
            x,
            &format!("{prefix}.{index}.gamma"),
            &[x.channels(), 1, 1, 1],
        )?;
        Ok(self.silu(&normed))
    }

    /// Wan's residual block `prefix` of `x`, into `out` channels.
    fn residual(&mut self, x: &Video, prefix: &str, out: i64) -> Result<Video, Error> {
        let shortcut = if x.channels() == out {
            x.clone()
        } else {
            self.conv3d(
                x,
                &format!("{prefix}.shortcut"),
                out,
                [1; 3],
                [1; 3],
                [0; 6],
            )?
        };
        let residual = format!("{prefix}.residual");
        let h = self.norm_silu(x, &residual, 0)?;
        let h = self.causal(&h, &format!("{residual}.2"), out)?;
        let h = self.norm_silu(&h, &residual, 3)?;
        let h = self.causal(&h, &format!("{residual}.6"), out)?;
        Ok(h.with(self.graph.op("Add", &[&h.value, &shortcut.value], &[])))
    }

    /// Wan's single-head self-attention `prefix` within each frame of `x`,
    /// added to `x`.
    fn attention(&mut self, x: &Video, prefix: &str) -> Result<Video, Error> {
        let [_, channels, length, height, width] = x.shape;
        let (c, n) = (channels, height * width);
        let normed = self.rms(x, &format!("{prefix}.norm.gamma"), &[c, 1, 1])?;
        let frames = self.transpose(&normed.value, &[0, 2, 1, 3, 4]);
        let frames = self.reshape(&frames, &[length, c, n]);
        let weight = self.weight(
            &format!("{prefix}.to_qkv.weight"),
            &[3 * c, c, 1, 1],
            &[3 * c, c],
        )?;
        let bias =
            self.weight(&format!("{prefix}.to_qkv.bias"), &[3 * c], &[3 * c, 1])?;
        let qkv = self.graph.op("MatMul", &[&weight, &frames], &[]);
        let qkv = self.graph.op("Add", &[&qkv, &bias], &[]);
        let q = self.slice(&qkv, 1, 0, c);
        let k = self.slice(&qkv, 1, c, 2 * c);
        let v = self.slice(&qkv, 1, 2 * c, 3 * c);
        let q = self.transpose(&q, &[0, 2, 1]);
        let scores = self.graph.op("MatMul", &[&q, &k], &[]);
        let scale = self.graph.constant_f32(&[], &[1.0 / (c as f32).sqrt()]);
        let scores = self.graph.op("Mul", &[&scores, &scale], &[]);
        let weights =
            self.graph
                .op("Softmax", &[&scores], &[("axis", Attribute::Int(-1))]);
        let v = self.transpose(&v, &[0, 2, 1]);
        let mixed = self.graph.op("MatMul", &[&weights, &v], &[]);
        let mixed = self.transpose(&mixed, &[0, 2, 1]);
        let weight =
            self.weight(&format!("{prefix}.proj.weight"), &[c, c, 1, 1], &[c, c])?;
        let bias = self.weight(&format!("{prefix}.proj.bias"), &[c], &[c, 1])?;
        let y = self.graph.op("MatMul", &[&weight, &mixed], &[]);
        let y = self.graph.op("Add", &[&y, &bias], &[]);
        let y = self.reshape(&y, &[1, length, c, height, width]);
        let y = self.transpose(&y, &[0, 2, 1, 3, 4]);
        Ok(x.with(self.graph.op("Add", &[&y, &x.value], &[])))
    }

    /// The blocks between the encoder's or decoder's ends, `prefix`: a
    /// residual block, attention, and another residual block.
    fn middle(&mut self, x: &Video, prefix: &str) -> Result<Video, Error> {
        let channels = x.channels();
        let x = self.residual(x, &format!("{prefix}.0"), channels)?;
        let x = self.attention(&x, &format!("{prefix}.1"))?;
        self.residual(&x, &format!("{prefix}.2"), channels)
    }

    /// The encoder's or decoder's last layers, `prefix`: an RMS norm, SiLU,
    /// and a causal convolution into `out` channels.
    fn head(&mut self, x: &Video, prefix: &str, out: i64) -> Result<Video, Error> {
        let x = self.norm_silu(x, prefix, 0)?;
        self.causal(&x, &format!("{prefix}.2"), out)
    }

    /// The encoder's downsampling `prefix`: a 3x3 convolution of stride 2 in
    /// each frame, after a row and a column of zeros at the end, and, when
    /// `temporal`, a convolution of stride 2 over each frame and the two
    /// before it, which halves the frames. The first stretch's single frame
    /// skips that one, which only caches it.
    fn down(&mut self, x: &Video, prefix: &str, temporal: bool) -> Result<Video, Error> {
        let channels = x.channels();
        let y = self.conv2d(
            x,
            &format!("{prefix}.resample.1"),
            channels,
            2,
            [0, 0, 1, 1],
        )?;
        if !temporal {
            return Ok(y);
        }
        let layer = format!("{prefix}.time_conv");
        let (joined, _) = self.carry(&y, &layer, 1)?;
        match self.stretch {
            Stretch::First => Ok(y),
            Stretch::Later => {
                self.conv3d(&joined, &layer, channels, [3, 1, 1], [2, 1, 1], [0; 6])
            }
        }
    }

    /// The decoder's upsampling `prefix`: when `temporal`, a convolution over
    /// each frame and the two before it into twice the channels, whose
    /// halves become two frames; then each pixel doubled across and down,
    /// and a 3x3 convolution into half the channels. The first stretch's
    /// single frame skips the temporal part, which leaves its cache zero.
    fn up(&mut self, x: &Video, prefix: &str, temporal: bool) -> Result<Video, Error> {
        let mut x = x.clone();
        if temporal && self.stretch == Stretch::Later {
            let layer = format!("{prefix}.time_conv");
            let [_, c, length, height, width] = x.shape;
            let (joined, front) = self.carry(&x, &layer, 2)?;
            let y = self.conv3d(
                &joined,
                &layer,
                2 * c,
                [3, 1, 1],
                [1; 3],
                [front, 0, 0, 0, 0, 0],
            )?;
            // Frame f's first c channels become frame 2f, the rest 2f + 1.
            let y = self.reshape(&y.value, &[1, 2, c, length, height, width]);
            let y = self.transpose(&y, &[0, 2, 3, 1, 4, 5]);
            let shape = [1, c, 2 * length, height, width];
            x = Video {
                value: self.reshape(&y, &shape),
                shape,
            };
        }
        let [_, c, length, height, width] = x.shape;
        let wide = self.reshape(&x.value, &[1, c, length, height, 1, width, 1]);
        let doubled = self
            .graph
            .constant_i64(&[7], &[1, c, length, height, 2, width, 2]);
        let wide = self.graph.op("Expand", &[&wide, &doubled], &[]);
        let shape = [1, c, length, 2 * height, 2 * width];
        let wide = Video {
            value: self.reshape(&wide, &shape),
            shape,
        };
        self.conv2d(&wide, &format!("{prefix}.resample.1"), c / 2, 1, [1; 4])
    }
}
