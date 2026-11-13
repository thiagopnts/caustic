//! Wan's diffusion transformer: the network that, given a noisy latent
//! video and how noisy it is, predicts the velocity that leads it towards a
//! clean one, as flow matching samples.
//!
//! The graph follows PyTorch running Wan under autocast: the residual
//! stream, layer norms, modulation and output head in single precision; the
//! matrix products and attention in half precision. Its parts:
//!
//! - the latent and its conditioning channels, cut into 1x2x2 patches, each
//!   a token, and, for DreamID-V, a reference latent's tokens before them;
//! - the text's tokens, embedded once a run and attended to by every block;
//! - 30 blocks of self-attention with 3D rotary positions, cross-attention
//!   to the text, and a feed-forward network, each modulated by the
//!   timestep;
//! - a head that turns the video's tokens back into a latent.
//!
//! A run holds two passes, as classifier-free guidance takes them: the same
//! latent with two references, such as DreamID-V's identity and none. The
//! timestep's embedding, a small network, runs on the CPU, and its results
//! go in as inputs.

use std::time::Instant;

use lens_cuda::{Device, DeviceBytes, Rows, copy_rows};
use retina::Model;
use retina::graph::{Attribute, DataType, Graph, MICROSOFT, Value};

use crate::Error;
use crate::checkpoint::Checkpoint;

/// The width of each attention head, in every Wan model.
const HEAD_DIM: usize = 128;
/// The text tokens Wan attends to: its prompt's, padded with zeros.
pub const TEXT_TOKENS: usize = 512;
/// The epsilon of Wan's layer and RMS norms.
const EPS: f32 = 1e-6;
/// The base of the rotary positions' frequencies.
const THETA: f32 = 10_000.0;

/// A Wan transformer's dimensions, as its checkpoint's shapes tell them.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Config {
    /// The width of its tokens.
    pub dim: usize,
    /// The width of its feed-forward networks.
    pub ffn: usize,
    /// Its attention heads.
    pub heads: usize,
    /// Its blocks.
    pub layers: usize,
    /// The channels of its input: the noisy latent's, then the
    /// conditioning's.
    pub in_channels: usize,
    /// The channels of the latent it predicts for.
    pub out_channels: usize,
    /// The width of the text encoder's tokens.
    pub text_dim: usize,
    /// The width of the timestep's sinusoidal embedding.
    pub freq_dim: usize,
    /// Its patches' frames, rows, and columns.
    pub patch: [usize; 3],
    /// Whether it takes a reference latent's tokens, as DreamID-V does.
    pub reference: bool,
}

impl Config {
    /// The dimensions of the transformer `checkpoint` holds.
    ///
    /// # Errors
    ///
    /// The checkpoint is not a Wan transformer's.
    pub fn of(checkpoint: &Checkpoint) -> Result<Self, Error> {
        let malformed = |message: String| Error::Weights {
            path: checkpoint.path().to_owned(),
            message,
        };
        let shape = |name: &str| {
            checkpoint
                .entry(name)
                .map(|entry| entry.shape.clone())
                .ok_or_else(|| malformed(format!("no {name}: not a Wan transformer")))
        };
        let patch = shape("patch_embedding.weight")?;
        let [dim, in_channels, frames, rows, columns] = patch[..] else {
            return Err(malformed(format!("a patch embedding of {patch:?}")));
        };
        let layers = (0..)
            .take_while(|layer| {
                checkpoint
                    .entry(&format!("blocks.{layer}.modulation"))
                    .is_some()
            })
            .count();
        let head = shape("head.head.weight")?;
        let config = Self {
            dim,
            ffn: shape("blocks.0.ffn.0.weight")?[0],
            heads: dim / HEAD_DIM,
            layers,
            in_channels,
            out_channels: head[0] / (frames * rows * columns),
            text_dim: shape("text_embedding.0.weight")?[1],
            freq_dim: shape("time_embedding.0.weight")?[1],
            patch: [frames, rows, columns],
            reference: checkpoint.entry("ref_conv.weight").is_some(),
        };
        if !dim.is_multiple_of(HEAD_DIM) || frames != 1 || layers == 0 {
            return Err(malformed(format!("an unexpected transformer: {config:?}")));
        }
        Ok(config)
    }

    /// The channels of the conditioning that comes with the noisy latent.
    pub fn condition_channels(&self) -> usize {
        self.in_channels - self.out_channels
    }
}

/// The size of the latents a transformer is built for: frames, rows, and
/// columns.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Latents {
    /// Latent frames.
    pub frames: usize,
    /// Rows.
    pub height: usize,
    /// Columns.
    pub width: usize,
}

impl Latents {
    fn len(self) -> usize {
        self.frames * self.height * self.width
    }
}

/// A Wan transformer on a device, for latents of one size.
pub struct Transformer {
    device: Device,
    model: Model,
    config: Config,
    latents: Latents,
    time: Timestep,
}

impl Transformer {
    /// The transformer `checkpoint` holds, on `device`, for latents of
    /// `latents`' size, whose rows and columns its patches divide.
    ///
    /// # Errors
    ///
    /// The checkpoint is not a Wan transformer's, the patches do not divide
    /// the latents, or ONNX Runtime refuses the graph.
    pub fn new(
        device: &Device,
        checkpoint: &Checkpoint,
        latents: Latents,
    ) -> Result<Self, Error> {
        let config = Config::of(checkpoint)?;
        let [_, rows, columns] = config.patch;
        if latents.frames == 0
            || !latents.height.is_multiple_of(rows)
            || !latents.width.is_multiple_of(columns)
        {
            return Err(Error::Shape(format!(
                "latents of {latents:?} in patches of {rows}x{columns}"
            )));
        }
        let started = Instant::now();
        let graph = Net::new(checkpoint, config, latents).build()?;
        log::info!(
            "built Wan's transformer, {} weights, for {latents:?} latents in {:?}",
            graph.weights().len(),
            started.elapsed()
        );
        let started = Instant::now();
        let model = Model::build(device, "Wan transformer", &graph, &[])?;
        drop(graph);
        log::info!("loaded it in {:?}", started.elapsed());
        Ok(Self {
            device: device.clone(),
            model,
            config,
            latents,
            time: Timestep::read(checkpoint, config)?,
        })
    }

    /// Its dimensions.
    pub fn config(&self) -> Config {
        self.config
    }

    /// The size of the latents it is built for.
    pub fn latents(&self) -> Latents {
        self.latents
    }

    /// Sets the conditioning channels that come with the noisy latent
    /// through a sampling, `[condition channels, frames, height, width]`,
    /// from device memory, such as DreamID-V's video and mask latents.
    ///
    /// # Errors
    ///
    /// The transformer takes no conditioning, the memory does not hold it,
    /// or the device fails.
    pub fn set_condition(&mut self, condition: &impl DeviceBytes) -> Result<(), Error> {
        if self.config.condition_channels() == 0 {
            return Err(Error::Shape(
                "the transformer takes no conditioning".to_owned(),
            ));
        }
        copy_into(&self.device, &self.model, "condition", condition)
    }

    /// Sets the two passes' reference latents through a sampling, `[2, 16,
    /// height, width]`, from device memory, such as DreamID-V's identity and
    /// zeros.
    ///
    /// # Errors
    ///
    /// The transformer takes no reference, the memory does not hold it, or
    /// the device fails.
    pub fn set_reference(&mut self, reference: &impl DeviceBytes) -> Result<(), Error> {
        if !self.config.reference {
            return Err(Error::Shape(
                "the transformer takes no reference".to_owned(),
            ));
        }
        copy_into(&self.device, &self.model, "reference", reference)
    }

    /// Sets the text the blocks attend to: up to 512 tokens of the text
    /// encoder's output, `[tokens, text width]`, padded with zeros as Wan
    /// pads them.
    ///
    /// # Errors
    ///
    /// There are more tokens than 512, or the device fails.
    pub fn set_text(&mut self, tokens: &[f32]) -> Result<(), Error> {
        let width = self.config.text_dim;
        if !tokens.len().is_multiple_of(width) || tokens.len() > TEXT_TOKENS * width {
            return Err(Error::Shape(format!(
                "{} values: text of up to {TEXT_TOKENS} tokens of {width}",
                tokens.len()
            )));
        }
        let mut padded = tokens.to_vec();
        padded.resize(TEXT_TOKENS * width, 0.0);
        lens_cuda::write(&self.device, input(&self.model, "context"), &padded)?;
        Ok(())
    }

    /// The velocities the two passes predict for `latent`, `[16, frames,
    /// height, width]` in system memory, at `timestep`, one of a sampler's
    /// thousandths of the way from data to noise: into `velocity`, `[2, 16,
    /// frames, height, width]`.
    ///
    /// # Errors
    ///
    /// The latent or velocity is not of the transformer's size, or the
    /// device or ONNX Runtime fails.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "wan_transformer", level = "debug", skip_all)
    )]
    pub fn predict(
        &mut self,
        timestep: f64,
        latent: &[f32],
        velocity: &mut [f32],
    ) -> Result<(), Error> {
        let size = self.config.out_channels * self.latents.len();
        if latent.len() != size || velocity.len() != 2 * size {
            return Err(Error::Shape(format!(
                "a latent of {} values and velocities of {}, for {size} and {}",
                latent.len(),
                velocity.len(),
                2 * size
            )));
        }
        let (modulation, head) = self.time.modulation(timestep);
        let device = &self.device;
        lens_cuda::write(device, input(&self.model, "latent"), latent)?;
        lens_cuda::write(device, input(&self.model, "modulation"), &modulation)?;
        lens_cuda::write(device, input(&self.model, "head"), &head)?;
        let started = Instant::now();
        self.model.run()?;
        log::debug!("predicted at {timestep} in {:?}", started.elapsed());
        let output = self
            .model
            .output("velocity")
            .expect("the transformer's graph names its velocity");
        lens_cuda::read(device, output, velocity)?;
        Ok(())
    }
}

/// One of the graph's own inputs.
fn input<'m>(model: &'m Model, name: &str) -> &'m retina::Tensor {
    model
        .input(name)
        .expect("the transformer's graph names its inputs")
}

/// Copies the start of `from` into the input `name`, which it fills.
fn copy_into(
    device: &Device,
    model: &Model,
    name: &str,
    from: &impl DeviceBytes,
) -> Result<(), Error> {
    let to = input(model, name);
    let bytes = to.byte_len();
    if from.byte_len() < bytes {
        return Err(Error::Shape(format!(
            "{name} takes {bytes} bytes, from {}",
            from.byte_len()
        )));
    }
    let rows = Rows {
        offset: 0,
        pitch: bytes,
    };
    copy_rows(device, (from, rows), (to, rows), bytes, 1)?;
    Ok(())
}

/// The timestep's embedding, which runs on the CPU: a sinusoid, two linear
/// layers, then each block's modulation from the embedding.
struct Timestep {
    config: Config,
    embedding: [Linear; 2],
    projection: Linear,
    /// Each block's own modulation, `[layers, 6, dim]`, and the head's, `[2,
    /// dim]`.
    blocks: Vec<f32>,
    head: Vec<f32>,
}

/// A linear layer's weights, `[out, in]`, and bias.
struct Linear {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Linear {
    fn read(checkpoint: &Checkpoint, prefix: &str) -> Result<Self, Error> {
        Ok(Self {
            weight: floats(checkpoint, &format!("{prefix}.weight"))?,
            bias: floats(checkpoint, &format!("{prefix}.bias"))?,
        })
    }

    fn apply(&self, x: &[f32]) -> Vec<f32> {
        self.weight
            .chunks_exact(x.len())
            .zip(&self.bias)
            .map(|(row, bias)| {
                let sum: f64 = row
                    .iter()
                    .zip(x)
                    .map(|(w, x)| f64::from(*w) * f64::from(*x))
                    .sum();
                (sum + f64::from(*bias)) as f32
            })
            .collect()
    }
}

fn silu(x: &[f32]) -> Vec<f32> {
    x.iter().map(|x| x / (1.0 + (-x).exp())).collect()
}

fn floats(checkpoint: &Checkpoint, name: &str) -> Result<Vec<f32>, Error> {
    let tensor = checkpoint.read(name)?;
    tensor.to_f32().ok_or_else(|| Error::Weights {
        path: checkpoint.path().to_owned(),
        message: format!("{name} holds {:?}, not floats", tensor.dtype),
    })
}

impl Timestep {
    fn read(checkpoint: &Checkpoint, config: Config) -> Result<Self, Error> {
        let mut blocks = Vec::with_capacity(config.layers * 6 * config.dim);
        for layer in 0..config.layers {
            blocks.extend(floats(checkpoint, &format!("blocks.{layer}.modulation"))?);
        }
        Ok(Self {
            config,
            embedding: [
                Linear::read(checkpoint, "time_embedding.0")?,
                Linear::read(checkpoint, "time_embedding.2")?,
            ],
            projection: Linear::read(checkpoint, "time_projection.1")?,
            blocks,
            head: floats(checkpoint, "head.modulation")?,
        })
    }

    /// The blocks' modulation at `timestep`, `[layers, 6, dim]`, as shift,
    /// one plus scale, and gate, before attention then before the
    /// feed-forward network; and the head's, `[2, dim]`, as shift and one
    /// plus scale.
    fn modulation(&self, timestep: f64) -> (Vec<f32>, Vec<f32>) {
        let dim = self.config.dim;
        // Wan's sinusoid, in double precision.
        let half = self.config.freq_dim / 2;
        let angles: Vec<f64> = (0..half)
            .map(|i| timestep * 10_000_f64.powf(-(i as f64) / half as f64))
            .collect();
        let sinusoid: Vec<f32> = angles
            .iter()
            .map(|angle| angle.cos() as f32)
            .chain(angles.iter().map(|angle| angle.sin() as f32))
            .collect();
        let hidden = silu(&self.embedding[0].apply(&sinusoid));
        let embedding = self.embedding[1].apply(&hidden);
        let projected = self.projection.apply(&silu(&embedding));
        let mut blocks = self.blocks.clone();
        for block in blocks.chunks_exact_mut(6 * dim) {
            for (part, values) in block.chunks_exact_mut(dim).enumerate() {
                let offset = &projected[part * dim..(part + 1) * dim];
                for (value, offset) in values.iter_mut().zip(offset) {
                    *value += offset;
                    // Scales go in as one plus themselves.
                    if part % 3 == 1 {
                        *value += 1.0;
                    }
                }
            }
        }
        let mut head = self.head.clone();
        for (part, values) in head.chunks_exact_mut(dim).enumerate() {
            for (value, offset) in values.iter_mut().zip(&embedding) {
                *value += offset;
                if part == 1 {
                    *value += 1.0;
                }
            }
        }
        (blocks, head)
    }
}

/// The transformer's graph under construction.
struct Net<'a> {
    graph: Graph,
    weights: &'a Checkpoint,
    config: Config,
    latents: Latents,
}

impl<'a> Net<'a> {
    fn new(weights: &'a Checkpoint, config: Config, latents: Latents) -> Self {
        Self {
            graph: Graph::new("Wan transformer"),
            weights,
            config,
            latents,
        }
    }

    /// The patches' grid: frames, rows, and columns.
    fn grid(&self) -> [usize; 3] {
        let [frames, rows, columns] = self.config.patch;
        [
            self.latents.frames / frames,
            self.latents.height / rows,
            self.latents.width / columns,
        ]
    }

    /// All tokens: the reference's, then the video's.
    fn tokens(&self) -> usize {
        let [frames, rows, columns] = self.grid();
        self.reference_tokens() + frames * rows * columns
    }

    /// The reference's tokens: one frame of the grid, or none.
    fn reference_tokens(&self) -> usize {
        let [_, rows, columns] = self.grid();
        if self.config.reference {
            rows * columns
        } else {
            0
        }
    }

    fn build(mut self) -> Result<Graph, Error> {
        let Config {
            dim,
            out_channels: out,
            ..
        } = self.config;
        let [frames, rows, columns] = self.grid();
        let video = frames * rows * columns;
        let tokens = self.tokens();
        let (height, width) = (self.latents.height as i64, self.latents.width as i64);

        let latent = self.graph.input(
            "latent",
            DataType::Float,
            &[out as i64, self.latents.frames as i64, height, width],
        );
        let input = if self.config.condition_channels() > 0 {
            let condition = self.graph.input(
                "condition",
                DataType::Float,
                &[
                    self.config.condition_channels() as i64,
                    self.latents.frames as i64,
                    height,
                    width,
                ],
            );
            self.graph.op(
                "Concat",
                &[&latent, &condition],
                &[("axis", Attribute::Int(0))],
            )
        } else {
            latent
        };
        let context = self.graph.input(
            "context",
            DataType::Float,
            &[TEXT_TOKENS as i64, self.config.text_dim as i64],
        );
        let modulation = self.graph.input(
            "modulation",
            DataType::Float,
            &[self.config.layers as i64, 6, dim as i64],
        );
        let head = self.graph.input("head", DataType::Float, &[2, dim as i64]);

        // The video's patches, each a token, then the reference's before
        // them, for each pass.
        let input = self.unsqueeze(&input, 0);
        let input = self.half(&input);
        let patches = self.conv(&input, "patch_embedding", self.config.patch)?;
        let patches = self.reshape(&patches, &[dim as i64, video as i64]);
        let patches = self.transpose(&patches, &[1, 0]);
        let patches = self.single(&patches);
        let patches = self.unsqueeze(&patches, 0);
        let shape = self
            .graph
            .constant_i64(&[3], &[2, video as i64, dim as i64]);
        let mut x = self.graph.op("Expand", &[&patches, &shape], &[]);
        if self.config.reference {
            let reference =
                self.graph
                    .input("reference", DataType::Float, &[2, 16, height, width]);
            let reference = self.half(&reference);
            let [_, rows_patch, columns_patch] = self.config.patch;
            let tokens =
                self.conv(&reference, "ref_conv", [0, rows_patch, columns_patch])?;
            let count = self.reference_tokens() as i64;
            let tokens = self.reshape(&tokens, &[2, dim as i64, count]);
            let tokens = self.transpose(&tokens, &[0, 2, 1]);
            let tokens = self.single(&tokens);
            x = self
                .graph
                .op("Concat", &[&tokens, &x], &[("axis", Attribute::Int(1))]);
        }
        let mut x = self.reshape(&x, &[2 * tokens as i64, dim as i64]);

        // The text, embedded.
        let text = self.half(&context);
        let text = self.linear(&text, "text_embedding.0", false)?;
        let text = self.gelu(&text, "text_embedding.0")?;
        let text = self.linear(&text, "text_embedding.2", true)?;

        let (cos, sin) = self.rotary();
        for layer in 0..self.config.layers {
            x = self.block(layer, &x, &text, &modulation, (&cos, &sin))?;
        }

        // The video's tokens, back into a latent.
        let x = self.reshape(&x, &[2, tokens as i64, dim as i64]);
        let x = self.slice(&x, 1, self.reference_tokens() as i64, tokens as i64);
        let x = self.reshape(&x, &[2 * video as i64, dim as i64]);
        let shift = self.row(&head, 0);
        let scale = self.row(&head, 1);
        let x = self.layer_norm(&x, &scale, Some(&shift));
        let weight = self.weight("head.head.weight", DataType::Float)?;
        let bias = self.weight("head.head.bias", DataType::Float)?;
        let x = self.graph.op(
            "Gemm",
            &[&x, &weight, &bias],
            &[("transB", Attribute::Int(1))],
        );
        let [_, rows_patch, columns_patch] = self.config.patch;
        let (frames, rows, columns) = (frames as i64, rows as i64, columns as i64);
        let (p, q) = (rows_patch as i64, columns_patch as i64);
        let x = self.reshape(&x, &[2, frames, rows, columns, p, q, out as i64]);
        let x = self.transpose(&x, &[0, 6, 1, 2, 4, 3, 5]);
        let shape = [2, out as i64, frames, rows * p, columns * q];
        let x = self.reshape(&x, &shape);
        self.graph.output(&x, "velocity", DataType::Float, &shape);
        Ok(self.graph)
    }

    /// Block `layer` on the tokens `x`, `[2 tokens, dim]` in single
    /// precision.
    fn block(
        &mut self,
        layer: usize,
        x: &Value,
        text: &Value,
        modulation: &Value,
        rotary: (&Value, &Value),
    ) -> Result<Value, Error> {
        let dim = self.config.dim as i64;
        let tokens = self.tokens() as i64;
        let prefix = format!("blocks.{layer}");
        let index = self.graph.constant_i64(&[], &[layer as i64]);
        let own = self.graph.op(
            "Gather",
            &[modulation, &index],
            &[("axis", Attribute::Int(0))],
        );
        let part = |net: &mut Self, at: i64| net.row(&own, at);

        // Self-attention.
        let (shift, scale, gate) = (part(self, 0), part(self, 1), part(self, 2));
        let h = self.layer_norm(x, &scale, Some(&shift));
        let h = self.half(&h);
        let attention = format!("{prefix}.self_attn");
        let qkv = self.fused_qkv(&h, &attention)?;
        let [q, k, v] = self.split(&qkv, 1, 3);
        let q = self.rms(&q, &format!("{attention}.norm_q.weight"))?;
        let k = self.rms(&k, &format!("{attention}.norm_k.weight"))?;
        let batched = [2, tokens, dim];
        let q = self.reshape(&q, &batched);
        let k = self.reshape(&k, &batched);
        let v = self.reshape(&v, &batched);
        let q = self.rope(&q, rotary);
        let k = self.rope(&k, rotary);
        let attended = self.attention(&q, &k, &v);
        let attended = self.reshape(&attended, &[2 * tokens, dim]);
        let out = self.linear(&attended, &format!("{attention}.o"), true)?;
        let x = self.gated(x, &out, &gate);

        // Cross-attention to the text.
        let cross = format!("{prefix}.cross_attn");
        let norm = format!("{prefix}.norm3");
        let weight = self.weight(&format!("{norm}.weight"), DataType::Float)?;
        let bias = self.weight(&format!("{norm}.bias"), DataType::Float)?;
        let h = self.layer_norm(&x, &weight, Some(&bias));
        let h = self.half(&h);
        let q = self.linear(&h, &format!("{cross}.q"), true)?;
        let q = self.rms(&q, &format!("{cross}.norm_q.weight"))?;
        let q = self.reshape(&q, &batched);
        let k = self.linear(text, &format!("{cross}.k"), true)?;
        let k = self.rms(&k, &format!("{cross}.norm_k.weight"))?;
        let v = self.linear(text, &format!("{cross}.v"), true)?;
        let both = self.graph.constant_i64(&[3], &[2, TEXT_TOKENS as i64, dim]);
        let k = self.unsqueeze(&k, 0);
        let k = self.graph.op("Expand", &[&k, &both], &[]);
        let v = self.unsqueeze(&v, 0);
        let v = self.graph.op("Expand", &[&v, &both], &[]);
        let attended = self.attention(&q, &k, &v);
        let attended = self.reshape(&attended, &[2 * tokens, dim]);
        let out = self.linear(&attended, &format!("{cross}.o"), true)?;
        let out = self.single(&out);
        let x = self.graph.op("Add", &[&x, &out], &[]);

        // The feed-forward network.
        let (shift, scale, gate) = (part(self, 3), part(self, 4), part(self, 5));
        let h = self.layer_norm(&x, &scale, Some(&shift));
        let h = self.half(&h);
        let ffn = format!("{prefix}.ffn");
        let h = self.linear(&h, &format!("{ffn}.0"), false)?;
        let h = self.gelu(&h, &format!("{ffn}.0"))?;
        let out = self.linear(&h, &format!("{ffn}.2"), true)?;
        Ok(self.gated(&x, &out, &gate))
    }

    /// `x` plus `out`, in half precision, times `gate`, in single.
    fn gated(&mut self, x: &Value, out: &Value, gate: &Value) -> Value {
        let out = self.single(out);
        let out = self.graph.op("Mul", &[&out, gate], &[]);
        self.graph.op("Add", &[x, &out], &[])
    }

    /// Row `at` of `rows`, `[n, dim]`, as `[dim]`.
    fn row(&mut self, rows: &Value, at: i64) -> Value {
        let index = self.graph.constant_i64(&[], &[at]);
        self.graph
            .op("Gather", &[rows, &index], &[("axis", Attribute::Int(0))])
    }

    /// The checkpoint's tensor `name` as a weight of `dtype`, in its shape.
    fn weight(&mut self, name: &str, dtype: DataType) -> Result<Value, Error> {
        let tensor = self.weights.read(name)?;
        let shape: Vec<i64> = tensor.shape.iter().map(|dim| *dim as i64).collect();
        let bytes = match dtype {
            DataType::Float16 => tensor.to_f16_bytes(),
            _ => tensor.to_f32_bytes(),
        }
        .ok_or_else(|| Error::Weights {
            path: self.weights.path().to_owned(),
            message: format!("{name} holds {:?}, not floats", tensor.dtype),
        })?;
        Ok(self.graph.initializer(name, dtype, &shape, &bytes))
    }

    /// The linear layer `layer` of `x`, `[n, in]` in half precision, with
    /// its bias or without, when an activation adds it.
    fn linear(&mut self, x: &Value, layer: &str, bias: bool) -> Result<Value, Error> {
        let weight = self.weight(&format!("{layer}.weight"), DataType::Float16)?;
        let mut inputs = vec![x, &weight];
        let bias = if bias {
            Some(self.weight(&format!("{layer}.bias"), DataType::Float16)?)
        } else {
            None
        };
        inputs.extend(bias.as_ref());
        Ok(self
            .graph
            .op("Gemm", &inputs, &[("transB", Attribute::Int(1))]))
    }

    /// The query, key, and value projections of `x` as one product, `[n, 3
    /// dim]`.
    fn fused_qkv(&mut self, x: &Value, attention: &str) -> Result<Value, Error> {
        let dim = self.config.dim as i64;
        let mut weight = Vec::new();
        let mut bias = Vec::new();
        for part in ["q", "k", "v"] {
            let read = |name: String| -> Result<Vec<u8>, Error> {
                let tensor = self.weights.read(&name)?;
                tensor.to_f16_bytes().ok_or_else(|| Error::Weights {
                    path: self.weights.path().to_owned(),
                    message: format!("{name} holds {:?}, not floats", tensor.dtype),
                })
            };
            weight.extend(read(format!("{attention}.{part}.weight"))?);
            bias.extend(read(format!("{attention}.{part}.bias"))?);
        }
        let weight = self.graph.initializer(
            &format!("{attention}.qkv.weight"),
            DataType::Float16,
            &[3 * dim, dim],
            &weight,
        );
        let bias = self.graph.initializer(
            &format!("{attention}.qkv.bias"),
            DataType::Float16,
            &[3 * dim],
            &bias,
        );
        Ok(self.graph.op(
            "Gemm",
            &[x, &weight, &bias],
            &[("transB", Attribute::Int(1))],
        ))
    }

    /// The tanh approximation of GELU of `x` plus the layer `layer`'s bias.
    fn gelu(&mut self, x: &Value, layer: &str) -> Result<Value, Error> {
        let bias = self.weight(&format!("{layer}.bias"), DataType::Float16)?;
        Ok(self
            .graph
            .op_in(MICROSOFT, "FastGelu", &[Some(x), Some(&bias)], &[], 1)[0]
            .clone())
    }

    /// Wan's RMS norm of `x`, `[n, dim]` in half precision, over its width,
    /// computed in single precision, times the weight `weight`.
    fn rms(&mut self, x: &Value, weight: &str) -> Result<Value, Error> {
        let weight = self.weight(weight, DataType::Float16)?;
        Ok(self.graph.op(
            "SimplifiedLayerNormalization",
            &[x, &weight],
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(EPS)),
            ],
        ))
    }

    /// The layer norm of `x`, `[n, dim]` in single precision, times `scale`
    /// plus `bias`.
    fn layer_norm(&mut self, x: &Value, scale: &Value, bias: Option<&Value>) -> Value {
        let mut inputs = vec![x, scale];
        inputs.extend(bias);
        self.graph.op(
            "LayerNormalization",
            &inputs,
            &[
                ("axis", Attribute::Int(-1)),
                ("epsilon", Attribute::Float(EPS)),
            ],
        )
    }

    /// Fused attention of `q` over `k` and `v`, `[2, n, dim]` in half
    /// precision.
    fn attention(&mut self, q: &Value, k: &Value, v: &Value) -> Value {
        self.graph.op_in(
            MICROSOFT,
            "MultiHeadAttention",
            &[Some(q), Some(k), Some(v)],
            &[("num_heads", Attribute::Int(self.config.heads as i64))],
            1,
        )[0]
        .clone()
    }

    /// `x`, `[2, tokens, dim]`, its heads turned to their tokens' rotary
    /// positions.
    fn rope(&mut self, x: &Value, (cos, sin): (&Value, &Value)) -> Value {
        let start = self.graph.constant_i64(&[1], &[0]);
        self.graph.op_in(
            MICROSOFT,
            "RotaryEmbedding",
            &[Some(x), Some(&start), Some(cos), Some(sin)],
            &[
                ("interleaved", Attribute::Int(1)),
                ("num_heads", Attribute::Int(self.config.heads as i64)),
                ("rotary_embedding_dim", Attribute::Int(HEAD_DIM as i64)),
            ],
            1,
        )[0]
        .clone()
    }

    /// Each token's rotary angles' cosines and sines, `[tokens, 64]` in half
    /// precision. A token's angles are its frame's, row's, and column's in
    /// the grid, the reference's tokens being frame 0's and the video's from
    /// frame 1 on, over 22, 21, and 21 frequencies, as Wan computes them, in
    /// single precision.
    fn rotary(&mut self) -> (Value, Value) {
        let pairs = HEAD_DIM / 2;
        let bands = [pairs - 2 * (pairs / 3), pairs / 3, pairs / 3];
        let inverse: Vec<Vec<f32>> = bands
            .iter()
            .map(|&band| {
                (0..band)
                    .map(|i| 1.0 / THETA.powf((2 * i) as f32 / (2 * band) as f32))
                    .collect()
            })
            .collect();
        let [frames, rows, columns] = self.grid();
        let tokens = self.tokens();
        let mut cos = Vec::with_capacity(tokens * pairs * 2);
        let mut sin = Vec::with_capacity(tokens * pairs * 2);
        for frame in 0..frames + usize::from(self.config.reference) {
            for row in 0..rows {
                for column in 0..columns {
                    let positions = [frame, row, column];
                    for (band, position) in positions.iter().enumerate() {
                        for inverse in &inverse[band] {
                            let angle = *position as f32 * inverse;
                            cos.extend(half::f16::from_f32(angle.cos()).to_le_bytes());
                            sin.extend(half::f16::from_f32(angle.sin()).to_le_bytes());
                        }
                    }
                }
            }
        }
        let shape = [tokens as i64, pairs as i64];
        let cos = self
            .graph
            .initializer("rotary.cos", DataType::Float16, &shape, &cos);
        let sin = self
            .graph
            .initializer("rotary.sin", DataType::Float16, &shape, &sin);
        (cos, sin)
    }

    /// The convolution `layer` of `x`, with its kernel as its stride: a 3D
    /// one, or a 2D one when `patch` has no frames.
    fn conv(
        &mut self,
        x: &Value,
        layer: &str,
        patch: [usize; 3],
    ) -> Result<Value, Error> {
        let weight = self.weight(&format!("{layer}.weight"), DataType::Float16)?;
        let bias = self.weight(&format!("{layer}.bias"), DataType::Float16)?;
        let kernel: Vec<i64> = patch
            .iter()
            .filter(|size| **size > 0)
            .map(|size| *size as i64)
            .collect();
        Ok(self.graph.op(
            "Conv",
            &[x, &weight, &bias],
            &[
                ("kernel_shape", Attribute::Ints(kernel.clone())),
                ("strides", Attribute::Ints(kernel)),
            ],
        ))
    }

    fn half(&mut self, x: &Value) -> Value {
        self.graph.op("Cast", &[x], &[("to", Attribute::Int(10))])
    }

    fn single(&mut self, x: &Value) -> Value {
        self.graph.op("Cast", &[x], &[("to", Attribute::Int(1))])
    }

    fn split(&mut self, x: &Value, axis: i64, parts: usize) -> [Value; 3] {
        let outputs = self.graph.op_in(
            "",
            "Split",
            &[Some(x)],
            &[
                ("axis", Attribute::Int(axis)),
                ("num_outputs", Attribute::Int(parts as i64)),
            ],
            parts,
        );
        [outputs[0].clone(), outputs[1].clone(), outputs[2].clone()]
    }

    fn slice(&mut self, x: &Value, axis: i64, start: i64, end: i64) -> Value {
        let starts = self.graph.constant_i64(&[1], &[start]);
        let ends = self.graph.constant_i64(&[1], &[end]);
        let axes = self.graph.constant_i64(&[1], &[axis]);
        self.graph.op("Slice", &[x, &starts, &ends, &axes], &[])
    }

    fn unsqueeze(&mut self, x: &Value, axis: i64) -> Value {
        let axes = self.graph.constant_i64(&[1], &[axis]);
        self.graph.op("Unsqueeze", &[x, &axes], &[])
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
}
