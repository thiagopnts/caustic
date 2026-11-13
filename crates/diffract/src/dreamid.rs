//! DreamID-V, ByteDance's face swap by video diffusion on Wan 2.1, as a
//! stage: each window of a video's pictures has each person's face replaced
//! with the face in a photo, by a transformer that sees the whole window at
//! once, keeping the person's expression, pose, and light, and then laid
//! back over the pictures where the face was, the rest of each picture as
//! it came.
//!
//! For each window, as DreamID-V prepares its inputs:
//! - the pictures are scaled down to fit an area, 1280 by 720 at most, and
//!   cropped to multiples of 16;
//! - each person, followed from picture to picture, is masked by the convex
//!   hull of their face's landmarks, grown as a 15 by 15 dilation grows it;
//! - the photo is fitted into a picture on white;
//! - Wan's VAE encodes the three, and the transformer samples the window,
//!   20 guided steps from noise, which the VAE decodes.
//!
//! Windows overlap by a few pictures, over which one window's faces fade
//! into the next's, as each window's sampling makes them a little
//! differently.
//!
//! A window takes minutes, so the stage is for files, not live streams.

use std::path::Path;
use std::time::Instant;

use image::imageops::{FilterType, overlay, resize};
use image::{Rgb, RgbImage};
use lens_cuda::ops::{
    Affine, Border, Colorimetry, Filter, Normalize, Overlay, Warp, composite, warp,
};
use lens_cuda::{Cuda, Device, DeviceMemory, Rows, copy_rows};
use lumen::picture::Picture;
use lumen::stage::{Emit, Stage};
use retina::face::{Detected, Faces};
use retina::landmark::{Landmarker, Landmarks};
use retina::mask::{coverage, grow, hull};
use retina::scrfd::Face;
use retina::track::{Track, Tracker};

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::unipc::Sampler;
use crate::wan::dit::{Latents, Transformer};
use crate::wan::vae::{self, Decoder, Encoder};

/// DreamID-V's transformer's file.
pub const TRANSFORMER: &str = "dreamidv.pth";
/// Wan 2.1's VAE's file.
pub const VAE: &str = "Wan2.1_VAE.pth";
/// The file of the text DreamID-V was trained with: the T5 encoding of its
/// prompt, which its repository ships.
pub const TEXT: &str = "context.pth";

/// How far DreamID-V's masks reach past a face's outline: a 15 by 15
/// dilation's 7 pixels, in the source's pixels.
const GROWTH: f64 = 7.0;
/// How many pictures away a person's landmarks stand in for a picture that
/// lost their face, such as to a blink of the detector.
const HOLD: usize = 8;

/// The weights a [`DreamSwap`] runs.
pub struct Weights {
    transformer: Checkpoint,
    vae: Checkpoint,
    text: Vec<f32>,
}

impl Weights {
    /// DreamID-V's weights, from `directory`: [`TRANSFORMER`], [`VAE`],
    /// and [`TEXT`].
    ///
    /// # Errors
    ///
    /// A file is missing or is not the checkpoint expected.
    pub fn open(directory: &Path) -> Result<Self, Error> {
        let text = Checkpoint::open(&directory.join(TEXT))?;
        let tokens = text.read("0")?;
        Ok(Self {
            transformer: Checkpoint::open(&directory.join(TRANSFORMER))?,
            vae: Checkpoint::open(&directory.join(VAE))?,
            text: tokens.to_f32().ok_or_else(|| Error::Weights {
                path: text.path().to_owned(),
                message: format!("the text holds {:?}, not floats", tokens.dtype),
            })?,
        })
    }
}

/// How a [`DreamSwap`] samples.
#[derive(Clone, Copy, PartialEq, Debug)]
#[non_exhaustive]
pub struct Settings {
    /// The largest area of the frames the model sees, in pixels: the
    /// source's are scaled down to fit it, never up.
    pub area: u32,
    /// The pictures of each window, 1 + 4k.
    pub window: usize,
    /// The pictures each window shares with the next, over which the first's
    /// faces fade into the second's.
    pub overlap: usize,
    /// The sampler's steps.
    pub steps: usize,
    /// How far the sampler's noise levels shift towards noise.
    pub shift: f64,
    /// How far each step goes from the prediction without the photo towards
    /// the one with it: classifier-free guidance's scale.
    pub guidance: f32,
    /// The noise's seed: each window's and person's noise follows from it.
    pub seed: u64,
    /// Which people to swap: everyone, or the largest.
    pub faces: Faces,
    /// The least height of a person's faces, as a share of the pictures'
    /// height, for them to be swapped: the model sees smaller ones in too
    /// few pixels to remake them.
    pub smallest: f32,
    /// The least height of a person's faces, as a share of the largest
    /// person's, for them to be swapped too: people further back, and faces
    /// on a poster or a screen behind the people, are left alone.
    pub foreground: f32,
    /// Whether everyone is swapped in one sampling, through the union of
    /// their masks, rather than each in a sampling of their own, which
    /// takes as many times as long. DreamID-V learned to swap one face at a
    /// time, yet swaps two together alike.
    pub together: bool,
}

impl Settings {
    /// DreamID-V's own area, 1280 by 720.
    pub const AREA_720P: u32 = 1280 * 720;
    /// A smaller one, 832 by 480, about four times as fast.
    pub const AREA_480P: u32 = 832 * 480;
}

impl Default for Settings {
    /// DreamID-V's: 81-picture windows at 720p, 20 steps shifted by 5, and a
    /// guidance of 4; windows sharing 8 pictures; everyone whose faces are a
    /// tenth of the pictures' height, and 70% of the largest person's,
    /// swapped together.
    fn default() -> Self {
        Self {
            area: Self::AREA_720P,
            window: 81,
            overlap: 8,
            steps: 20,
            shift: 5.0,
            guidance: 4.0,
            seed: 42,
            faces: Faces::All,
            smallest: 0.1,
            foreground: 0.7,
            together: true,
        }
    }
}

/// DreamID-V as a stage: from [`Detected`] NV12 pictures, as
/// [`FaceDetector`](retina::face::FaceDetector) gives them, to the same
/// pictures, swapped, in order, each window's once it is sampled.
///
/// A window whose faces cannot be swapped is dropped, and logged, so no
/// face goes on unswapped.
pub struct DreamSwap {
    device: Device,
    weights: Weights,
    settings: Settings,
    landmarker: Landmarker,
    tracker: Tracker,
    photo: RgbImage,
    transformer: Option<Transformer>,
    /// The window being gathered, the pictures it shares with the window
    /// before first.
    pending: Vec<Frame>,
    /// What the window before made of the pictures it shares with this
    /// one: each picture's layers.
    held: Vec<Vec<Layer>>,
    windows: u64,
}

/// A picture of a window, and the faces in it.
struct Frame {
    picture: Picture<Cuda>,
    faces: Vec<Marked>,
}

/// A frame a window's sampling made, `[3, height, width]` in [-1, 1] on
/// the model's grid, and its feathered outline, which it goes over a
/// picture through, as `overlay` lays it.
struct Layer {
    frame: DeviceMemory,
    alpha: Vec<f32>,
    overlay: Overlay,
}

/// A face, its person's track, and its landmarks.
struct Marked {
    track: Track,
    face: Face,
    landmarks: Landmarks,
}

impl DreamSwap {
    /// The stage on `device`, putting the face in `photo` on the people in
    /// the pictures, with `weights`, their faces outlined by `landmarker`,
    /// as `settings` says.
    ///
    /// # Errors
    ///
    /// The window is not 1 + 4k pictures, or shares all of them.
    pub fn new(
        device: &Device,
        weights: Weights,
        landmarker: Landmarker,
        photo: RgbImage,
        settings: Settings,
    ) -> Result<Self, Error> {
        if settings.window % vae::STRIDE != 1 {
            return Err(Error::Shape(format!(
                "windows of {} pictures, rather than 1 + {}k",
                settings.window,
                vae::STRIDE
            )));
        }
        if settings.overlap >= settings.window {
            return Err(Error::Shape(format!(
                "windows of {} pictures that share {} with the next",
                settings.window, settings.overlap
            )));
        }
        Ok(Self {
            device: device.clone(),
            weights,
            settings,
            landmarker,
            tracker: Tracker::default(),
            photo,
            transformer: None,
            pending: Vec::with_capacity(settings.window),
            held: Vec::new(),
            windows: 0,
        })
    }

    /// Swaps the pending window, and passes its pictures on, but for those
    /// it shares with the next, unless it is the `last`.
    fn swap_pending(&mut self, out: &mut impl Emit<Picture<Cuda>>, last: bool) {
        let mut frames = std::mem::take(&mut self.pending);
        let held = std::mem::take(&mut self.held);
        let done = if last {
            frames.len()
        } else {
            frames.len() - self.settings.overlap
        };
        let started = Instant::now();
        match self.swap(&mut frames, &held, done) {
            Ok((people, next)) => {
                log::info!(
                    "window {}: {people} people swapped in {} pictures, in {:?}",
                    self.windows,
                    frames.len(),
                    started.elapsed()
                );
                self.held = next;
            }
            Err(error) => {
                log::error!(
                    "dropping {} pictures whose faces did not swap: {error}",
                    frames.len()
                );
                return;
            }
        }
        self.windows += 1;
        self.pending = frames.split_off(done);
        for frame in frames {
            out.emit(frame.picture);
        }
    }

    /// Swaps the people in `frames`, a window of them, `held` being what
    /// the window before made of its first pictures: how many, and what it
    /// made of its pictures from `done` on, to hold for the next window.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "dreamid_window", level = "debug", skip_all)
    )]
    fn swap(
        &mut self,
        frames: &mut [Frame],
        held: &[Vec<Layer>],
        done: usize,
    ) -> Result<(usize, Vec<Vec<Layer>>), Error> {
        let people = self.people(frames);
        log::debug!("people to swap: {people:?}");
        if people.is_empty() {
            self.fade(frames, held, &[])?;
            return Ok((0, Vec::new()));
        }
        let groups: Vec<Vec<Track>> = if self.settings.together {
            vec![people.clone()]
        } else {
            people.iter().map(|person| vec![*person]).collect()
        };
        let format = frames[0].picture.format;
        let window = Window::new(
            frames.len(),
            format.width,
            format.height,
            self.settings.area,
        )?;
        let inputs = self.encode(frames, &groups, &window)?;
        let mut samples = Vec::with_capacity(groups.len());
        for (index, (mask, _)) in inputs.masks.iter().enumerate() {
            let started = Instant::now();
            samples.push(self.sample(&window, &inputs, mask, index)?);
            log::info!("sampled {:?} in {:?}", groups[index], started.elapsed());
        }
        let next = self.lay_over(frames, &window, &inputs, &samples, held, done)?;
        Ok((people.len(), next))
    }

    /// What the model sees of `frames`: the window's pictures and the
    /// photo, and each group of people's masks, encoded.
    fn encode(
        &self,
        frames: &[Frame],
        groups: &[Vec<Track>],
        window: &Window,
    ) -> Result<Inputs, Error> {
        let started = Instant::now();
        let device = &self.device;
        let (width, height) = window.geometry.size;
        let bytes = window.latent_bytes();
        let mut encoder =
            Encoder::new(device, &self.weights.vae, width as usize, height as usize)?;
        let condition = DeviceMemory::new(device, 2 * bytes)?;
        let video = self.video(frames, window)?;
        encoder.encode(&video, window.length, &condition.slice(0..bytes))?;
        drop(video);
        let frame = bytes / window.latents.frames;
        let reference = DeviceMemory::new(device, 2 * frame)?;
        lens_cuda::zero(device, &reference)?;
        let photo = self.photo_frame(&window.geometry)?;
        encoder.encode(&photo, 1, &reference.slice(0..frame))?;
        let mut masks = Vec::with_capacity(groups.len());
        for group in groups {
            let (mask, outlines) = self.mask(frames, group, window)?;
            let latent = DeviceMemory::new(device, bytes)?;
            encoder.encode(&mask, window.length, &latent)?;
            masks.push((latent, outlines));
        }
        log::debug!(
            "encoded {} pictures and {} masks in {:?}",
            window.length,
            groups.len(),
            started.elapsed()
        );
        Ok(Inputs {
            condition,
            reference,
            masks,
        })
    }

    /// The latent the transformer samples for the window's group `index`,
    /// whose masks' latent is `mask`.
    fn sample(
        &mut self,
        window: &Window,
        inputs: &Inputs,
        mask: &DeviceMemory,
        index: usize,
    ) -> Result<Vec<f32>, Error> {
        let device = &self.device;
        if self
            .transformer
            .as_ref()
            .is_none_or(|transformer| transformer.latents() != window.latents)
        {
            self.transformer = None;
            self.transformer = Some(Transformer::new(
                device,
                &self.weights.transformer,
                window.latents,
            )?);
        }
        let transformer = self.transformer.as_mut().expect("just built");
        let bytes = window.latent_bytes();
        let whole = Rows {
            offset: 0,
            pitch: bytes,
        };
        copy_rows(
            device,
            (mask, whole),
            (&inputs.condition.slice(bytes..2 * bytes), whole),
            bytes,
            1,
        )?;
        transformer.set_condition(&inputs.condition)?;
        transformer.set_reference(&inputs.reference)?;
        transformer.set_text(&self.weights.text)?;
        let seed = self.settings.seed ^ (self.windows << 16) ^ index as u64;
        let settings = &self.settings;
        let mut sampler = Sampler::new(settings.steps, settings.shift);
        let mut sample = noise(seed, bytes / size_of::<f32>());
        let mut velocity = vec![0.0_f32; 2 * sample.len()];
        while let Some(timestep) = sampler.timestep() {
            transformer.predict(timestep as f64, &sample, &mut velocity)?;
            let (with, without) = velocity.split_at(sample.len());
            let guided: Vec<f32> = with
                .iter()
                .zip(without)
                .map(|(c, u)| c + settings.guidance * (c - u))
                .collect();
            sampler.step(&guided, &mut sample);
        }
        Ok(sample)
    }

    /// Lays the frames the model made of `samples` over the pictures of
    /// `frames`, through each group's feathered outlines: faded in over the
    /// first pictures, as `held`, what the window before made of them, fades
    /// out; and held back from `done` on, for the next window to fade out:
    /// those layers.
    fn lay_over(
        &self,
        frames: &mut [Frame],
        window: &Window,
        inputs: &Inputs,
        samples: &[Vec<f32>],
        held: &[Vec<Layer>],
        done: usize,
    ) -> Result<Vec<Vec<Layer>>, Error> {
        let device = &self.device;
        let incoming: Vec<Vec<&[f32]>> = (0..held.len())
            .map(|index| {
                inputs
                    .masks
                    .iter()
                    .filter_map(|(_, outlines)| outlines[index].as_deref())
                    .collect()
            })
            .collect();
        self.fade(frames, held, &incoming)?;
        let (width, height) = window.geometry.size;
        let mut decoder =
            Decoder::new(device, &self.weights.vae, width as usize, height as usize)?;
        let plane = width as usize * height as usize * size_of::<f32>();
        let decoded = DeviceMemory::new(device, 3 * window.length * plane)?;
        let tensor = DeviceMemory::new(device, 3 * plane)?;
        let latent = DeviceMemory::new(device, window.latent_bytes())?;
        let overlay = Overlay {
            map: window.geometry.source_to_model(),
            size: window.geometry.size,
            normalize: Normalize::uniform(127.5, 127.5),
            colors: Colorimetry::assumed(window.geometry.source.1),
        };
        let mut next: Vec<Vec<Layer>> =
            (done..frames.len()).map(|_| Vec::new()).collect();
        for (sample, (_, outlines)) in samples.iter().zip(&inputs.masks) {
            lens_cuda::write(device, &latent, sample)?;
            decoder.decode(&latent, window.latents.frames, &decoded)?;
            for (index, frame) in frames.iter_mut().enumerate() {
                let Some(weights) = &outlines[index] else {
                    continue;
                };
                let from = Rows {
                    offset: index * plane,
                    pitch: window.length * plane,
                };
                let to = Rows {
                    offset: 0,
                    pitch: plane,
                };
                if index >= done {
                    let kept = DeviceMemory::new(device, 3 * plane)?;
                    copy_rows(device, (&decoded, from), (&kept, to), plane, 3)?;
                    next[index - done].push(Layer {
                        frame: kept,
                        alpha: weights.clone(),
                        overlay,
                    });
                    continue;
                }
                copy_rows(device, (&decoded, from), (&tensor, to), plane, 3)?;
                let alpha = match index < held.len() {
                    true => {
                        let t = fade_in(index, held.len());
                        weights.iter().map(|weight| t * weight).collect()
                    }
                    false => weights.clone(),
                };
                self.lay(frame, &tensor, &alpha, &overlay)?;
            }
        }
        Ok(next)
    }

    /// Fades out what the window before made of the first pictures of
    /// `frames`, `held`, as `incoming`, the outlines this window lays over
    /// each of them, fades in: laid first, it takes a weight such that this
    /// window's layer, laid after at its own share of the fade, leaves each
    /// pixel the two windows' blend.
    fn fade(
        &self,
        frames: &mut [Frame],
        held: &[Vec<Layer>],
        incoming: &[Vec<&[f32]>],
    ) -> Result<(), Error> {
        for (index, (frame, layers)) in frames.iter_mut().zip(held).enumerate() {
            let t = fade_in(index, held.len());
            for layer in layers {
                let alpha: Vec<f32> = layer
                    .alpha
                    .iter()
                    .enumerate()
                    .map(|(at, weight)| {
                        let after = incoming
                            .get(index)
                            .into_iter()
                            .flatten()
                            .map(|outline| t * outline[at])
                            .fold(0.0_f32, f32::max);
                        fade_out(*weight, t, after)
                    })
                    .collect();
                self.lay(frame, &layer.frame, &alpha, &layer.overlay)?;
            }
        }
        Ok(())
    }

    /// Lays `tensor` over `frame`'s picture through `alpha`, as `overlay`
    /// says.
    fn lay(
        &self,
        frame: &mut Frame,
        tensor: &DeviceMemory,
        alpha: &[f32],
        overlay: &Overlay,
    ) -> Result<(), Error> {
        let device = &self.device;
        let weights = DeviceMemory::new(device, size_of_val(alpha))?;
        lens_cuda::write(device, &weights, alpha)?;
        let mut blank = device.blank(frame.picture.format)?;
        blank.copy_from(device, &frame.picture.buffer)?;
        composite(device, &mut blank, tensor, &weights, overlay)?;
        frame.picture.buffer = blank.finish(device)?;
        Ok(())
    }

    /// The people to swap in `frames`: those seen in a tenth of them at
    /// least, their faces large enough, all or the one whose faces cover
    /// the most.
    fn people(&self, frames: &[Frame]) -> Vec<Track> {
        struct Seen {
            track: Track,
            area: f32,
            heights: Vec<f32>,
            median: f32,
        }
        let mut seen: Vec<Seen> = Vec::new();
        for marked in frames.iter().flat_map(|frame| &frame.faces) {
            let height = marked.face.bbox[3] - marked.face.bbox[1];
            match seen.iter_mut().find(|seen| seen.track == marked.track) {
                Some(seen) => {
                    seen.area += marked.face.area();
                    seen.heights.push(height);
                }
                None => seen.push(Seen {
                    track: marked.track,
                    area: marked.face.area(),
                    heights: vec![height],
                    median: 0.0,
                }),
            }
        }
        seen.retain_mut(|seen| {
            seen.heights.sort_by(f32::total_cmp);
            seen.median = seen.heights[seen.heights.len() / 2];
            seen.heights.len() * 10 >= frames.len()
        });
        let picture = frames[0].picture.format.height as f32;
        let largest = seen.iter().map(|seen| seen.median).fold(0.0, f32::max);
        seen.retain(|seen| {
            seen.median >= self.settings.smallest * picture
                && seen.median >= self.settings.foreground * largest
        });
        match self.settings.faces {
            Faces::Largest => seen
                .iter()
                .max_by(|a, b| a.area.total_cmp(&b.area))
                .map(|seen| vec![seen.track])
                .unwrap_or_default(),
            _ => {
                let mut people: Vec<Track> = seen.iter().map(|seen| seen.track).collect();
                people.sort();
                people
            }
        }
    }

    /// The window's pictures as the model's frames, `[3, length, height,
    /// width]` in [-1, 1], the last repeated to make up its length.
    fn video(&self, frames: &[Frame], window: &Window) -> Result<DeviceMemory, Error> {
        let (geometry, length) = (&window.geometry, window.length);
        let device = &self.device;
        let (width, height) = geometry.size;
        let plane = width as usize * height as usize * size_of::<f32>();
        let video = DeviceMemory::new(device, 3 * length * plane)?;
        let tensor = DeviceMemory::new(device, 3 * plane)?;
        let sampling = Warp {
            map: geometry.model_to_source(),
            size: geometry.size,
            extent: geometry.size,
            border: Border::Edge,
            filter: Filter::Area,
            normalize: Normalize::uniform(127.5, 127.5),
            colors: Colorimetry::assumed(geometry.source.1),
        };
        for index in 0..length {
            let frame = &frames[index.min(frames.len() - 1)];
            warp(device, &frame.picture.buffer, &sampling, &tensor)?;
            copy_rows(
                device,
                (
                    &tensor,
                    Rows {
                        offset: 0,
                        pitch: plane,
                    },
                ),
                (
                    &video,
                    Rows {
                        offset: index * plane,
                        pitch: length * plane,
                    },
                ),
                plane,
                3,
            )?;
        }
        Ok(video)
    }

    /// The photo as a frame of the model's, `[3, 1, height, width]` in [-1,
    /// 1]: fitted into the scaled picture on white, then cropped as the
    /// pictures are.
    fn photo_frame(&self, geometry: &Geometry) -> Result<DeviceMemory, Error> {
        let (resized_width, resized_height) = geometry.resized;
        let fit = (f64::from(resized_width) / f64::from(self.photo.width()))
            .min(f64::from(resized_height) / f64::from(self.photo.height()));
        let fitted = resize(
            &self.photo,
            ((f64::from(self.photo.width()) * fit) as u32).max(1),
            ((f64::from(self.photo.height()) * fit) as u32).max(1),
            FilterType::Lanczos3,
        );
        let mut canvas =
            RgbImage::from_pixel(resized_width, resized_height, Rgb([255; 3]));
        overlay(
            &mut canvas,
            &fitted,
            i64::from((resized_width - fitted.width()) / 2),
            i64::from((resized_height - fitted.height()) / 2),
        );
        let (width, height) = geometry.size;
        let (left, top) = geometry.crop;
        let plane = width as usize * height as usize;
        let mut tensor = vec![0.0_f32; 3 * plane];
        for y in 0..height {
            for x in 0..width {
                let pixel = canvas.get_pixel(x + left, y + top);
                for (channel, value) in pixel.0.iter().enumerate() {
                    tensor[channel * plane + (y * width + x) as usize] =
                        (f32::from(*value) - 127.5) / 127.5;
                }
            }
        }
        let memory = DeviceMemory::new(&self.device, tensor.len() * size_of::<f32>())?;
        lens_cuda::write(&self.device, &memory, &tensor)?;
        Ok(memory)
    }

    /// `people`'s masks through the window, `[3, length, height, width]` in
    /// [0, 1], as DreamID-V draws a face's, each picture's the union of the
    /// people's in it; and their feathered outlines in each picture, to lay
    /// the model's frames over the pictures by.
    fn mask(
        &self,
        frames: &[Frame],
        people: &[Track],
        window: &Window,
    ) -> Result<(DeviceMemory, Outlines), Error> {
        let (geometry, length) = (&window.geometry, window.length);
        let device = &self.device;
        let (width, height) = (geometry.size.0 as usize, geometry.size.1 as usize);
        let plane = width * height * size_of::<f32>();
        let masks = DeviceMemory::new(device, 3 * length * plane)?;
        lens_cuda::zero(device, &masks)?;
        let to_model = geometry.source_to_model();
        let radius = (GROWTH * geometry.scale()) as f32;
        let mut alphas = Vec::with_capacity(frames.len());
        for index in 0..length {
            let at = index.min(frames.len() - 1);
            let outlines: Vec<Vec<(f32, f32)>> = people
                .iter()
                .filter_map(|person| landmarks_near(frames, *person, at))
                .map(|landmarks| {
                    let points: Vec<(f32, f32)> = landmarks
                        .points()
                        .iter()
                        .map(|&(x, y)| {
                            let (x, y) = to_model.apply((f64::from(x), f64::from(y)));
                            (x as f32, y as f32)
                        })
                        .collect();
                    grow(&hull(&points), radius)
                })
                .collect();
            let union = |feather: f32| {
                outlines
                    .iter()
                    .map(|outline| coverage(outline, (width, height), feather))
                    .reduce(|mut union, plane| {
                        for (union, value) in union.iter_mut().zip(plane) {
                            *union = union.max(value);
                        }
                        union
                    })
            };
            let alpha = union(1.0).zip(union((2.0 * radius).max(2.0)));
            if let Some((mask, _)) = &alpha {
                for channel in 0..3 {
                    let offset = (channel * length + index) * plane;
                    lens_cuda::write(device, &masks.slice(offset..offset + plane), mask)?;
                }
            }
            if index < frames.len() {
                alphas.push(alpha.map(|(_, feathered)| feathered));
            }
        }
        Ok((masks, alphas))
    }
}

/// A person's feathered outline in each picture of a window, on the model's
/// grid, or `None` where they are not.
type Outlines = Vec<Option<Vec<f32>>>;

/// How far into the fade from one window to the next picture `index` of the
/// `shared` pictures is: from just past 0 at the first to just short of 1
/// at the last.
fn fade_in(index: usize, shared: usize) -> f32 {
    (index + 1) as f32 / (shared + 1) as f32
}

/// The weight to lay the window before's layer at, whose own weight is
/// `weight`, `t` of the way through the fade, under the next window's
/// layer, laid after it at `after`: so that the two leave a pixel `1 - t`
/// of `weight` of the first and `after` of the second, as far as the pixel
/// can take both.
fn fade_out(weight: f32, t: f32, after: f32) -> f32 {
    if after >= 1.0 {
        return 0.0;
    }
    ((1.0 - t) * weight / (1.0 - after)).clamp(0.0, 1.0)
}

/// `person`'s landmarks in picture `at` of `frames`, or in the nearest
/// picture that has them, if within [`HOLD`].
fn landmarks_near(frames: &[Frame], person: Track, at: usize) -> Option<&Landmarks> {
    let find = |index: usize| {
        frames
            .get(index)?
            .faces
            .iter()
            .find(|marked| marked.track == person)
    };
    (0..=HOLD)
        .flat_map(|distance| [at.checked_sub(distance), at.checked_add(distance)])
        .flatten()
        .find_map(find)
        .map(|marked| &marked.landmarks)
}

/// `count` values of standard normal noise from `seed`: SplitMix64's
/// uniform numbers, by Box and Muller's transform.
fn noise(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    let mut uniform = move || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // In (0, 1]: 53 bits, never zero.
        ((z >> 11) + 1) as f64 / (1_u64 << 53) as f64
    };
    let mut values = Vec::with_capacity(count + 1);
    while values.len() < count {
        let (radius, angle) = (
            (-2.0 * uniform().ln()).sqrt(),
            std::f64::consts::TAU * uniform(),
        );
        values.push((radius * angle.cos()) as f32);
        values.push((radius * angle.sin()) as f32);
    }
    values.truncate(count);
    values
}

/// A window's shape: its pictures made up to 1 + 4k, where they come
/// from in the source's, and its latents.
struct Window {
    length: usize,
    geometry: Geometry,
    latents: Latents,
}

impl Window {
    /// A window of `count` pictures `width` by `height`, for frames of at
    /// most `area` pixels.
    fn new(count: usize, width: u32, height: u32, area: u32) -> Result<Self, Error> {
        let length = 1 + vae::STRIDE * (count - 1).div_ceil(vae::STRIDE);
        let geometry = Geometry::new(width, height, area)?;
        let (width, height) = geometry.size;
        Ok(Self {
            length,
            geometry,
            latents: Latents {
                frames: 1 + (length - 1) / vae::STRIDE,
                height: height as usize / vae::SCALE,
                width: width as usize / vae::SCALE,
            },
        })
    }

    /// The bytes of a latent of the window, `[16, frames, height, width]`.
    fn latent_bytes(&self) -> usize {
        let Latents {
            frames,
            height,
            width,
        } = self.latents;
        vae::CHANNELS * frames * height * width * size_of::<f32>()
    }
}

/// What the model sees of a window, encoded: the window's latents, then
/// room for a mask's, `[32, frames, height, width]`; the photo's and none,
/// `[2, 16, height, width]`; and each group of people's masks' latents, with
/// their outlines in each picture.
struct Inputs {
    condition: DeviceMemory,
    reference: DeviceMemory,
    masks: Vec<(DeviceMemory, Outlines)>,
}

/// Where the model's frames come from in a source picture: scaled down to
/// fit an area, then cropped to multiples of 16 about the center, as
/// DreamID-V's resize and crop take them.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Geometry {
    source: (u32, u32),
    resized: (u32, u32),
    size: (u32, u32),
    crop: (u32, u32),
}

impl Geometry {
    /// For source pictures `width` by `height`, and frames of at most `area`
    /// pixels.
    fn new(width: u32, height: u32, area: u32) -> Result<Self, Error> {
        let multiple = (vae::SCALE * 2) as u32;
        let scale = (f64::from(area) / (f64::from(width) * f64::from(height)))
            .sqrt()
            .min(1.0);
        // Rounded half to even, as Python rounds.
        let resized = (
            (f64::from(width) * scale).round_ties_even() as u32,
            (f64::from(height) * scale).round_ties_even() as u32,
        );
        let size = (
            resized.0 / multiple * multiple,
            resized.1 / multiple * multiple,
        );
        if size.0 == 0 || size.1 == 0 {
            return Err(Error::Shape(format!(
                "pictures of {width}x{height}, too small to swap"
            )));
        }
        let crop = |resized: u32, size: u32| {
            (f64::from(resized - size) / 2.0).round_ties_even() as u32
        };
        Ok(Self {
            source: (width, height),
            resized,
            size,
            crop: (crop(resized.0, size.0), crop(resized.1, size.1)),
        })
    }

    /// The source's pixels per model pixel, inverted: how much smaller the
    /// model's frames are.
    fn scale(&self) -> f64 {
        f64::from(self.resized.0) / f64::from(self.source.0)
    }

    /// From the model's pixels to the source's, pixel centers aligned.
    fn model_to_source(&self) -> Affine {
        let sx = f64::from(self.source.0) / f64::from(self.resized.0);
        let sy = f64::from(self.source.1) / f64::from(self.resized.1);
        Affine([
            sx,
            0.0,
            (f64::from(self.crop.0) + 0.5) * sx - 0.5,
            0.0,
            sy,
            (f64::from(self.crop.1) + 0.5) * sy - 0.5,
        ])
    }

    /// From the source's pixels to the model's.
    fn source_to_model(&self) -> Affine {
        self.model_to_source()
            .invert()
            .expect("a resize has an inverse")
    }
}

impl Stage for DreamSwap {
    type In = Detected;
    type Out = Picture<Cuda>;

    fn push(&mut self, detected: Detected, out: &mut impl Emit<Picture<Cuda>>) {
        let tracks = self.tracker.follow(&detected.faces);
        let mut faces = Vec::with_capacity(tracks.len());
        for (track, face) in tracks.into_iter().zip(detected.faces) {
            match self
                .landmarker
                .mark(&self.device, &detected.picture.buffer, &face)
            {
                Ok(landmarks) => faces.push(Marked {
                    track,
                    face,
                    landmarks,
                }),
                Err(error) => log::warn!("a face left unmarked: {error}"),
            }
        }
        self.pending.push(Frame {
            picture: detected.picture,
            faces,
        });
        if self.pending.len() >= self.settings.window {
            self.swap_pending(out, false);
        }
    }

    fn flush(&mut self, out: &mut impl Emit<Picture<Cuda>>) {
        if self.pending.is_empty() {
            return;
        }
        if self.pending.len() > self.held.len() {
            self.swap_pending(out, true);
            return;
        }
        // Only pictures the last window shared, which no window follows:
        // what it made of them, whole.
        let held = std::mem::take(&mut self.held);
        for (mut frame, layers) in std::mem::take(&mut self.pending).into_iter().zip(held)
        {
            let laid = layers.iter().try_for_each(|layer| {
                self.lay(&mut frame, &layer.frame, &layer.alpha, &layer.overlay)
            });
            match laid {
                Ok(()) => out.emit(frame.picture),
                Err(error) => {
                    log::error!("dropping a picture whose faces did not swap: {error}")
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_fit_the_area_and_divide_by_16_as_dreamid_v_crops_them() {
        let hd = Geometry::new(1920, 1080, Settings::AREA_720P).expect("1080p");
        assert_eq!(
            (hd.resized, hd.size, hd.crop),
            ((1280, 720), (1280, 720), (0, 0))
        );
        let same = Geometry::new(1280, 720, Settings::AREA_720P).expect("720p");
        assert_eq!(same.model_to_source(), Affine::IDENTITY);
        let small = Geometry::new(1280, 720, Settings::AREA_480P).expect("480p");
        assert_eq!(
            (small.resized, small.size, small.crop),
            ((843, 474), (832, 464), (6, 5))
        );
        let tiny = Geometry::new(640, 360, Settings::AREA_720P).expect("never scaled up");
        assert_eq!(tiny.size, (640, 352));
        assert!(Geometry::new(12, 12, Settings::AREA_720P).is_err());
        // A model pixel's center lands on the source's pixels it stands for.
        let (x, y) = hd.model_to_source().apply((0.0, 0.0));
        assert!((x - 0.25).abs() < 1e-9 && (y - 0.25).abs() < 1e-9);
        let (x, y) = hd
            .source_to_model()
            .apply(hd.model_to_source().apply((100.0, 50.0)));
        assert!((x - 100.0).abs() < 1e-9 && (y - 50.0).abs() < 1e-9);
    }

    #[test]
    fn a_fade_leaves_each_window_its_share() {
        for weight in [0.0, 0.3, 1.0] {
            for incoming in [0.0, 0.5, 1.0] {
                for index in 0..8 {
                    let t = fade_in(index, 8);
                    let after = t * incoming;
                    let first = fade_out(weight, t, after);
                    // Laid in turn over a picture: what remains of each.
                    let (kept, second) = ((1.0 - first) * (1.0 - after), after);
                    let shown = first * (1.0 - after);
                    let wanted = ((1.0 - t) * weight).min(1.0 - after);
                    assert!((shown - wanted).abs() < 1e-6, "{weight}, {incoming}, {t}");
                    assert!((kept + shown + second - 1.0).abs() < 1e-6);
                }
            }
        }
        assert!((0..8).map(|index| fade_in(index, 8)).is_sorted());
        assert!(fade_in(0, 8) > 0.0 && fade_in(7, 8) < 1.0);
    }

    #[test]
    fn noise_is_standard_normal_and_follows_its_seed() {
        let values = noise(7, 100_001);
        assert_eq!(values.len(), 100_001);
        let mean =
            values.iter().map(|v| f64::from(*v)).sum::<f64>() / values.len() as f64;
        let variance = values
            .iter()
            .map(|v| (f64::from(*v) - mean).powi(2))
            .sum::<f64>()
            / values.len() as f64;
        assert!(
            mean.abs() < 0.01 && (variance - 1.0).abs() < 0.02,
            "{mean}, {variance}"
        );
        assert_eq!(noise(7, 10), values[..10]);
        assert_ne!(noise(8, 10), values[..10]);
    }
}
