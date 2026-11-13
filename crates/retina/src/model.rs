//! ONNX models on a lens-cuda device, through ONNX Runtime.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use lens_cuda::{Device, DeviceBytes, DeviceMemory};
use ort::environment::Environment;
use ort::ep::{self, ArenaExtendStrategy, cuda::ConvAlgorithmSearch};
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::session::builder::SessionBuilder;
use ort::session::{IoBinding, RunOptions, Session};
use ort::value::{Tensor as OrtTensor, TensorElementType, TensorRefMut, ValueType};

use crate::graph::{Graph, WEIGHTS};
use crate::{Error, Precision};

/// ONNX Runtime, loaded once a process: the library `ORT_DYLIB_PATH` names,
/// or the system's `libonnxruntime.so.1`.
fn environment() -> Result<&'static Environment, Error> {
    static ENVIRONMENT: OnceLock<Result<Environment, String>> = OnceLock::new();
    ENVIRONMENT
        .get_or_init(|| {
            preload_cudnn();
            let path = std::env::var_os("ORT_DYLIB_PATH")
                .map_or_else(|| PathBuf::from("libonnxruntime.so.1"), PathBuf::from);
            ort::init_from(&path)
                .map_err(|error| format!("cannot load {}: {error}", path.display()))?
                .with_name("retina")
                .build()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map_err(|message| Error::Runtime(message.clone()))
}

/// Loads cuDNN into the process's global scope, for good.
///
/// Some builds of ONNX Runtime's CUDA backend, Arch's among them, call cuDNN
/// without naming it among their libraries, so it resolves only once the
/// process has it; elsewhere, this loads what the backend would.
fn preload_cudnn() {
    use libloading::os::unix::{Library, RTLD_GLOBAL, RTLD_NOW};
    // SAFETY: loading cuDNN runs its initializers, as ONNX Runtime's loading
    // it would.
    match unsafe { Library::open(Some("libcudnn.so.9"), RTLD_NOW | RTLD_GLOBAL) } {
        // Kept for the process's life, as the backend needs it.
        Ok(library) => std::mem::forget(library),
        Err(error) => log::debug!("cuDNN is not preloaded: {error}"),
    }
}

/// One of a model's inputs or outputs: `f32`s in device memory, which
/// kernels write and read where they are. ONNX Runtime allocated it for the
/// model, unless it was [placed](Placement).
pub struct Tensor {
    name: String,
    shape: Vec<i64>,
    value: Storage,
}

/// Where a tensor's values are.
enum Storage {
    /// In memory ONNX Runtime allocated for it.
    Own(OrtTensor<f32>),
    /// In memory placed for it, which it keeps. An input keeps the view of
    /// it that the binding refers to as well; an output's binding keeps its
    /// own.
    Placed {
        placement: Placement,
        view: Option<TensorRefMut<'static, f32>>,
    },
}

/// Device memory that an input or output of a built model lives in, rather
/// than memory of the model's own: memory models share, such as an output of
/// one that another reads, or memory an output shares with an input of the
/// same model, which each run then replaces, as a cache carried from one
/// stretch of a video to the next is.
///
/// An output may take an input's place only if the graph computes it after
/// every read of the input, as a value computed from that read is.
#[derive(Clone, Debug)]
pub struct Placement {
    memory: Arc<DeviceMemory>,
    offset: usize,
}

impl Placement {
    /// The bytes that CUDA's kernels take a tensor's start to be aligned to,
    /// as its allocations are.
    pub const ALIGNMENT: usize = 256;

    /// `memory` from byte `offset`, a multiple of [`ALIGNMENT`](Self::ALIGNMENT).
    pub fn new(memory: Arc<DeviceMemory>, offset: usize) -> Self {
        Self { memory, offset }
    }
}

impl Tensor {
    /// The model's name for it.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Its shape.
    pub fn shape(&self) -> &[i64] {
        &self.shape
    }

    /// How many values it holds.
    pub fn len(&self) -> usize {
        self.shape.iter().map(|dim| *dim as usize).product()
    }

    /// Whether it holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Tensor")
            .field("name", &self.name)
            .field("shape", &self.shape)
            .finish_non_exhaustive()
    }
}

// SAFETY: ONNX Runtime's allocation on the device, through its CUDA
// allocator, of the tensor's values, which the tensor owns, or placed memory
// that holds them, checked as it was placed, which the tensor keeps.
unsafe impl DeviceBytes for Tensor {
    fn device_ptr(&self) -> u64 {
        match &self.value {
            Storage::Own(value) => value.data_ptr() as u64,
            Storage::Placed { placement, .. } => {
                placement.memory.ptr() + placement.offset as u64
            }
        }
    }

    fn byte_len(&self) -> usize {
        self.len() * size_of::<f32>()
    }
}

/// An ONNX model on a lens-cuda device: an ONNX Runtime session on the CUDA
/// backend, in the device's primary context and on its stream, whose inputs
/// and outputs are [`Tensor`]s of fixed shapes in device memory, its own or
/// [placed](Placement), bound once.
///
/// Work queued on the device's stream before a run, such as the kernels that
/// write the inputs, happens first, and the run waits for the model, so its
/// outputs are ready when it returns.
pub struct Model {
    // Dropped in this order: what the binding holds before the tensors, the
    // tensors before the allocator they came from, and the session before
    // the device, whose stream it runs on.
    binding: IoBinding,
    inputs: Vec<Tensor>,
    outputs: Vec<Tensor>,
    _allocator: Allocator,
    session: Session,
    /// How each run ends: for a built model, by returning the memory it
    /// worked in.
    finish: Option<RunOptions>,
    path: PathBuf,
    precision: Precision,
    _device: Device,
}

impl Model {
    /// Loads the ONNX model at `path` onto `device`, with `dimensions` giving
    /// the sizes of those it leaves open, by the names it gives them, such as
    /// SCRFD's `?` for its input's height and width. ONNX Runtime then knows
    /// every shape as it optimizes the graph, and each input and output is
    /// allocated once, on the device.
    ///
    /// It runs in `precision`: as saved, or, mixed, with its convolutions and
    /// matrix products in half precision, the model rewritten in memory as
    /// it loads; see [`precision::mixed`](crate::precision::mixed).
    ///
    /// It runs once on zeros before it returns, so cuDNN's search for each
    /// convolution's fastest algorithm happens now rather than with the first
    /// picture. A node ONNX Runtime would run on the CPU is an error, rather
    /// than copies and waits off the stream.
    ///
    /// # Errors
    ///
    /// The model cannot be read, ONNX Runtime cannot be loaded or refuses the
    /// model, the model cannot be rewritten in mixed precision, a tensor is
    /// not `f32` or has a dimension `dimensions` leaves open, or the warm-up
    /// run fails.
    pub fn load(
        device: &Device,
        path: &Path,
        dimensions: &[(&str, i64)],
        precision: Precision,
    ) -> Result<Self, Error> {
        let mut builder = session_builder(device, dimensions, Memory::Kept)?;
        let session = match precision {
            Precision::Single => builder.commit_from_file(path)?,
            Precision::Mixed => {
                let model = std::fs::read(path).map_err(|source| Error::Read {
                    path: path.to_owned(),
                    source,
                })?;
                let mixed =
                    crate::precision::mixed(&model).map_err(|message| Error::Model {
                        path: path.to_owned(),
                        message,
                    })?;
                builder.commit_from_memory(&mixed)?
            }
        };
        Self::bind(
            device,
            session,
            path.to_owned(),
            dimensions,
            (precision, Memory::Kept),
            &[],
        )
    }

    /// The model of `graph` on `device`, called `name` in logs and errors. It
    /// runs as built, in the precision of its own operators, and like a
    /// loaded model, once on zeros before it returns.
    ///
    /// The inputs and outputs `placements` names live where it places them;
    /// the warm-up run zeroes those inputs and writes those outputs, as it
    /// does the model's own.
    ///
    /// Each run returns the device memory it worked in as it ends, rather
    /// than keeping it for the next, as networks built so are large, run
    /// seldom, and take turns at the device with others like them.
    ///
    /// # Errors
    ///
    /// ONNX Runtime refuses the model, a tensor is not `f32` or has an open
    /// dimension, a placement names no input or output, is misaligned, or
    /// does not hold its tensor, or the warm-up run fails.
    pub fn build(
        device: &Device,
        name: &str,
        graph: &Graph,
        placements: &[(&str, Placement)],
    ) -> Result<Self, Error> {
        let mut builder = session_builder(device, &[], Memory::Released)?;
        if !graph.weights().is_empty() {
            builder = builder.with_external_initializer_file_in_memory(
                WEIGHTS,
                Arc::from(graph.weights()),
            )?;
        }
        let session = builder.commit_from_memory(&graph.to_model())?;
        Self::bind(
            device,
            session,
            PathBuf::from(name),
            &[],
            (Precision::Single, Memory::Released),
            placements,
        )
    }

    /// Binds `session`'s inputs and outputs to tensors on `device`, in
    /// memory `placements` places or of their own, and runs it once on zeros.
    fn bind(
        device: &Device,
        mut session: Session,
        path: PathBuf,
        dimensions: &[(&str, i64)],
        (precision, memory_use): (Precision, Memory),
        placements: &[(&str, Placement)],
    ) -> Result<Self, Error> {
        let ordinal = i32::try_from(device.ordinal()).unwrap_or(0);
        let finish = match memory_use {
            Memory::Kept => None,
            Memory::Released => {
                let mut options = RunOptions::new()?;
                options.set(
                    "memory.enable_memory_arena_shrinkage",
                    format!("gpu:{ordinal}"),
                )?;
                Some(options)
            }
        };
        let memory = MemoryInfo::new(
            AllocationDevice::CUDA,
            ordinal,
            AllocatorType::Device,
            MemoryType::Default,
        )?;
        let allocator = Allocator::new(&session, memory.clone())?;
        let malformed = |message: String| Error::Model {
            path: path.clone(),
            message,
        };
        for (name, _) in placements {
            let named =
                |io: &[ort::value::Outlet]| io.iter().any(|io| io.name() == *name);
            if !named(session.inputs()) && !named(session.outputs()) {
                return Err(malformed(format!(
                    "a placement names {name:?}, which is no input or output"
                )));
            }
        }
        let tensor = |name: &str, dtype: &ValueType| -> Result<Tensor, Error> {
            let ValueType::Tensor {
                ty,
                shape,
                dimension_symbols,
            } = dtype
            else {
                return Err(malformed(format!("{name} is not a tensor")));
            };
            if *ty != TensorElementType::Float32 {
                return Err(malformed(format!("{name} holds {ty:?}, rather than f32")));
            }
            let shape = shape
                .iter()
                .zip(dimension_symbols.iter())
                .map(|(declared, symbol)| match *declared {
                    size if size > 0 => Ok(size),
                    _ => dimensions
                        .iter()
                        .find(|(known, _)| *known == symbol.as_str())
                        .map(|(_, size)| *size)
                        .ok_or_else(|| {
                            malformed(format!(
                                "{name} leaves dimension {symbol:?} open: give its size"
                            ))
                        }),
                })
                .collect::<Result<Vec<i64>, Error>>()?;
            let value = match placements.iter().find(|(placed, _)| *placed == name) {
                None => Storage::Own(OrtTensor::<f32>::new(&allocator, shape.clone())?),
                Some((_, placement)) => {
                    let bytes = shape.iter().product::<i64>() as usize * size_of::<f32>();
                    if placement.offset % Placement::ALIGNMENT != 0
                        || placement.offset + bytes > placement.memory.len()
                    {
                        return Err(malformed(format!(
                            "{name}'s {bytes} bytes do not fit from byte {} of {}, \
                             or start unaligned",
                            placement.offset,
                            placement.memory.len()
                        )));
                    }
                    Storage::Placed {
                        placement: placement.clone(),
                        view: None,
                    }
                }
            };
            Ok(Tensor {
                name: name.to_owned(),
                shape,
                value,
            })
        };
        let mut inputs = session
            .inputs()
            .iter()
            .map(|input| tensor(input.name(), input.dtype()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut outputs = session
            .outputs()
            .iter()
            .map(|output| tensor(output.name(), output.dtype()))
            .collect::<Result<Vec<_>, _>>()?;
        let mut binding = session.create_binding()?;
        for input in &mut inputs {
            match &mut input.value {
                Storage::Own(value) => binding.bind_input(input.name.as_str(), value)?,
                Storage::Placed { placement, view } => {
                    let view = view.insert(view_of(&memory, placement, &input.shape)?);
                    bind_in_place(&mut binding, &input.name, view)?;
                }
            }
        }
        for output in &mut outputs {
            match &mut output.value {
                Storage::Own(value) => {
                    binding.bind_output(output.name.as_str(), value)?
                }
                Storage::Placed { placement, .. } => binding.bind_output(
                    output.name.as_str(),
                    view_of(&memory, placement, &output.shape)?,
                )?,
            }
        }

        for input in &inputs {
            lens_cuda::zero(device, input)?;
        }
        let started = std::time::Instant::now();
        drop(run(&mut session, &binding, finish.as_ref())?);
        log::info!(
            "loaded {} in {precision:?} precision, warmed up in {:?}: inputs {:?}, outputs {:?}",
            path.display(),
            started.elapsed(),
            inputs
                .iter()
                .map(|tensor| (&tensor.name, &tensor.shape))
                .collect::<Vec<_>>(),
            outputs
                .iter()
                .map(|tensor| (&tensor.name, &tensor.shape))
                .collect::<Vec<_>>(),
        );
        Ok(Self {
            binding,
            inputs,
            outputs,
            _allocator: allocator,
            session,
            finish,
            path,
            precision,
            _device: device.clone(),
        })
    }

    /// The file the model came from, or the name a built model was given.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The arithmetic it runs in.
    pub fn precision(&self) -> Precision {
        self.precision
    }

    /// The input `name`.
    pub fn input(&self, name: &str) -> Option<&Tensor> {
        self.inputs.iter().find(|tensor| tensor.name == name)
    }

    /// The output `name`.
    pub fn output(&self, name: &str) -> Option<&Tensor> {
        self.outputs.iter().find(|tensor| tensor.name == name)
    }

    /// The model's inputs, in its order.
    pub fn inputs(&self) -> &[Tensor] {
        &self.inputs
    }

    /// The model's outputs, in its order.
    pub fn outputs(&self) -> &[Tensor] {
        &self.outputs
    }

    /// Runs the model on its inputs into its outputs, on the device's
    /// stream after the work queued there, and waits for it.
    ///
    /// # Errors
    ///
    /// ONNX Runtime fails the run.
    pub fn run(&mut self) -> Result<(), Error> {
        drop(run(&mut self.session, &self.binding, self.finish.as_ref())?);
        Ok(())
    }
}

/// What a model does with the device memory a run works in once it ends.
#[derive(Clone, Copy, Debug)]
enum Memory {
    /// Keeps it for the next run.
    Kept,
    /// Returns it to the device.
    Released,
}

fn run<'s>(
    session: &'s mut Session,
    binding: &'s IoBinding,
    finish: Option<&RunOptions>,
) -> Result<ort::session::SessionOutputs<'s>, Error> {
    Ok(match finish {
        None => session.run_binding(binding)?,
        Some(options) => session.run_binding_with_options(binding, options)?,
    })
}

/// ONNX Runtime's view of placed memory, described by `memory`, as a tensor
/// of `shape`.
fn view_of(
    memory: &MemoryInfo,
    placement: &Placement,
    shape: &[i64],
) -> Result<TensorRefMut<'static, f32>, Error> {
    let start = placement.memory.ptr() + placement.offset as u64;
    // SAFETY: device memory of the device's context that holds `shape`'s
    // values, as `bind` checked; the tensor placed there keeps it for longer
    // than the binding the view goes to lives.
    let view = unsafe {
        TensorRefMut::<f32>::from_raw(
            memory.clone(),
            start as *mut std::ffi::c_void,
            shape.into(),
        )?
    };
    Ok(view)
}

/// Binds the input `name` to `value` itself. `ort`'s own binding of a view
/// of memory it did not allocate binds a copy of the memory, taken as it
/// binds, which later writes to the memory would not reach.
fn bind_in_place(
    binding: &mut IoBinding,
    name: &str,
    value: &TensorRefMut<'static, f32>,
) -> Result<(), Error> {
    use ort::AsPointer;
    let name = std::ffi::CString::new(name)
        .map_err(|error| Error::Runtime(error.to_string()))?;
    let api = ort::api();
    // SAFETY: a binding of the session, and a value the model keeps for
    // longer than the binding, which it drops first.
    let status =
        unsafe { (api.BindInput)(binding.ptr_mut(), name.as_ptr(), value.ptr()) };
    if status.0.is_null() {
        return Ok(());
    }
    // SAFETY: the status ONNX Runtime returned, its message read before it is
    // released, once.
    let message = unsafe {
        let message = std::ffi::CStr::from_ptr((api.GetErrorMessage)(status.0))
            .to_string_lossy()
            .into_owned();
        (api.ReleaseStatus)(status.0);
        message
    };
    Err(Error::Runtime(message))
}

/// A session builder for the CUDA backend on `device`'s stream, with
/// `dimensions` giving the sizes of the dimensions a model leaves open, and
/// device memory as `memory_use` uses it.
fn session_builder(
    device: &Device,
    dimensions: &[(&str, i64)],
    memory_use: Memory,
) -> Result<SessionBuilder, Error> {
    let environment = environment()?;
    let ordinal = i32::try_from(device.ordinal()).unwrap_or(0);
    let cuda = ep::CUDA::default()
        .with_device_id(ordinal)
        // TF32's tensor cores make inswapper nearly four times faster
        // (22.5 ms to 6.0 ms a face on an RTX 5090) and leave the identities
        // it makes as they were, to the third decimal; PyTorch runs
        // convolutions so by default.
        .with_tf32(true)
        .with_conv_algorithm_search(ConvAlgorithmSearch::Exhaustive);
    // Memory returned after each run comes back as asked for, rather than
    // in doublings, much of which would sit unused.
    let cuda = match memory_use {
        Memory::Kept => cuda,
        Memory::Released => {
            cuda.with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested)
        }
    };
    // SAFETY: the device's stream, which outlives the session: the model
    // holds the device, and drops it after the session.
    let cuda = unsafe { cuda.with_compute_stream(device.raw_stream().cast()) };
    let mut builder = Session::builder(environment)?
        .with_execution_providers([cuda.build().error_on_failure()])?
        .with_config_entry("session.disable_cpu_ep_fallback", "1")?;
    for (name, size) in dimensions {
        builder = builder.with_dimension_override(name, *size)?;
    }
    Ok(builder)
}

impl std::fmt::Debug for Model {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Model")
            .field("path", &self.path)
            .field("precision", &self.precision)
            .field("inputs", &self.inputs)
            .field("outputs", &self.outputs)
            .finish_non_exhaustive()
    }
}
