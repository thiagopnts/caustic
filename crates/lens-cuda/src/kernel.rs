//! CUDA C, compiled at run time with NVRTC for the device it runs on.

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use crate::Error;
use crate::device::{Context, Device};
use crate::sys::cuda::{CUfunction, CUmodule};
use crate::sys::nvrtc::{NVRTC_SUCCESS, Nvrtc, nvrtcProgram, nvrtcResult};

/// CUDA C kernels, compiled for their device when the module is built, and
/// loaded on it.
///
/// They compile to the device's own architecture, so the code runs natively,
/// with nothing left to just-in-time compile. NVRTC comes with the CUDA
/// toolkit (`libnvrtc.so.13`), not the driver, and loads when the first module
/// compiles. [`Device::module`] keeps a module for the device's life, so the
/// stages that share one compile it once.
///
/// Cloning shares the module.
#[derive(Clone)]
pub struct Module {
    loaded: Rc<Loaded>,
}

struct Loaded {
    context: Arc<Context>,
    handle: CUmodule,
    name: String,
}

impl Module {
    /// Compiles `source`, named `name` in NVRTC's messages, for `device`, and
    /// loads it there.
    ///
    /// # Errors
    ///
    /// NVRTC cannot be loaded; the source does not compile, with NVRTC's log;
    /// or the driver refuses the code.
    pub fn compile(device: &Device, name: &str, source: &str) -> Result<Self, Error> {
        let nvrtc = Nvrtc::get()?;
        let (major, minor) = device.compute_capability();
        let cubin = compile(nvrtc, name, source, &format!("sm_{major}{minor}"))?;
        let context = device.context().clone();
        let mut handle: CUmodule = ptr::null_mut();
        {
            let _bound = context.bind()?;
            // SAFETY: a CUBIN NVRTC just made for this device, which the
            // driver copies.
            context.check("cuModuleLoadData", unsafe {
                (context.driver.cuModuleLoadData)(&raw mut handle, cubin.as_ptr().cast())
            })?;
        }
        log::debug!(
            "compiled {name} for sm_{major}{minor}: {} bytes",
            cubin.len()
        );
        Ok(Self {
            loaded: Rc::new(Loaded {
                context,
                handle,
                name: name.to_owned(),
            }),
        })
    }

    /// The module's name.
    pub fn name(&self) -> &str {
        &self.loaded.name
    }

    /// The kernel `name`, which the source declares `extern "C"` so its name
    /// is not mangled.
    ///
    /// # Errors
    ///
    /// The module has no such kernel.
    pub fn function(&self, name: &str) -> Result<Function, Error> {
        let symbol = CString::new(name).map_err(|_| {
            Error::Unsupported(format!("a kernel name with a NUL: {name:?}"))
        })?;
        let context = &self.loaded.context;
        let _bound = context.bind()?;
        let mut handle: CUfunction = ptr::null_mut();
        // SAFETY: the driver writes the kernel's handle, which lives as long
        // as the module, and the function keeps the module.
        context.check("cuModuleGetFunction", unsafe {
            (context.driver.cuModuleGetFunction)(
                &raw mut handle,
                self.loaded.handle,
                symbol.as_ptr(),
            )
        })?;
        Ok(Function {
            module: self.loaded.clone(),
            handle,
        })
    }
}

impl std::fmt::Debug for Module {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Module")
            .field("name", &self.loaded.name)
            .finish_non_exhaustive()
    }
}

impl Drop for Loaded {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.bind() {
            // SAFETY: the module loaded here; no function of it is left,
            // since each holds the module.
            unsafe { (self.context.driver.cuModuleUnload)(self.handle) };
        }
    }
}

/// A kernel parameter, passed by value: a number, a device address, or an
/// array of them, as the kernel declares it.
///
/// # Safety
///
/// The type's bytes must be the parameter's in C, with no padding the kernel
/// reads, and no references.
pub unsafe trait Param {}

macro_rules! params {
    ($($ty:ty),+) => {
        $(
            // SAFETY: a plain number, as C has it.
            unsafe impl Param for $ty {}
        )+
    };
}

params!(u8, u16, i32, u32, i64, u64, f32, f64);

// SAFETY: an array of plain numbers has no padding.
unsafe impl<T: Param, const N: usize> Param for [T; N] {}

/// A kernel of a [`Module`], which it keeps loaded.
#[derive(Clone)]
pub struct Function {
    module: Rc<Loaded>,
    handle: CUfunction,
}

impl Function {
    /// Queues the kernel on `device`'s stream: a `grid` of blocks of `block`
    /// threads each.
    ///
    /// # Safety
    ///
    /// `params` must be the kernel's parameters, in number, order, and type,
    /// and the memory they address must hold what the kernel reads and
    /// writes, at the sizes it assumes, until the stream has run it.
    ///
    /// # Errors
    ///
    /// The driver refuses the launch, such as for too many threads a block.
    pub unsafe fn launch(
        &self,
        device: &Device,
        grid: [u32; 3],
        block: [u32; 3],
        params: &[&dyn Param],
    ) -> Result<(), Error> {
        let mut pointers: Vec<*mut c_void> = params
            .iter()
            .map(|param| {
                ptr::from_ref::<dyn Param>(*param)
                    .cast::<c_void>()
                    .cast_mut()
            })
            .collect();
        let context = device.context();
        let _bound = context.bind()?;
        // SAFETY: a kernel of a loaded module of this context, with the
        // parameters the caller vouches for, each pointed to for the call.
        context.check("cuLaunchKernel", unsafe {
            (context.driver.cuLaunchKernel)(
                self.handle,
                grid[0],
                grid[1],
                grid[2],
                block[0],
                block[1],
                block[2],
                0,
                device.stream(),
                pointers.as_mut_ptr(),
                ptr::null_mut(),
            )
        })
    }
}

impl std::fmt::Debug for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Function")
            .field("module", &self.module.name)
            .finish_non_exhaustive()
    }
}

/// The blocks of `block` threads that cover `width`×`height` threads.
pub fn grid(width: u32, height: u32, block: [u32; 3]) -> [u32; 3] {
    [
        width.div_ceil(block[0].max(1)),
        height.div_ceil(block[1].max(1)),
        1,
    ]
}

/// An NVRTC program, destroyed when dropped.
struct Program(&'static Nvrtc, nvrtcProgram);

impl Drop for Program {
    fn drop(&mut self) {
        // SAFETY: the program NVRTC created, which nothing uses after this.
        unsafe { (self.0.nvrtcDestroyProgram)(&raw mut self.1) };
    }
}

impl Program {
    /// What NVRTC said as it compiled.
    fn log(&self) -> String {
        let mut size = 0_usize;
        // SAFETY: NVRTC writes the log's size, then the log into a buffer of
        // that size.
        unsafe {
            if (self.0.nvrtcGetProgramLogSize)(self.1, &raw mut size) != NVRTC_SUCCESS
                || size == 0
            {
                return String::new();
            }
            let mut log = vec![0_u8; size];
            if (self.0.nvrtcGetProgramLog)(self.1, log.as_mut_ptr().cast())
                != NVRTC_SUCCESS
            {
                return String::new();
            }
            CStr::from_bytes_until_nul(&log)
                .map(|log| log.to_string_lossy().trim().to_owned())
                .unwrap_or_default()
        }
    }
}

/// Compiles `source` to a CUBIN for `arch`, such as `sm_120`.
fn compile(
    nvrtc: &'static Nvrtc,
    name: &str,
    source: &str,
    arch: &str,
) -> Result<Vec<u8>, Error> {
    let failed = |log: String| Error::Compile {
        module: name.to_owned(),
        log,
    };
    let source_c =
        CString::new(source).map_err(|_| failed("a NUL in the source".into()))?;
    let name_c = CString::new(name).map_err(|_| failed("a NUL in the name".into()))?;
    let check = |call: &str, result: nvrtcResult| {
        if result == NVRTC_SUCCESS {
            return Ok(());
        }
        // SAFETY: NVRTC's static string for a result it returned.
        let message = unsafe { CStr::from_ptr((nvrtc.nvrtcGetErrorString)(result)) };
        Err(failed(format!("{call}: {}", message.to_string_lossy())))
    };
    let mut handle: nvrtcProgram = ptr::null_mut();
    // SAFETY: NVRTC copies the source and name, and writes the program.
    check("nvrtcCreateProgram", unsafe {
        (nvrtc.nvrtcCreateProgram)(
            &raw mut handle,
            source_c.as_ptr(),
            name_c.as_ptr(),
            0,
            ptr::null(),
            ptr::null(),
        )
    })?;
    let program = Program(nvrtc, handle);
    let arch = CString::new(format!("--gpu-architecture={arch}"))
        .map_err(|_| failed("a NUL in the architecture".into()))?;
    let options: [*const c_char; 3] = [
        arch.as_ptr(),
        c"--std=c++17".as_ptr(),
        c"-default-device".as_ptr(),
    ];
    // SAFETY: the program above, and options that outlive the call.
    let compiled = unsafe {
        (nvrtc.nvrtcCompileProgram)(program.1, options.len() as c_int, options.as_ptr())
    };
    if compiled != NVRTC_SUCCESS {
        return Err(failed(program.log()));
    }
    let mut size = 0_usize;
    // SAFETY: NVRTC writes the CUBIN's size, then the CUBIN into a buffer of
    // that size.
    check("nvrtcGetCUBINSize", unsafe {
        (nvrtc.nvrtcGetCUBINSize)(program.1, &raw mut size)
    })?;
    let mut cubin = vec![0_u8; size];
    check("nvrtcGetCUBIN", unsafe {
        (nvrtc.nvrtcGetCUBIN)(program.1, cubin.as_mut_ptr().cast())
    })?;
    Ok(cubin)
}
