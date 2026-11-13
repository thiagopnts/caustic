//! A CUDA device: its primary context, the stream its stages queue work
//! on, and pools of picture buffers.

use std::cell::RefCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::rc::Rc;
use std::sync::Arc;

use lumen::picture::PictureFormat;

use crate::Error;
use crate::kernel::Module;
use crate::memory::{Blank, Pool, Surface};
use crate::sys::cuda::{
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, CU_STREAM_NON_BLOCKING, CUDA_SUCCESS,
    CUcontext, CUdevice, CUresult, CUstream, Driver,
};

/// A CUDA device, ready for the stages that run on it: NVDEC's
/// [`Decoder`](crate::Decoder), NVENC's [`Encoder`](crate::Encoder), and the
/// copies between host and device memory, [`Upload`](crate::Upload) and
/// [`Download`](crate::Download).
///
/// It holds the device's primary context, which each call makes current for
/// itself, the stream its stages queue their work on, and pools of picture
/// buffers. It is not `Send`: open it, and build the stages that use it, on
/// the thread that runs them, as `lumen::stage::isolate_with` does. The
/// pictures they make are `Send`, and give their memory back from any thread.
///
/// Cloning it shares the device.
#[derive(Clone)]
pub struct Device {
    shared: Rc<Shared>,
}

struct Shared {
    context: Arc<Context>,
    stream: CUstream,
    ordinal: usize,
    name: String,
    capability: (u32, u32),
    pools: RefCell<Vec<Arc<Pool>>>,
    modules: RefCell<Vec<(&'static str, Module)>>,
}

impl Device {
    /// The CUDA device of `ordinal`, the first being 0.
    ///
    /// # Errors
    ///
    /// The NVIDIA driver cannot be loaded or fails, or there is no such
    /// device.
    pub fn open(ordinal: usize) -> Result<Self, Error> {
        let driver = Driver::get()?;
        // SAFETY: the driver's own functions, called as its headers declare,
        // with pointers to locals that outlive each call.
        unsafe {
            check(driver, "cuInit", (driver.cuInit)(0))?;
            let mut count: c_int = 0;
            check(
                driver,
                "cuDeviceGetCount",
                (driver.cuDeviceGetCount)(&raw mut count),
            )?;
            let count = usize::try_from(count).unwrap_or(0);
            let Some(index) = (ordinal < count)
                .then(|| c_int::try_from(ordinal).ok())
                .flatten()
            else {
                return Err(Error::NoDevice { ordinal, count });
            };
            let mut device: CUdevice = 0;
            check(
                driver,
                "cuDeviceGet",
                (driver.cuDeviceGet)(&raw mut device, index),
            )?;
            let mut name: [c_char; 256] = [0; 256];
            check(
                driver,
                "cuDeviceGetName",
                (driver.cuDeviceGetName)(name.as_mut_ptr(), 256, device),
            )?;
            let name = CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned();
            let mut capability = [0, 0];
            for (value, attribute) in capability.iter_mut().zip([
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            ]) {
                let mut read: c_int = 0;
                check(
                    driver,
                    "cuDeviceGetAttribute",
                    (driver.cuDeviceGetAttribute)(&raw mut read, attribute, device),
                )?;
                *value = u32::try_from(read).unwrap_or(0);
            }
            let mut handle: CUcontext = ptr::null_mut();
            check(
                driver,
                "cuDevicePrimaryCtxRetain",
                (driver.cuDevicePrimaryCtxRetain)(&raw mut handle, device),
            )?;
            let context = Arc::new(Context {
                driver,
                device,
                handle,
            });
            let mut stream: CUstream = ptr::null_mut();
            {
                let _bound = context.bind()?;
                context.check(
                    "cuStreamCreate",
                    (driver.cuStreamCreate)(&raw mut stream, CU_STREAM_NON_BLOCKING),
                )?;
            }
            log::debug!("opened CUDA device {ordinal}: {name}");
            Ok(Self {
                shared: Rc::new(Shared {
                    context,
                    stream,
                    ordinal,
                    name,
                    capability: (capability[0], capability[1]),
                    pools: RefCell::new(Vec::new()),
                    modules: RefCell::new(Vec::new()),
                }),
            })
        }
    }

    /// The device's ordinal.
    pub fn ordinal(&self) -> usize {
        self.shared.ordinal
    }

    /// The device's name, such as `NVIDIA GeForce RTX 5090`.
    pub fn name(&self) -> &str {
        &self.shared.name
    }

    /// The device's compute capability, its architecture's major and minor
    /// versions: `(12, 0)` for Blackwell's RTX 50 series.
    pub fn compute_capability(&self) -> (u32, u32) {
        self.shared.capability
    }

    /// The module `name`, compiled from `source` the first time it is asked
    /// for and kept for the device's life, so the stages that share it, in
    /// whatever crate, compile it once.
    ///
    /// # Errors
    ///
    /// As for [`Module::compile`].
    pub fn module(
        &self,
        name: &'static str,
        source: &'static str,
    ) -> Result<Module, Error> {
        if let Some((_, module)) = self
            .shared
            .modules
            .borrow()
            .iter()
            .find(|(known, _)| *known == name)
        {
            return Ok(module.clone());
        }
        let module = Module::compile(self, name, source)?;
        self.shared
            .modules
            .borrow_mut()
            .push((name, module.clone()));
        Ok(module)
    }

    /// A buffer for a picture of `format` that a stage writes itself, from the
    /// device's pool.
    ///
    /// # Errors
    ///
    /// Device memory does not hold `format`, or is exhausted.
    pub fn blank(&self, format: PictureFormat) -> Result<Blank, Error> {
        self.surface(format).map(Blank::new)
    }

    /// The device's primary `CUcontext`, for libraries that share the device
    /// with these stages, such as an inference runtime. It stays valid while
    /// the device or a picture from it lives.
    pub fn raw_context(&self) -> *mut c_void {
        self.shared.context.handle
    }

    /// The `CUstream` the device's stages queue their work on, so other work
    /// can be ordered with it.
    pub fn raw_stream(&self) -> *mut c_void {
        self.shared.stream
    }

    /// Waits until the work queued on the device's stream is done.
    ///
    /// # Errors
    ///
    /// The driver reports a failure, which may come from any earlier
    /// operation on the stream.
    pub fn synchronize(&self) -> Result<(), Error> {
        let context = &self.shared.context;
        let _bound = context.bind()?;
        // SAFETY: the stream belongs to this context, which is current.
        context.check("cuStreamSynchronize", unsafe {
            (context.driver.cuStreamSynchronize)(self.shared.stream)
        })
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.shared.context
    }

    pub(crate) fn stream(&self) -> CUstream {
        self.shared.stream
    }

    /// Makes the context current until the guard drops.
    pub(crate) fn bind(&self) -> Result<Bound<'_>, Error> {
        self.shared.context.bind()
    }

    /// A buffer for a picture of `format`, from its pool.
    pub(crate) fn surface(&self, format: PictureFormat) -> Result<Surface, Error> {
        let pool = {
            let mut pools = self.shared.pools.borrow_mut();
            match pools.iter().find(|pool| pool.format() == format) {
                Some(pool) => pool.clone(),
                None => {
                    let pool = Pool::new(self.shared.context.clone(), format)?;
                    pools.push(pool.clone());
                    pool
                }
            }
        };
        pool.take()
    }
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Device")
            .field("ordinal", &self.shared.ordinal)
            .field("name", &self.shared.name)
            .finish_non_exhaustive()
    }
}

impl Drop for Shared {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.bind() {
            // SAFETY: the stream belongs to this context, and nothing uses
            // it after this. Work still queued on it completes first.
            unsafe { (self.context.driver.cuStreamDestroy)(self.stream) };
        }
    }
}

/// A device's primary context, which buffers keep alive to free their memory
/// from whatever thread drops them.
pub(crate) struct Context {
    pub(crate) driver: &'static Driver,
    device: CUdevice,
    pub(crate) handle: CUcontext,
}

// SAFETY: a context may be used from any thread once it is current there,
// which every use makes it through `bind`.
unsafe impl Send for Context {}
// SAFETY: as above; the handle itself is never written.
unsafe impl Sync for Context {}

impl Context {
    /// Makes the context current on this thread until the guard drops.
    pub(crate) fn bind(&self) -> Result<Bound<'_>, Error> {
        // SAFETY: a retained primary context may be pushed on any thread.
        self.check("cuCtxPushCurrent", unsafe {
            (self.driver.cuCtxPushCurrent)(self.handle)
        })?;
        Ok(Bound(self))
    }

    pub(crate) fn check(&self, call: &'static str, code: CUresult) -> Result<(), Error> {
        check(self.driver, call, code)
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the context was retained once, when its device was opened.
        unsafe { (self.driver.cuDevicePrimaryCtxRelease)(self.device) };
    }
}

/// Keeps a context current on this thread while it lives.
pub(crate) struct Bound<'a>(&'a Context);

impl Drop for Bound<'_> {
    fn drop(&mut self) {
        let mut popped: CUcontext = ptr::null_mut();
        // SAFETY: pops what `bind` pushed on this thread.
        unsafe { (self.0.driver.cuCtxPopCurrent)(&raw mut popped) };
    }
}

/// A CUDA call's result, as an error unless it succeeded.
pub(crate) fn check(
    driver: &Driver,
    call: &'static str,
    code: CUresult,
) -> Result<(), Error> {
    if code == CUDA_SUCCESS {
        return Ok(());
    }
    let mut name: *const c_char = ptr::null();
    // SAFETY: the driver writes the address of a static string, or leaves
    // the pointer null for a code it does not know.
    unsafe { (driver.cuGetErrorName)(code, &raw mut name) };
    let name = if name.is_null() {
        "an unknown error".to_owned()
    } else {
        // SAFETY: a static, NUL-terminated string from the driver.
        unsafe { CStr::from_ptr(name) }
            .to_string_lossy()
            .into_owned()
    };
    Err(Error::Cuda { call, code, name })
}
