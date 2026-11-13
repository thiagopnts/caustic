//! Pictures in device memory, their pools, and the copies to and from
//! system memory.

use std::ffi::c_void;
use std::fmt;
use std::ptr;
use std::sync::{Arc, Mutex, PoisonError};

use bytes::Bytes;
use lumen::picture::{Host, HostBuffer, Memory, Picture, PictureFormat, PixelFormat};
use lumen::stage::{Emit, Stage};

use crate::Error;
use crate::device::{Context, Device};
use crate::sys::cuda::{
    CU_EVENT_DISABLE_TIMING, CU_MEMORYTYPE_DEVICE, CU_MEMORYTYPE_HOST, CUDA_MEMCPY2D,
    CUdeviceptr, CUevent, CUstream,
};

/// How many free buffers a pool keeps to reuse; it frees the rest.
const KEEP: usize = 16;

/// CUDA device memory.
#[derive(Debug)]
#[non_exhaustive]
pub enum Cuda {}

impl Memory for Cuda {
    type Buffer = CudaBuffer;
    const NAME: &'static str = "cuda";
}

/// A picture's pixels in device memory: one pitched allocation that holds
/// the luma plane's rows, then the interleaved chroma plane's, as NV12 and
/// P010 lay them out.
///
/// Cloning shares the pixels. The memory goes back to its device's pool
/// when the last clone drops, on whatever thread. The buffer carries the
/// event its producer recorded once the pixels were written, which work on
/// the device waits for on the GPU rather than the CPU.
#[derive(Clone)]
pub struct CudaBuffer {
    surface: Arc<Surface>,
}

impl CudaBuffer {
    pub(crate) fn new(surface: Surface) -> Self {
        Self {
            surface: Arc::new(surface),
        }
    }

    /// The device address of the first plane.
    pub fn device_ptr(&self) -> u64 {
        self.surface.ptr
    }

    /// Bytes from one row to the next, in every plane.
    pub fn pitch(&self) -> usize {
        self.surface.pitch
    }

    /// What the buffer holds.
    pub fn format(&self) -> PictureFormat {
        self.surface.pool.format
    }

    /// How far `plane` starts from the first, in bytes: 0 for luma, 1 for
    /// the interleaved chroma.
    pub fn plane_offset(&self, plane: usize) -> Option<usize> {
        let first_row = self.surface.pool.planes.get(plane)?.first_row;
        Some(first_row * self.surface.pitch)
    }

    /// The `CUevent` recorded once the pixels were written. Work queued on
    /// another stream waits for it with `cuStreamWaitEvent` before reading
    /// them.
    pub fn raw_ready_event(&self) -> *mut c_void {
        self.surface.ready
    }

    pub(crate) fn surface(&self) -> &Surface {
        &self.surface
    }
}

impl fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CudaBuffer")
            .field("device_ptr", &format_args!("{:#x}", self.surface.ptr))
            .field("pitch", &self.surface.pitch)
            .field("format", &self.surface.pool.format)
            .finish()
    }
}

/// Where a plane lies in a buffer.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plane {
    /// The row it starts at.
    pub first_row: usize,
    pub rows: usize,
    /// Bytes of picture per row.
    pub row_bytes: usize,
}

/// The planes of `format`, or why device memory does not hold it.
pub(crate) fn planes(format: PictureFormat) -> Result<[Plane; 2], Error> {
    let sample = match format.pixels {
        PixelFormat::Nv12 => 1,
        PixelFormat::P010 => 2,
        other => {
            return Err(Error::Unsupported(format!(
                "{other:?} pictures in device memory, which hold NV12 and P010"
            )));
        }
    };
    let width = usize::try_from(format.width).unwrap_or(usize::MAX);
    let height = usize::try_from(format.height).unwrap_or(usize::MAX);
    Ok([
        Plane {
            first_row: 0,
            rows: height,
            row_bytes: width * sample,
        },
        // Chroma comes in pairs, half as many rows as luma.
        Plane {
            first_row: height,
            rows: height.div_ceil(2),
            row_bytes: width.next_multiple_of(2) * sample,
        },
    ])
}

/// Where a copy reads.
#[derive(Clone, Copy)]
pub(crate) enum Src {
    Host(*const u8, usize),
    Device(CUdeviceptr, usize),
}

/// Where a copy writes.
#[derive(Clone, Copy)]
pub(crate) enum Dst {
    Host(*mut u8, usize),
    Device(CUdeviceptr, usize),
}

/// Queues a copy of `rows` rows of `row_bytes` on `stream`. The context
/// must be current.
pub(crate) fn copy(
    context: &Context,
    stream: CUstream,
    from: Src,
    to: Dst,
    row_bytes: usize,
    rows: usize,
) -> Result<(), Error> {
    let mut copy = CUDA_MEMCPY2D {
        WidthInBytes: row_bytes,
        Height: rows,
        ..CUDA_MEMCPY2D::default()
    };
    match from {
        Src::Host(address, pitch) => {
            copy.srcMemoryType = CU_MEMORYTYPE_HOST;
            copy.srcHost = address.cast();
            copy.srcPitch = pitch;
        }
        Src::Device(address, pitch) => {
            copy.srcMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.srcDevice = address;
            copy.srcPitch = pitch;
        }
    }
    match to {
        Dst::Host(address, pitch) => {
            copy.dstMemoryType = CU_MEMORYTYPE_HOST;
            copy.dstHost = address.cast();
            copy.dstPitch = pitch;
        }
        Dst::Device(address, pitch) => {
            copy.dstMemoryType = CU_MEMORYTYPE_DEVICE;
            copy.dstDevice = address;
            copy.dstPitch = pitch;
        }
    }
    // SAFETY: the caller hands addresses that hold `rows` rows of
    // `row_bytes` at their pitches, for as long as the copy reads or writes
    // them.
    context.check("cuMemcpy2DAsync", unsafe {
        (context.driver.cuMemcpy2DAsync)(&raw const copy, stream)
    })
}

/// A device allocation for one picture, and the event its producers record.
struct Slot {
    ptr: CUdeviceptr,
    pitch: usize,
    ready: CUevent,
}

// SAFETY: a device address and an event handle, used only with their
// context current.
unsafe impl Send for Slot {}

/// A buffer in use, which goes back to its pool when it drops.
pub(crate) struct Surface {
    pub(crate) ptr: CUdeviceptr,
    pub(crate) pitch: usize,
    pub(crate) ready: CUevent,
    pool: Arc<Pool>,
}

// SAFETY: as for `Slot`; the surface only reads its fields.
unsafe impl Send for Surface {}
// SAFETY: as above.
unsafe impl Sync for Surface {}

impl Surface {
    /// The address of `plane`'s first row.
    pub(crate) fn plane(&self, plane: Plane) -> CUdeviceptr {
        self.ptr + (plane.first_row * self.pitch) as CUdeviceptr
    }

    /// Records that the work queued on `stream` so far writes the pixels.
    /// The context must be current.
    pub(crate) fn written(
        &self,
        context: &Context,
        stream: CUstream,
    ) -> Result<(), Error> {
        // SAFETY: the event and the stream belong to this context.
        context.check("cuEventRecord", unsafe {
            (context.driver.cuEventRecord)(self.ready, stream)
        })
    }

    /// Has `stream` wait for the pixels before what is queued on it next.
    /// The context must be current.
    pub(crate) fn wait(&self, context: &Context, stream: CUstream) -> Result<(), Error> {
        // SAFETY: as above.
        context.check("cuStreamWaitEvent", unsafe {
            (context.driver.cuStreamWaitEvent)(stream, self.ready, 0)
        })
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        self.pool.give(Slot {
            ptr: self.ptr,
            pitch: self.pitch,
            ready: self.ready,
        });
    }
}

/// The buffers of one format on one device.
pub(crate) struct Pool {
    context: Arc<Context>,
    format: PictureFormat,
    planes: [Plane; 2],
    free: Mutex<Vec<Slot>>,
}

impl Pool {
    pub(crate) fn new(
        context: Arc<Context>,
        format: PictureFormat,
    ) -> Result<Arc<Self>, Error> {
        Ok(Arc::new(Self {
            context,
            format,
            planes: planes(format)?,
            free: Mutex::new(Vec::new()),
        }))
    }

    pub(crate) fn format(&self) -> PictureFormat {
        self.format
    }

    /// A free buffer, or a new one.
    pub(crate) fn take(self: &Arc<Self>) -> Result<Surface, Error> {
        let free = self
            .free
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop();
        let slot = match free {
            Some(slot) => slot,
            None => self.allocate()?,
        };
        Ok(Surface {
            ptr: slot.ptr,
            pitch: slot.pitch,
            ready: slot.ready,
            pool: self.clone(),
        })
    }

    fn allocate(&self) -> Result<Slot, Error> {
        let context = &self.context;
        let _bound = context.bind()?;
        let [luma, chroma] = self.planes;
        let width = luma.row_bytes.max(chroma.row_bytes).max(1);
        let rows = (chroma.first_row + chroma.rows).max(1);
        let (mut ptr, mut pitch): (CUdeviceptr, usize) = (0, 0);
        // SAFETY: the driver writes the allocation's address and pitch.
        context.check("cuMemAllocPitch", unsafe {
            (context.driver.cuMemAllocPitch)(
                &raw mut ptr,
                &raw mut pitch,
                width,
                rows,
                16,
            )
        })?;
        let mut ready: CUevent = ptr::null_mut();
        // SAFETY: the driver writes the new event's handle.
        let created = context.check("cuEventCreate", unsafe {
            (context.driver.cuEventCreate)(&raw mut ready, CU_EVENT_DISABLE_TIMING)
        });
        if let Err(error) = created {
            // SAFETY: the allocation above, which nothing else holds.
            unsafe { (context.driver.cuMemFree)(ptr) };
            return Err(error);
        }
        Ok(Slot { ptr, pitch, ready })
    }

    fn give(&self, slot: Slot) {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        if free.len() < KEEP {
            free.push(slot);
        } else {
            drop(free);
            self.release(slot);
        }
    }

    fn release(&self, slot: Slot) {
        if let Ok(_bound) = self.context.bind() {
            // SAFETY: the slot's own event and allocation, which no picture
            // holds any longer.
            unsafe {
                (self.context.driver.cuEventDestroy)(slot.ready);
                (self.context.driver.cuMemFree)(slot.ptr);
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        let free =
            std::mem::take(self.free.get_mut().unwrap_or_else(PoisonError::into_inner));
        for slot in free {
            self.release(slot);
        }
    }
}

/// A picture buffer only its owner holds, for a stage that writes a picture
/// of its own: kernels write it through its address, and
/// [`finish`](Self::finish) shares it, so nothing reads it before it is
/// written. It comes from [`Device::blank`].
pub struct Blank {
    surface: Surface,
}

impl Blank {
    pub(crate) fn new(surface: Surface) -> Self {
        Self { surface }
    }

    /// What the buffer holds.
    pub fn format(&self) -> PictureFormat {
        self.surface.pool.format
    }

    /// The device address of the first plane.
    pub fn device_ptr(&self) -> u64 {
        self.surface.ptr
    }

    /// Bytes from one row to the next, in every plane.
    pub fn pitch(&self) -> usize {
        self.surface.pitch
    }

    /// How far `plane` starts from the first, in bytes: 0 for luma, 1 for
    /// the interleaved chroma.
    pub fn plane_offset(&self, plane: usize) -> Option<usize> {
        let first_row = self.surface.pool.planes.get(plane)?.first_row;
        Some(first_row * self.surface.pitch)
    }

    /// Queues a copy of `picture`'s pixels into this buffer on `device`'s
    /// stream, after the work that wrote them, so a stage can change a copy
    /// of a picture.
    ///
    /// # Errors
    ///
    /// The picture is of another format, or the driver fails.
    pub fn copy_from(
        &mut self,
        device: &Device,
        picture: &CudaBuffer,
    ) -> Result<(), Error> {
        let format = self.format();
        if picture.format() != format {
            return Err(Error::Unsupported(format!(
                "copying a {:?} picture into a {format:?} one",
                picture.format()
            )));
        }
        let (context, stream) = (device.context(), device.stream());
        let _bound = context.bind()?;
        let source = picture.surface();
        source.wait(context, stream)?;
        for plane in planes(format)? {
            copy(
                context,
                stream,
                Src::Device(source.plane(plane), source.pitch),
                Dst::Device(self.surface.plane(plane), self.surface.pitch),
                plane.row_bytes,
                plane.rows,
            )?;
        }
        Ok(())
    }

    /// Records that the work queued on `device`'s stream so far writes the
    /// pixels, and shares the buffer.
    ///
    /// # Errors
    ///
    /// The driver fails.
    pub fn finish(self, device: &Device) -> Result<CudaBuffer, Error> {
        let context = device.context();
        let _bound = context.bind()?;
        self.surface.written(context, device.stream())?;
        Ok(CudaBuffer::new(self.surface))
    }
}

impl fmt::Debug for Blank {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Blank")
            .field("device_ptr", &format_args!("{:#x}", self.surface.ptr))
            .field("pitch", &self.surface.pitch)
            .field("format", &self.surface.pool.format)
            .finish()
    }
}

mod plain {
    pub trait Sealed {}
}

/// Numbers whose bytes are all they are: what [`DeviceMemory`] copies.
pub trait Plain: Copy + plain::Sealed {}

macro_rules! plain {
    ($($ty:ty),+) => {
        $(
            impl plain::Sealed for $ty {}
            impl Plain for $ty {}
        )+
    };
}

plain!(u8, u16, i32, u32, i64, u64, f32, f64);

/// Device memory kernels read and write: a [`DeviceMemory`], or another
/// library's buffer on the device, such as an inference runtime's tensor.
///
/// # Safety
///
/// [`device_ptr`](Self::device_ptr) must address
/// [`byte_len`](Self::byte_len) bytes of device memory in the device's
/// primary context, valid as long as the value lives.
pub unsafe trait DeviceBytes {
    /// The device address of the first byte.
    fn device_ptr(&self) -> u64;
    /// How many bytes there are.
    fn byte_len(&self) -> usize;
}

/// Copies `values` to the start of `memory`, on `device`'s stream after the
/// work queued there, and waits for the copy.
///
/// # Errors
///
/// The values do not fit, or the driver fails.
pub fn write<T: Plain>(
    device: &Device,
    memory: &impl DeviceBytes,
    values: &[T],
) -> Result<(), Error> {
    let bytes = fits(memory, size_of_val(values))?;
    let (context, stream) = (device.context(), device.stream());
    let _bound = context.bind()?;
    // SAFETY: `bytes` of the values to the start of the memory, which holds
    // them; the values outlive the wait below.
    context.check("cuMemcpyHtoDAsync", unsafe {
        (context.driver.cuMemcpyHtoDAsync)(
            memory.device_ptr(),
            values.as_ptr().cast(),
            bytes,
            stream,
        )
    })?;
    // SAFETY: the device's stream, of this context.
    context.check("cuStreamSynchronize", unsafe {
        (context.driver.cuStreamSynchronize)(stream)
    })
}

/// Copies the start of `memory` into `values`, on `device`'s stream after
/// the work queued there, and waits for the copy.
///
/// # Errors
///
/// The memory is shorter than the values, or the driver fails.
pub fn read<T: Plain>(
    device: &Device,
    memory: &impl DeviceBytes,
    values: &mut [T],
) -> Result<(), Error> {
    let bytes = fits(memory, size_of_val(values))?;
    let (context, stream) = (device.context(), device.stream());
    let _bound = context.bind()?;
    // SAFETY: `bytes` from the start of the memory into the values, whose
    // bytes may be any; they outlive the wait below.
    context.check("cuMemcpyDtoHAsync", unsafe {
        (context.driver.cuMemcpyDtoHAsync)(
            values.as_mut_ptr().cast(),
            memory.device_ptr(),
            bytes,
            stream,
        )
    })?;
    // SAFETY: as above.
    context.check("cuStreamSynchronize", unsafe {
        (context.driver.cuStreamSynchronize)(stream)
    })
}

/// Rows of bytes in device memory: where the first starts, in bytes, and the
/// bytes from one row's start to the next's.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Rows {
    /// The first row's start.
    pub offset: usize,
    /// The bytes from one row's start to the next's.
    pub pitch: usize,
}

/// Copies `rows` rows of `row_bytes` from `from`'s rows to `to`'s, on
/// `device`'s stream after the work queued there. It does not wait: the
/// work queued after it sees the copy, as a model run on the stream does.
///
/// A tensor's channels are such rows, which is how a stretch of frames goes
/// between a channels-first video and a model's input.
///
/// # Errors
///
/// A row reaches past either memory, or the driver fails.
pub fn copy_rows(
    device: &Device,
    from: (&impl DeviceBytes, Rows),
    to: (&impl DeviceBytes, Rows),
    row_bytes: usize,
    rows: usize,
) -> Result<(), Error> {
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    for (memory, at) in [(from.0.byte_len(), from.1), (to.0.byte_len(), to.1)] {
        let end = at.offset + (rows - 1) * at.pitch + row_bytes;
        if at.pitch < row_bytes || end > memory {
            return Err(Error::Unsupported(format!(
                "{rows} rows of {row_bytes} bytes, {} apart from {}, in {memory} bytes",
                at.pitch, at.offset
            )));
        }
    }
    let (context, stream) = (device.context(), device.stream());
    let _bound = context.bind()?;
    copy(
        context,
        stream,
        Src::Device(from.0.device_ptr() + from.1.offset as u64, from.1.pitch),
        Dst::Device(to.0.device_ptr() + to.1.offset as u64, to.1.pitch),
        row_bytes,
        rows,
    )
}

/// Sets every byte of `memory` to zero, on `device`'s stream after the work
/// queued there. Like [`copy_rows`], it does not wait.
///
/// # Errors
///
/// The driver fails.
pub fn zero(device: &Device, memory: &impl DeviceBytes) -> Result<(), Error> {
    let (context, stream) = (device.context(), device.stream());
    let _bound = context.bind()?;
    // SAFETY: the memory's own bytes.
    context.check("cuMemsetD8Async", unsafe {
        (context.driver.cuMemsetD8Async)(
            memory.device_ptr(),
            0,
            memory.byte_len(),
            stream,
        )
    })
}

fn fits(memory: &impl DeviceBytes, bytes: usize) -> Result<usize, Error> {
    if bytes > memory.byte_len() {
        return Err(Error::Unsupported(format!(
            "{bytes} bytes in {} of device memory",
            memory.byte_len()
        )));
    }
    Ok(bytes)
}

/// Linear device memory, for what is not a picture: tensors, masks, kernel
/// scratch.
///
/// Its copies to and from system memory run on the device's stream, after
/// the work queued there, and return once they are done. It frees itself
/// from any thread.
pub struct DeviceMemory {
    context: Arc<Context>,
    ptr: CUdeviceptr,
    len: usize,
}

// SAFETY: a device address, used only with its context current, and freed
// once.
unsafe impl Send for DeviceMemory {}
// SAFETY: as above; its own fields are never written.
unsafe impl Sync for DeviceMemory {}

impl DeviceMemory {
    /// `len` bytes on `device`, uninitialized.
    ///
    /// # Errors
    ///
    /// Device memory is exhausted.
    pub fn new(device: &Device, len: usize) -> Result<Self, Error> {
        let context = device.context().clone();
        let mut ptr: CUdeviceptr = 0;
        {
            let _bound = context.bind()?;
            // SAFETY: the driver writes the new allocation's address.
            context.check("cuMemAlloc", unsafe {
                (context.driver.cuMemAlloc)(&raw mut ptr, len.max(1))
            })?;
        }
        Ok(Self { context, ptr, len })
    }

    /// The device address of the memory's first byte.
    pub fn ptr(&self) -> u64 {
        self.ptr
    }

    /// How many bytes the memory holds.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the memory holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `values` to the memory's start; see [`write`](fn@write).
    ///
    /// # Errors
    ///
    /// The values do not fit, or the driver fails.
    pub fn write<T: Plain>(&self, device: &Device, values: &[T]) -> Result<(), Error> {
        write(device, self, values)
    }

    /// Copies the memory's start into `values`; see [`read`](fn@read).
    ///
    /// # Errors
    ///
    /// The memory is shorter than the values, or the driver fails.
    pub fn read<T: Plain>(&self, device: &Device, values: &mut [T]) -> Result<(), Error> {
        read(device, self, values)
    }
}

impl DeviceMemory {
    /// The bytes of `range`, borrowed: a part kernels and copies take as
    /// device memory of its own, such as one frame of a video's tensor.
    ///
    /// # Panics
    ///
    /// The range reaches past the memory, or ends before it starts.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Slice<'_> {
        assert!(
            range.start <= range.end && range.end <= self.len,
            "bytes {range:?} of {}",
            self.len
        );
        Slice {
            memory: self,
            offset: range.start,
            len: range.end - range.start,
        }
    }
}

/// Part of a [`DeviceMemory`], from [`DeviceMemory::slice`].
#[derive(Clone, Copy, Debug)]
pub struct Slice<'a> {
    memory: &'a DeviceMemory,
    offset: usize,
    len: usize,
}

// SAFETY: bytes of the memory it borrows, which stays allocated as long.
unsafe impl DeviceBytes for Slice<'_> {
    fn device_ptr(&self) -> u64 {
        self.memory.ptr + self.offset as u64
    }

    fn byte_len(&self) -> usize {
        self.len
    }
}

// SAFETY: the allocation this value owns, freed only when it drops.
unsafe impl DeviceBytes for DeviceMemory {
    fn device_ptr(&self) -> u64 {
        self.ptr
    }

    fn byte_len(&self) -> usize {
        self.len
    }
}

impl fmt::Debug for DeviceMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DeviceMemory")
            .field("ptr", &format_args!("{:#x}", self.ptr))
            .field("len", &self.len)
            .finish()
    }
}

impl Drop for DeviceMemory {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.bind() {
            // SAFETY: the allocation made here; the driver waits for the
            // device's queued work before it frees memory.
            unsafe { (self.context.driver.cuMemFree)(self.ptr) };
        }
    }
}

/// Copies pictures from system memory to the device: NV12 and P010.
///
/// A picture that cannot go is dropped, and logged.
pub struct Upload {
    device: Device,
}

impl Upload {
    /// Copies pictures to `device`.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
        }
    }

    fn upload(&self, picture: &Picture<Host>) -> Result<CudaBuffer, Error> {
        let planes = planes(picture.format)?;
        let host = &picture.buffer;
        for (n, plane) in planes.iter().enumerate() {
            let (Some(bytes), Some(&stride)) = (host.planes.get(n), host.strides.get(n))
            else {
                return Err(Error::Unsupported(format!(
                    "a {:?} picture without its plane {n}",
                    picture.format.pixels
                )));
            };
            let needed = plane
                .rows
                .checked_sub(1)
                .map_or(0, |rows| rows * stride + plane.row_bytes);
            if stride < plane.row_bytes || bytes.len() < needed {
                return Err(Error::Unsupported(format!(
                    "a picture whose plane {n} is {} bytes at a stride of {stride}, for {} rows of {}",
                    bytes.len(),
                    plane.rows,
                    plane.row_bytes
                )));
            }
        }
        let surface = self.device.surface(picture.format)?;
        let context = self.device.context();
        let stream = self.device.stream();
        let _bound = context.bind()?;
        for (n, plane) in planes.iter().enumerate() {
            copy(
                context,
                stream,
                Src::Host(host.planes[n].as_ptr(), host.strides[n]),
                Dst::Device(surface.plane(*plane), surface.pitch),
                plane.row_bytes,
                plane.rows,
            )?;
        }
        surface.written(context, stream)?;
        Ok(CudaBuffer::new(surface))
    }
}

impl Stage for Upload {
    type In = Picture<Host>;
    type Out = Picture<Cuda>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "cuda_upload", level = "trace", skip_all)
    )]
    fn push(&mut self, picture: Picture<Host>, out: &mut impl Emit<Picture<Cuda>>) {
        match self.upload(&picture) {
            Ok(buffer) => out.emit(Picture {
                pts: picture.pts,
                flags: picture.flags,
                format: picture.format,
                meta: picture.meta,
                buffer,
            }),
            Err(error) => {
                log::warn!("dropping a picture that cannot go to the GPU: {error}")
            }
        }
    }
}

/// Copies pictures from the device to system memory, with each plane's
/// rows packed.
///
/// A picture that cannot come back is dropped, and logged.
pub struct Download {
    device: Device,
}

impl Download {
    /// Copies pictures from `device`.
    pub fn new(device: &Device) -> Self {
        Self {
            device: device.clone(),
        }
    }

    fn download(&self, picture: &Picture<Cuda>) -> Result<HostBuffer, Error> {
        let surface = picture.buffer.surface();
        let planes = planes(picture.buffer.format())?;
        let context = self.device.context();
        let stream = self.device.stream();
        let _bound = context.bind()?;
        surface.wait(context, stream)?;
        let mut bytes = Vec::with_capacity(planes.len());
        for plane in planes {
            let mut rows = vec![0_u8; plane.rows * plane.row_bytes];
            copy(
                context,
                stream,
                Src::Device(surface.plane(plane), surface.pitch),
                Dst::Host(rows.as_mut_ptr(), plane.row_bytes),
                plane.row_bytes,
                plane.rows,
            )?;
            bytes.push(rows);
        }
        // SAFETY: the device's own stream, with its context current.
        context.check("cuStreamSynchronize", unsafe {
            (context.driver.cuStreamSynchronize)(stream)
        })?;
        Ok(HostBuffer {
            planes: bytes.into_iter().map(Bytes::from).collect(),
            strides: planes.iter().map(|plane| plane.row_bytes).collect(),
        })
    }
}

impl Stage for Download {
    type In = Picture<Cuda>;
    type Out = Picture<Host>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "cuda_download", level = "trace", skip_all)
    )]
    fn push(&mut self, picture: Picture<Cuda>, out: &mut impl Emit<Picture<Host>>) {
        match self.download(&picture) {
            Ok(buffer) => out.emit(Picture {
                pts: picture.pts,
                flags: picture.flags,
                format: picture.buffer.format(),
                meta: picture.meta,
                buffer,
            }),
            Err(error) => {
                log::warn!("dropping a picture that cannot leave the GPU: {error}")
            }
        }
    }
}
