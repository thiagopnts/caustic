//! Decoded pictures, and the memory they live in.
//!
//! The memory is part of a picture's type: `Picture<Host>` and a GPU's
//! `Picture<Cuda>` are different types. Chaining a GPU decoder into a CPU
//! filter does not compile, so no pipeline pays for a hidden round trip
//! through system memory:
//!
//! ```compile_fail
//! # use lumen::picture::{Host, Memory, Picture};
//! # use lumen::stage::{Emit, Stage};
//! # #[derive(Debug)]
//! # enum Cuda {}
//! # impl Memory for Cuda {
//! #     type Buffer = std::sync::Arc<u64>;
//! #     const NAME: &'static str = "cuda";
//! # }
//! /// A GPU decoder: compressed frames in, pictures in device memory out.
//! struct Decode;
//! impl Stage for Decode {
//!     type In = u32;
//!     type Out = Picture<Cuda>;
//!     fn push(&mut self, _: u32, _: &mut impl Emit<Picture<Cuda>>) {}
//! }
//! /// A CPU filter.
//! struct Burn;
//! impl Stage for Burn {
//!     type In = Picture<Host>;
//!     type Out = Picture<Host>;
//!     fn push(&mut self, picture: Picture<Host>, out: &mut impl Emit<Picture<Host>>) {
//!         out.emit(picture)
//!     }
//! }
//! let _ = Decode.then(Burn);
//! ```
//!
//! The copy is a stage of its own, so it shows in the pipeline's type:
//!
//! ```
//! # use lumen::picture::{Host, Memory, Picture};
//! # use lumen::stage::{Emit, Stage};
//! # #[derive(Debug)]
//! # enum Cuda {}
//! # impl Memory for Cuda {
//! #     type Buffer = std::sync::Arc<u64>;
//! #     const NAME: &'static str = "cuda";
//! # }
//! # struct Decode;
//! # impl Stage for Decode {
//! #     type In = u32;
//! #     type Out = Picture<Cuda>;
//! #     fn push(&mut self, _: u32, _: &mut impl Emit<Picture<Cuda>>) {}
//! # }
//! # struct Burn;
//! # impl Stage for Burn {
//! #     type In = Picture<Host>;
//! #     type Out = Picture<Host>;
//! #     fn push(&mut self, picture: Picture<Host>, out: &mut impl Emit<Picture<Host>>) {
//! #         out.emit(picture)
//! #     }
//! # }
//! /// Copies device pictures into system memory.
//! struct Download;
//! impl Stage for Download {
//!     type In = Picture<Cuda>;
//!     type Out = Picture<Host>;
//!     fn push(&mut self, _: Picture<Cuda>, _: &mut impl Emit<Picture<Host>>) {}
//! }
//! let _ = Decode.then(Download).then(Burn);
//! ```

use std::fmt;

use bytes::Bytes;

use crate::frame::{FrameFlags, Timed};
use crate::meta::Metadata;
use crate::time::Timestamp;

/// Where a decoded picture's pixels live: system memory, or a GPU API's
/// device memory (CUDA, Vulkan, VA-API surfaces).
pub trait Memory: Send + Sync + 'static {
    /// A shared handle to one picture's pixels. Cloning it shares the pixels
    /// and never copies them. A device buffer also carries the fence its
    /// producer signals, so a consumer on the same device waits on the GPU,
    /// not the CPU.
    type Buffer: Clone + Send + Sync + fmt::Debug;
    /// For diagnostics.
    const NAME: &'static str;
}

/// System memory.
#[derive(Debug)]
#[non_exhaustive]
pub enum Host {}

impl Memory for Host {
    type Buffer = HostBuffer;
    const NAME: &'static str = "host";
}

/// Planes in system memory.
#[derive(Clone, Debug)]
pub struct HostBuffer {
    /// One buffer per plane.
    pub planes: Vec<Bytes>,
    /// Bytes per row, per plane.
    pub strides: Vec<usize>,
}

/// How pixels are laid out.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum PixelFormat {
    /// 8-bit 4:2:0 with interleaved chroma, as hardware decoders produce.
    Nv12,
    /// 10-bit 4:2:0 with interleaved chroma, for HDR.
    P010,
    /// 8-bit 4:2:0, planar.
    I420,
    /// 8-bit RGBA.
    Rgba,
}

/// A picture's geometry and layout.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PictureFormat {
    /// Pixel layout.
    pub pixels: PixelFormat,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
}

/// A decoded picture in `M` memory.
pub struct Picture<M: Memory> {
    /// Presentation time.
    pub pts: Timestamp,
    /// Properties carried from the compressed frame.
    pub flags: FrameFlags,
    /// Geometry and layout.
    pub format: PictureFormat,
    /// Metadata carried from the compressed frame, and on into the encoder's
    /// output, so timecode and captions survive a transcode.
    pub meta: Metadata,
    /// The pixels.
    pub buffer: M::Buffer,
}

impl<M: Memory> Timed for Picture<M> {
    fn pts(&self) -> Timestamp {
        self.pts
    }

    fn flags(&self) -> FrameFlags {
        self.flags
    }
}

impl<M: Memory> Clone for Picture<M> {
    fn clone(&self) -> Self {
        Self {
            pts: self.pts,
            flags: self.flags,
            format: self.format,
            meta: self.meta.clone(),
            buffer: self.buffer.clone(),
        }
    }
}

impl<M: Memory> fmt::Debug for Picture<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Picture")
            .field("memory", &M::NAME)
            .field("pts", &self.pts)
            .field("format", &self.format)
            .field("buffer", &self.buffer)
            .finish_non_exhaustive()
    }
}
