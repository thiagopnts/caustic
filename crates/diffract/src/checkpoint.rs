//! Weights as PyTorch and safetensors store them, read one tensor at a time.
//!
//! - **PyTorch's `.pth`:** a zip, its tensors' storages each a file of raw
//!   little-endian values, and a pickled dictionary of what views each
//!   storage how: offset, shape, and strides. The pickle is read by a small
//!   interpreter that knows the opcodes `torch.save` writes, and nothing it
//!   reads is run.
//! - **safetensors:** a JSON header of names, types, shapes, and offsets,
//!   then the values.
//!
//! A tensor comes out in row order, its values as they were stored, and
//! converts to `f32`s or `f16`s.

mod pickle;

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use half::{bf16, f16};

use crate::Error;

/// An element type of a stored tensor.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Dtype {
    /// 64-bit floats.
    F64,
    /// 32-bit floats.
    F32,
    /// IEEE half-precision floats.
    F16,
    /// Brain floats.
    BF16,
    /// 64-bit integers.
    I64,
    /// 32-bit integers.
    I32,
    /// Bytes.
    U8,
    /// Booleans, a byte each.
    Bool,
}

impl Dtype {
    /// The bytes a value takes.
    pub fn size(self) -> usize {
        match self {
            Self::F64 | Self::I64 => 8,
            Self::F32 | Self::I32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::U8 | Self::Bool => 1,
        }
    }

    fn from_safetensors(name: &str) -> Option<Self> {
        Some(match name {
            "F64" => Self::F64,
            "F32" => Self::F32,
            "F16" => Self::F16,
            "BF16" => Self::BF16,
            "I64" => Self::I64,
            "I32" => Self::I32,
            "U8" => Self::U8,
            "BOOL" => Self::Bool,
            _ => return None,
        })
    }
}

/// A tensor's description in a checkpoint: its name, type, and shape.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Entry {
    /// Its name.
    pub name: String,
    /// The type of its values.
    pub dtype: Dtype,
    /// Its shape; empty for a scalar.
    pub shape: Vec<usize>,
    place: Place,
}

impl Entry {
    /// How many values it holds.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether it holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Where a tensor's values are.
#[derive(Clone, PartialEq, Eq, Debug)]
enum Place {
    /// In the zip's file `file`, a storage of `numel` values, viewed from
    /// `offset` values in with `strides`, in values.
    Storage {
        file: String,
        numel: usize,
        offset: usize,
        strides: Vec<usize>,
    },
    /// At these bytes of a safetensors file.
    Bytes { start: u64, end: u64 },
}

/// A tensor's values, in row order.
#[derive(Clone, PartialEq, Debug)]
pub struct Tensor {
    /// The type of its values.
    pub dtype: Dtype,
    /// Its shape.
    pub shape: Vec<usize>,
    /// Its values, little-endian.
    pub data: Vec<u8>,
}

impl Tensor {
    /// How many values it holds.
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Whether it holds no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Its values as `f32`s, or `None` for integers and booleans.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        let values = |size: usize| self.data.chunks_exact(size);
        Some(match self.dtype {
            Dtype::F32 => values(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
            Dtype::F64 => values(8)
                .map(|b| f64::from_le_bytes(b.try_into().unwrap_or_default()) as f32)
                .collect(),
            Dtype::F16 => values(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            Dtype::BF16 => values(2)
                .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
            _ => return None,
        })
    }

    /// Its values as half-precision floats' little-endian bytes, as a graph
    /// takes half-precision weights, or `None` for integers and booleans.
    pub fn to_f16_bytes(&self) -> Option<Vec<u8>> {
        if self.dtype == Dtype::F16 {
            return Some(self.data.clone());
        }
        Some(
            self.to_f32()?
                .into_iter()
                .flat_map(|value| f16::from_f32(value).to_le_bytes())
                .collect(),
        )
    }

    /// Its values as single-precision floats' little-endian bytes, or `None`
    /// for integers and booleans.
    pub fn to_f32_bytes(&self) -> Option<Vec<u8>> {
        if self.dtype == Dtype::F32 {
            return Some(self.data.clone());
        }
        Some(
            self.to_f32()?
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        )
    }
}

/// A checkpoint: its tensors' descriptions, read when it opens, and their
/// values, read one tensor at a time.
pub struct Checkpoint {
    path: PathBuf,
    entries: BTreeMap<String, Entry>,
    source: Mutex<Source>,
}

enum Source {
    Zip(zip::ZipArchive<BufReader<File>>),
    File(BufReader<File>),
}

impl Checkpoint {
    /// Opens the checkpoint at `path`: a PyTorch zip, or safetensors.
    ///
    /// # Errors
    ///
    /// The file cannot be read, or is neither, or its index is malformed.
    pub fn open(path: &Path) -> Result<Self, Error> {
        let read = |source| Error::Read {
            path: path.to_owned(),
            source,
        };
        let malformed = |message: String| Error::Checkpoint {
            path: path.to_owned(),
            message,
        };
        let mut file = BufReader::new(File::open(path).map_err(read)?);
        let mut magic = [0_u8; 4];
        file.read_exact(&mut magic).map_err(read)?;
        file.seek(SeekFrom::Start(0)).map_err(read)?;
        let (entries, source) = if magic == *b"PK\x03\x04" {
            let mut archive = zip::ZipArchive::new(file)
                .map_err(|error| malformed(format!("not a zip: {error}")))?;
            let index = (0..archive.len())
                .filter_map(|at| {
                    archive
                        .name_for_index(at)?
                        .ok()
                        .map(|name| name.into_owned())
                })
                .find(|name| name.ends_with("data.pkl"))
                .ok_or_else(|| malformed("a zip without data.pkl".into()))?;
            let prefix = index.trim_end_matches("data.pkl").to_owned();
            let mut pickled = Vec::new();
            archive
                .by_name(&index)
                .map_err(|error| malformed(error.to_string()))?
                .read_to_end(&mut pickled)
                .map_err(read)?;
            let entries = pickle::tensors(&pickled)
                .map_err(malformed)?
                .into_iter()
                .map(|tensor| Entry {
                    name: tensor.name,
                    dtype: tensor.dtype,
                    shape: tensor.shape,
                    place: Place::Storage {
                        file: format!("{prefix}data/{}", tensor.key),
                        numel: tensor.numel,
                        offset: tensor.offset,
                        strides: tensor.strides,
                    },
                })
                .collect::<Vec<_>>();
            (entries, Source::Zip(archive))
        } else {
            let entries = safetensors(&mut file).map_err(|message| match message {
                Header::Read(source) => read(source),
                Header::Malformed(message) => malformed(message),
            })?;
            (entries, Source::File(file))
        };
        Ok(Self {
            path: path.to_owned(),
            entries: entries
                .into_iter()
                .map(|entry| (entry.name.clone(), entry))
                .collect(),
            source: Mutex::new(source),
        })
    }

    /// The file it was read from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Its tensors' descriptions, by name.
    pub fn entries(&self) -> impl Iterator<Item = &Entry> {
        self.entries.values()
    }

    /// The tensor `name`'s description.
    pub fn entry(&self, name: &str) -> Option<&Entry> {
        self.entries.get(name)
    }

    /// How many values its tensors hold in all.
    pub fn parameters(&self) -> usize {
        self.entries.values().map(Entry::len).sum()
    }

    /// The tensor `name`'s values.
    ///
    /// # Errors
    ///
    /// It has no such tensor, or its values cannot be read.
    pub fn read(&self, name: &str) -> Result<Tensor, Error> {
        let malformed = |message: String| Error::Checkpoint {
            path: self.path.clone(),
            message,
        };
        let read = |source| Error::Read {
            path: self.path.clone(),
            source,
        };
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| malformed(format!("no tensor {name}")))?;
        let size = entry.dtype.size();
        let mut source = self
            .source
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let data = match (&entry.place, &mut *source) {
            (
                Place::Storage {
                    file,
                    numel,
                    offset,
                    strides,
                },
                Source::Zip(archive),
            ) => {
                let mut storage = vec![0_u8; numel * size];
                archive
                    .by_name(file)
                    .map_err(|error| malformed(format!("{file}: {error}")))?
                    .read_exact(&mut storage)
                    .map_err(read)?;
                view(&storage, size, *offset, &entry.shape, strides).ok_or_else(|| {
                    malformed(format!("{name}: a view past its storage"))
                })?
            }
            (Place::Bytes { start, end }, Source::File(file)) => {
                let mut data = vec![0_u8; (end - start) as usize];
                file.seek(SeekFrom::Start(*start)).map_err(read)?;
                file.read_exact(&mut data).map_err(read)?;
                if data.len() != entry.len() * size {
                    return Err(malformed(format!(
                        "{name}: its bytes do not fit its shape"
                    )));
                }
                data
            }
            _ => return Err(malformed(format!("{name}: a tensor out of place"))),
        };
        Ok(Tensor {
            dtype: entry.dtype,
            shape: entry.shape.clone(),
            data,
        })
    }
}

impl std::fmt::Debug for Checkpoint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Checkpoint")
            .field("path", &self.path)
            .field("tensors", &self.entries.len())
            .finish_non_exhaustive()
    }
}

/// The values a view of `storage` sees, in row order: from `offset` values
/// in, `shape` with `strides`, all in values of `size` bytes. `None` if the
/// view reaches past the storage.
fn view(
    storage: &[u8],
    size: usize,
    offset: usize,
    shape: &[usize],
    strides: &[usize],
) -> Option<Vec<u8>> {
    let count: usize = shape.iter().product();
    if count == 0 {
        return Some(Vec::new());
    }
    let last = offset
        + shape
            .iter()
            .zip(strides)
            .map(|(dim, stride)| (dim - 1) * stride)
            .sum::<usize>();
    if (last + 1) * size > storage.len() {
        return None;
    }
    // Row order, as most stored tensors are: one slice.
    let mut contiguous = true;
    let mut expected = 1;
    for (dim, stride) in shape.iter().zip(strides).rev() {
        if *dim != 1 && *stride != expected {
            contiguous = false;
            break;
        }
        expected *= dim;
    }
    if contiguous {
        return Some(storage[offset * size..(offset + count) * size].to_vec());
    }
    let mut out = Vec::with_capacity(count * size);
    let mut index = vec![0_usize; shape.len()];
    for _ in 0..count {
        let at = offset
            + index
                .iter()
                .zip(strides)
                .map(|(i, stride)| i * stride)
                .sum::<usize>();
        out.extend_from_slice(&storage[at * size..(at + 1) * size]);
        for axis in (0..shape.len()).rev() {
            index[axis] += 1;
            if index[axis] < shape[axis] {
                break;
            }
            index[axis] = 0;
        }
    }
    Some(out)
}

enum Header {
    Read(std::io::Error),
    Malformed(String),
}

/// A safetensors file's entries: an 8-byte header length, a JSON header,
/// then the values, which the header's offsets count from.
fn safetensors(file: &mut BufReader<File>) -> Result<Vec<Entry>, Header> {
    let mut length = [0_u8; 8];
    file.read_exact(&mut length).map_err(Header::Read)?;
    let length = u64::from_le_bytes(length);
    if length > 100 << 20 {
        return Err(Header::Malformed(format!("a header of {length} bytes")));
    }
    let mut header = vec![0_u8; length as usize];
    file.read_exact(&mut header).map_err(Header::Read)?;
    let header: serde_json::Value = serde_json::from_slice(&header)
        .map_err(|error| Header::Malformed(format!("its header: {error}")))?;
    let base = 8 + length;
    let object = header
        .as_object()
        .ok_or_else(|| Header::Malformed("its header is not an object".into()))?;
    let mut entries = Vec::with_capacity(object.len());
    for (name, value) in object {
        if name == "__metadata__" {
            continue;
        }
        let malformed = |what: &str| Header::Malformed(format!("{name}: {what}"));
        let dtype = value["dtype"]
            .as_str()
            .and_then(Dtype::from_safetensors)
            .ok_or_else(|| malformed("a type diffract does not read"))?;
        let shape = value["shape"]
            .as_array()
            .ok_or_else(|| malformed("no shape"))?
            .iter()
            .map(|dim| dim.as_u64().map(|dim| dim as usize))
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| malformed("a shape not of sizes"))?;
        let offsets = value["data_offsets"]
            .as_array()
            .and_then(|offsets| {
                Some((offsets.first()?.as_u64()?, offsets.get(1)?.as_u64()?))
            })
            .ok_or_else(|| malformed("no offsets"))?;
        entries.push(Entry {
            name: name.clone(),
            dtype,
            shape,
            place: Place::Bytes {
                start: base + offsets.0,
                end: base + offsets.1,
            },
        });
    }
    Ok(entries)
}
