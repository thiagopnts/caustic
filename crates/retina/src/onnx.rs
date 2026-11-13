//! A tensor read straight out of an ONNX file: one ONNX Runtime does not
//! hand over, such as inswapper's matrix from identities to its own latent
//! space.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::Error;

/// A tensor stored in an ONNX graph.
#[derive(Clone, PartialEq, Debug)]
pub struct Initializer {
    /// Its name in the graph.
    pub name: String,
    /// Its shape.
    pub dims: Vec<i64>,
    /// Its values, row by row.
    pub data: Vec<f32>,
}

/// `ModelProto.graph`, `GraphProto.initializer`, and `TensorProto`'s fields.
const GRAPH: u32 = 7;
const INITIALIZER: u32 = 5;
const DIMS: u32 = 1;
const DATA_TYPE: u32 = 2;
const FLOAT_DATA: u32 = 4;
const NAME: u32 = 8;
const RAW_DATA: u32 = 9;
const DATA_LOCATION: u32 = 14;
/// `TensorProto.DataType.FLOAT`, and `DataLocation.EXTERNAL`.
const FLOAT: u64 = 1;
const EXTERNAL: u64 = 1;

/// The last of the graph's initializers in the ONNX model at `path`, as
/// 32-bit floats: the tensor InsightFace reads inswapper's identity matrix
/// from.
///
/// It streams the file, seeking past what it skips, so a large model is not
/// read whole.
///
/// # Errors
///
/// The file cannot be read, is not an ONNX model, has no initializers, or
/// stores its last one other than as floats in the file itself.
pub fn last_initializer(path: &Path) -> Result<Initializer, Error> {
    let read = |source| Error::Read {
        path: path.to_owned(),
        source,
    };
    let malformed = |message: &str| Error::Model {
        path: path.to_owned(),
        message: message.to_owned(),
    };
    let file = File::open(path).map_err(read)?;
    let mut reader = Fields::new(BufReader::new(file));
    let graph = loop {
        match reader.next().map_err(read)? {
            Some((GRAPH, 2)) => break reader.length().map_err(read)?,
            Some((_, wire)) => reader.skip(wire).map_err(read)?,
            None => return Err(malformed("no graph")),
        }
    };
    let end = reader.position + graph;
    let mut last = None;
    while reader.position < end {
        match reader.next().map_err(read)? {
            Some((INITIALIZER, 2)) => {
                let length = reader.length().map_err(read)?;
                last = Some((reader.position, length));
                reader.advance(length).map_err(read)?;
            }
            Some((_, wire)) => reader.skip(wire).map_err(read)?,
            None => break,
        }
    }
    let (start, length) = last.ok_or_else(|| malformed("no initializers"))?;
    let mut tensor =
        vec![0; usize::try_from(length).map_err(|_| malformed("a huge tensor"))?];
    reader.inner.seek(SeekFrom::Start(start)).map_err(read)?;
    reader.inner.read_exact(&mut tensor).map_err(read)?;
    tensor_proto(&tensor).map_err(|message| malformed(&message))
}

/// Parses a `TensorProto` of floats.
fn tensor_proto(bytes: &[u8]) -> Result<Initializer, String> {
    let mut fields = Fields::new(io::Cursor::new(bytes));
    let mut initializer = Initializer {
        name: String::new(),
        dims: Vec::new(),
        data: Vec::new(),
    };
    let mut data_type = FLOAT;
    let failed = |error: io::Error| format!("a malformed tensor: {error}");
    while let Some((field, wire)) = fields.next().map_err(failed)? {
        match (field, wire) {
            (DIMS, 0) => initializer
                .dims
                .push(fields.varint().map_err(failed)? as i64),
            (DIMS, 2) => {
                let end = fields.position + fields.length().map_err(failed)?;
                while fields.position < end {
                    initializer
                        .dims
                        .push(fields.varint().map_err(failed)? as i64);
                }
            }
            (DATA_TYPE, 0) => data_type = fields.varint().map_err(failed)?,
            (NAME, 2) => {
                let bytes = fields.bytes().map_err(failed)?;
                initializer.name = String::from_utf8_lossy(&bytes).into_owned();
            }
            (RAW_DATA, 2) => {
                let bytes = fields.bytes().map_err(failed)?;
                initializer.data = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|value| f32::from_le_bytes(*value))
                    .collect();
            }
            (FLOAT_DATA, 2) => {
                let bytes = fields.bytes().map_err(failed)?;
                initializer.data.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|value| f32::from_le_bytes(*value)),
                );
            }
            (FLOAT_DATA, 5) => {
                let mut value = [0; 4];
                fields.read(&mut value).map_err(failed)?;
                initializer.data.push(f32::from_le_bytes(value));
            }
            (DATA_LOCATION, 0) => {
                if fields.varint().map_err(failed)? == EXTERNAL {
                    return Err("a tensor stored outside the model's file".into());
                }
            }
            (_, wire) => fields.skip(wire).map_err(failed)?,
        }
    }
    if data_type != FLOAT {
        return Err(format!(
            "a tensor of data type {data_type}, rather than float"
        ));
    }
    let count: i64 = initializer.dims.iter().product();
    if usize::try_from(count).ok() != Some(initializer.data.len()) {
        return Err(format!(
            "a tensor of shape {:?} with {} values",
            initializer.dims,
            initializer.data.len()
        ));
    }
    Ok(initializer)
}

/// Protocol Buffers' fields, read one at a time.
struct Fields<R> {
    inner: R,
    position: u64,
}

impl<R: Read + Seek> Fields<R> {
    fn new(inner: R) -> Self {
        Self { inner, position: 0 }
    }

    fn read(&mut self, buffer: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact(buffer)?;
        self.position += buffer.len() as u64;
        Ok(())
    }

    fn varint(&mut self) -> io::Result<u64> {
        let mut value = 0_u64;
        for shift in (0..64).step_by(7) {
            let mut byte = [0];
            self.read(&mut byte)?;
            value |= u64::from(byte[0] & 0x7f) << shift;
            if byte[0] & 0x80 == 0 {
                return Ok(value);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "a varint too long",
        ))
    }

    /// The next field's number and wire type, or `None` at the end.
    fn next(&mut self) -> io::Result<Option<(u32, u8)>> {
        let mut byte = [0];
        match self.inner.read(&mut byte)? {
            0 => return Ok(None),
            _ => self.position += 1,
        }
        // The key's first byte, then the rest of its varint.
        let mut key = u64::from(byte[0] & 0x7f);
        if byte[0] & 0x80 != 0 {
            key |= self.varint()? << 7;
        }
        let field = u32::try_from(key >> 3).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "a field number too large")
        })?;
        Ok(Some((field, (key & 7) as u8)))
    }

    fn length(&mut self) -> io::Result<u64> {
        self.varint()
    }

    fn bytes(&mut self) -> io::Result<Vec<u8>> {
        let length = usize::try_from(self.length()?).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "a field too long")
        })?;
        let mut bytes = vec![0; length];
        self.read(&mut bytes)?;
        Ok(bytes)
    }

    fn advance(&mut self, bytes: u64) -> io::Result<()> {
        let bytes = i64::try_from(bytes).map_err(|_| {
            io::Error::new(io::ErrorKind::InvalidData, "a field too long")
        })?;
        self.inner.seek(SeekFrom::Current(bytes))?;
        self.position += bytes as u64;
        Ok(())
    }

    fn skip(&mut self, wire: u8) -> io::Result<()> {
        match wire {
            0 => self.varint().map(drop),
            1 => self.advance(8),
            2 => {
                let length = self.length()?;
                self.advance(length)
            }
            5 => self.advance(4),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("wire type {wire}"),
            )),
        }
    }
}
