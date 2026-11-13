//! The pickled index of a PyTorch zip, read by a small stack machine that
//! knows the opcodes `torch.save` writes, protocols 2 to 4. It builds plain
//! values, recognises tensors rebuilt from storages, and runs nothing.

use std::collections::HashMap;

use super::Dtype;

/// A tensor the index describes: a view of a storage file.
#[derive(Clone, Debug)]
pub(super) struct Stored {
    pub(super) name: String,
    pub(super) dtype: Dtype,
    pub(super) shape: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) offset: usize,
    /// The storage's file, under the zip's `data/`.
    pub(super) key: String,
    /// How many values the storage holds.
    pub(super) numel: usize,
}

#[derive(Clone, Debug)]
enum Value {
    Mark,
    None,
    Bool,
    Int(i64),
    Float,
    Str(String),
    Bytes,
    Tuple(Vec<Value>),
    List(Vec<Value>),
    Dict(Vec<(Value, Value)>),
    Global(String, String),
    Storage {
        dtype: Option<Dtype>,
        key: String,
        numel: usize,
    },
    Tensor(Box<Stored>),
    /// An object of a class this does not know.
    Object,
}

/// The tensors the pickled index `bytes` describes, named by their keys,
/// nested dictionaries' keys joined with dots, and lists' and tuples' items
/// by their indices, as `torch.save` of a list of tensors names them: `0`,
/// `1`, and so on.
pub(super) fn tensors(bytes: &[u8]) -> Result<Vec<Stored>, String> {
    let root = Machine::default().run(bytes)?;
    let mut out = Vec::new();
    collect(root, "", &mut out)?;
    Ok(out)
}

fn collect(value: Value, prefix: &str, out: &mut Vec<Stored>) -> Result<(), String> {
    match value {
        Value::Dict(items) => {
            for (key, value) in items {
                let Value::Str(key) = key else { continue };
                let name = if prefix.is_empty() {
                    key
                } else {
                    format!("{prefix}.{key}")
                };
                collect(value, &name, out)?;
            }
        }
        Value::List(items) | Value::Tuple(items) => {
            for (index, value) in items.into_iter().enumerate() {
                let name = if prefix.is_empty() {
                    index.to_string()
                } else {
                    format!("{prefix}.{index}")
                };
                collect(value, &name, out)?;
            }
        }
        Value::Tensor(mut stored) => {
            stored.name = prefix.to_owned();
            out.push(*stored);
        }
        _ => {}
    }
    Ok(())
}

#[derive(Default)]
struct Machine {
    stack: Vec<Value>,
    memo: HashMap<u32, Value>,
}

impl Machine {
    fn run(mut self, bytes: &[u8]) -> Result<Value, String> {
        let mut at = 0;
        let take = |at: &mut usize, n: usize| -> Result<&[u8], String> {
            let slice = bytes
                .get(*at..*at + n)
                .ok_or_else(|| "a pickle cut short".to_owned())?;
            *at += n;
            Ok(slice)
        };
        let le = |slice: &[u8]| -> u64 {
            slice
                .iter()
                .rev()
                .fold(0_u64, |value, byte| (value << 8) | u64::from(*byte))
        };
        loop {
            let opcode = *bytes.get(at).ok_or("a pickle without STOP")?;
            at += 1;
            match opcode {
                // PROTO, FRAME
                0x80 => at += 1,
                0x95 => at += 8,
                b'.' => return self.pop(),
                b'(' => self.stack.push(Value::Mark),
                b'}' => self.stack.push(Value::Dict(Vec::new())),
                b']' => self.stack.push(Value::List(Vec::new())),
                b')' => self.stack.push(Value::Tuple(Vec::new())),
                b'N' => self.stack.push(Value::None),
                0x88 | 0x89 => self.stack.push(Value::Bool),
                b't' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Tuple(items));
                }
                b'l' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::List(items));
                }
                b'd' => {
                    let items = self.pop_mark()?;
                    self.stack.push(Value::Dict(pairs(items)));
                }
                0x85..=0x87 => {
                    let n = usize::from(opcode - 0x84);
                    if self.stack.len() < n {
                        return Err("a tuple of too few".into());
                    }
                    let items = self.stack.split_off(self.stack.len() - n);
                    self.stack.push(Value::Tuple(items));
                }
                b'q' => {
                    let key = u32::from(take(&mut at, 1)?[0]);
                    self.put(key)?;
                }
                b'r' => {
                    let key = le(take(&mut at, 4)?) as u32;
                    self.put(key)?;
                }
                0x94 => {
                    let key = self.memo.len() as u32;
                    self.put(key)?;
                }
                b'h' => {
                    let key = u32::from(take(&mut at, 1)?[0]);
                    self.get(key)?;
                }
                b'j' => {
                    let key = le(take(&mut at, 4)?) as u32;
                    self.get(key)?;
                }
                b'c' => {
                    let mut line = || -> Result<String, String> {
                        let end = bytes[at..]
                            .iter()
                            .position(|byte| *byte == b'\n')
                            .ok_or("a GLOBAL without its line")?;
                        let text =
                            String::from_utf8_lossy(&bytes[at..at + end]).into_owned();
                        at += end + 1;
                        Ok(text)
                    };
                    let module = line()?;
                    let name = line()?;
                    self.stack.push(Value::Global(module, name));
                }
                0x93 => {
                    let name = self.pop_str()?;
                    let module = self.pop_str()?;
                    self.stack.push(Value::Global(module, name));
                }
                b'X' | b'T' | 0x8c | b'U' | 0x8d => {
                    let width = match opcode {
                        0x8c | b'U' => 1,
                        0x8d => 8,
                        _ => 4,
                    };
                    let length = le(take(&mut at, width)?) as usize;
                    let text =
                        String::from_utf8_lossy(take(&mut at, length)?).into_owned();
                    self.stack.push(Value::Str(text));
                }
                b'B' | b'C' | 0x8e => {
                    let width = match opcode {
                        b'C' => 1,
                        0x8e => 8,
                        _ => 4,
                    };
                    let length = le(take(&mut at, width)?) as usize;
                    take(&mut at, length)?;
                    self.stack.push(Value::Bytes);
                }
                b'J' => {
                    let value = i32::from_le_bytes(
                        take(&mut at, 4)?.try_into().unwrap_or_default(),
                    );
                    self.stack.push(Value::Int(i64::from(value)));
                }
                b'K' => self.stack.push(Value::Int(i64::from(take(&mut at, 1)?[0]))),
                b'M' => {
                    let value = le(take(&mut at, 2)?);
                    self.stack.push(Value::Int(value as i64));
                }
                0x8a | 0x8b => {
                    let width = if opcode == 0x8a { 1 } else { 4 };
                    let length = le(take(&mut at, width)?) as usize;
                    let digits = take(&mut at, length)?;
                    if length > 8 {
                        return Err("an integer wider than 64 bits".into());
                    }
                    let mut value = le(digits);
                    // Two's complement in `length` bytes.
                    if length > 0 && length < 8 && digits[length - 1] & 0x80 != 0 {
                        value |= u64::MAX << (8 * length);
                    }
                    self.stack.push(Value::Int(value as i64));
                }
                b'G' => {
                    take(&mut at, 8)?;
                    self.stack.push(Value::Float);
                }
                b'Q' => {
                    let id = self.pop()?;
                    self.stack.push(storage(id)?);
                }
                b'R' => {
                    let args = self.pop()?;
                    let callable = self.pop()?;
                    self.stack.push(reduce(callable, args)?);
                }
                0x81 => {
                    self.pop()?;
                    self.pop()?;
                    self.stack.push(Value::Object);
                }
                b'b' => {
                    // A state set on the object below it, which this keeps
                    // as it is.
                    self.pop()?;
                }
                b's' => {
                    let value = self.pop()?;
                    let key = self.pop()?;
                    match self.stack.last_mut() {
                        Some(Value::Dict(items)) => items.push((key, value)),
                        _ => return Err("SETITEM on something not a dictionary".into()),
                    }
                }
                b'u' => {
                    let items = self.pop_mark()?;
                    match self.stack.last_mut() {
                        Some(Value::Dict(dict)) => dict.extend(pairs(items)),
                        _ => return Err("SETITEMS on something not a dictionary".into()),
                    }
                }
                b'a' => {
                    let value = self.pop()?;
                    match self.stack.last_mut() {
                        Some(Value::List(items)) => items.push(value),
                        _ => return Err("APPEND on something not a list".into()),
                    }
                }
                b'e' => {
                    let values = self.pop_mark()?;
                    match self.stack.last_mut() {
                        Some(Value::List(items)) => items.extend(values),
                        _ => return Err("APPENDS on something not a list".into()),
                    }
                }
                b'0' => {
                    self.pop()?;
                }
                b'1' => {
                    self.pop_mark()?;
                }
                b'2' => {
                    let top = self.stack.last().cloned().ok_or("DUP on nothing")?;
                    self.stack.push(top);
                }
                other => return Err(format!("pickle opcode {other:#04x}")),
            }
        }
    }

    fn pop(&mut self) -> Result<Value, String> {
        self.stack
            .pop()
            .ok_or_else(|| "a pickle's stack ran out".to_owned())
    }

    fn pop_str(&mut self) -> Result<String, String> {
        match self.pop()? {
            Value::Str(text) => Ok(text),
            _ => Err("a name that is not a string".into()),
        }
    }

    fn pop_mark(&mut self) -> Result<Vec<Value>, String> {
        let mark = self
            .stack
            .iter()
            .rposition(|value| matches!(value, Value::Mark))
            .ok_or("no MARK")?;
        let items = self.stack.split_off(mark + 1);
        self.stack.pop();
        Ok(items)
    }

    fn put(&mut self, key: u32) -> Result<(), String> {
        let top = self.stack.last().cloned().ok_or("PUT on nothing")?;
        self.memo.insert(key, top);
        Ok(())
    }

    fn get(&mut self, key: u32) -> Result<(), String> {
        let value = self
            .memo
            .get(&key)
            .cloned()
            .ok_or_else(|| format!("memo {key} unset"))?;
        self.stack.push(value);
        Ok(())
    }
}

fn pairs(items: Vec<Value>) -> Vec<(Value, Value)> {
    let mut items = items.into_iter();
    let mut out = Vec::new();
    while let (Some(key), Some(value)) = (items.next(), items.next()) {
        out.push((key, value));
    }
    out
}

/// A storage's persistent id: `('storage', torch.FloatStorage, key,
/// location, numel)`.
fn storage(id: Value) -> Result<Value, String> {
    let Value::Tuple(parts) = id else {
        return Err("a persistent id that is not a tuple".into());
    };
    match parts.as_slice() {
        [
            Value::Str(kind),
            Value::Global(_, class),
            Value::Str(key),
            _,
            Value::Int(numel),
        ] if kind == "storage" => {
            let dtype = match class.as_str() {
                "FloatStorage" => Some(Dtype::F32),
                "HalfStorage" => Some(Dtype::F16),
                "BFloat16Storage" => Some(Dtype::BF16),
                "DoubleStorage" => Some(Dtype::F64),
                "LongStorage" => Some(Dtype::I64),
                "IntStorage" => Some(Dtype::I32),
                "ByteStorage" => Some(Dtype::U8),
                "BoolStorage" => Some(Dtype::Bool),
                _ => None,
            };
            Ok(Value::Storage {
                dtype,
                key: key.clone(),
                numel: usize::try_from(*numel).map_err(|_| "a negative storage size")?,
            })
        }
        _ => Err("a persistent id not of a storage".into()),
    }
}

fn sizes(value: &Value) -> Result<Vec<usize>, String> {
    match value {
        Value::Tuple(items) | Value::List(items) => items
            .iter()
            .map(|item| match item {
                Value::Int(size) => {
                    usize::try_from(*size).map_err(|_| "a negative size".to_owned())
                }
                _ => Err("a size that is not an integer".to_owned()),
            })
            .collect(),
        _ => Err("sizes that are not a tuple".into()),
    }
}

/// What calling `callable` on `args` builds: tensors from storages, ordered
/// dictionaries, and opaque objects for anything else.
fn reduce(callable: Value, args: Value) -> Result<Value, String> {
    let Value::Global(module, name) = &callable else {
        return Ok(Value::Object);
    };
    let Value::Tuple(args) = args else {
        return Err(format!("{module}.{name} called on something not a tuple"));
    };
    match (module.as_str(), name.as_str()) {
        ("torch._utils", "_rebuild_tensor_v2" | "_rebuild_tensor") => {
            let [storage, offset, shape, strides, ..] = args.as_slice() else {
                return Err(format!("{name} with too few arguments"));
            };
            let Value::Storage { dtype, key, numel } = storage else {
                return Err(format!("{name} of something not a storage"));
            };
            let Value::Int(offset) = offset else {
                return Err(format!("{name} at an offset that is not an integer"));
            };
            let dtype = dtype.ok_or_else(|| {
                format!("storage {key} of a type diffract does not read")
            })?;
            Ok(Value::Tensor(Box::new(Stored {
                name: String::new(),
                dtype,
                shape: sizes(shape)?,
                strides: sizes(strides)?,
                offset: usize::try_from(*offset).map_err(|_| "a negative offset")?,
                key: key.clone(),
                numel: *numel,
            })))
        }
        ("torch._utils", "_rebuild_parameter") => {
            Ok(args.into_iter().next().ok_or("a parameter of nothing")?)
        }
        ("collections", "OrderedDict") => Ok(Value::Dict(Vec::new())),
        _ => Ok(Value::Object),
    }
}
