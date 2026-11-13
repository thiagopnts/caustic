//! Protocol Buffers' wire format, as far as ONNX models need it: fields read
//! in place, and fields written.

/// A field of a message: its number and wire type, all of its bytes, and its
/// payload, the bytes after a length or the varint.
pub(crate) struct Field<'a> {
    pub(crate) number: u32,
    pub(crate) wire: u8,
    pub(crate) whole: &'a [u8],
    pub(crate) payload: &'a [u8],
}

/// The fields of a message, in order.
pub(crate) struct Fields<'a>(pub(crate) &'a [u8]);

impl<'a> Iterator for Fields<'a> {
    type Item = Result<Field<'a>, String>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.0.is_empty() {
            return None;
        }
        let field = (|| {
            let bytes = self.0;
            let mut at = 0;
            let key = varint(bytes, &mut at)?;
            let number =
                u32::try_from(key >> 3).map_err(|_| "a field number too large")?;
            let wire = (key & 7) as u8;
            let start = at;
            let payload = match wire {
                0 => {
                    varint(bytes, &mut at)?;
                    start..at
                }
                1 => start..start + 8,
                2 => {
                    let length = usize::try_from(varint(bytes, &mut at)?)
                        .map_err(|_| "a field too long")?;
                    at..at.checked_add(length).ok_or("a field too long")?
                }
                5 => start..start + 4,
                _ => return Err(format!("wire type {wire}")),
            };
            let end = payload.end;
            if end > bytes.len() {
                return Err("a message cut short".to_owned());
            }
            self.0 = &bytes[end..];
            Ok(Field {
                number,
                wire,
                whole: &bytes[..end],
                payload: &bytes[payload],
            })
        })();
        if field.is_err() {
            self.0 = &[];
        }
        Some(field)
    }
}

pub(crate) fn varint(bytes: &[u8], at: &mut usize) -> Result<u64, String> {
    let mut value = 0_u64;
    for shift in (0..64).step_by(7) {
        let byte = *bytes.get(*at).ok_or("a varint cut short")?;
        *at += 1;
        value |= u64::from(byte & 0x7f) << shift;
        if byte & 0x80 == 0 {
            return Ok(value);
        }
    }
    Err("a varint too long".into())
}

pub(crate) fn text(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|_| "a name that is not UTF-8".to_owned())
}

pub(crate) fn put_varint(out: &mut Vec<u8>, mut value: u64) {
    while value >= 0x80 {
        out.push((value as u8) | 0x80);
        value >>= 7;
    }
    out.push(value as u8);
}

/// A varint field: an `int32`, `int64`, or enum, negative ones as their
/// two's complement, as Protocol Buffers writes them.
pub(crate) fn put_varint_field(out: &mut Vec<u8>, number: u32, value: u64) {
    put_varint(out, u64::from(number) << 3);
    put_varint(out, value);
}

/// A length-delimited field: bytes, a string, or a message.
pub(crate) fn put_bytes(out: &mut Vec<u8>, number: u32, bytes: &[u8]) {
    put_varint(out, (u64::from(number) << 3) | 2);
    put_varint(out, bytes.len() as u64);
    out.extend_from_slice(bytes);
}

/// A 32-bit field: a `float`.
pub(crate) fn put_f32_field(out: &mut Vec<u8>, number: u32, value: f32) {
    put_varint(out, (u64::from(number) << 3) | 5);
    out.extend_from_slice(&value.to_le_bytes());
}
