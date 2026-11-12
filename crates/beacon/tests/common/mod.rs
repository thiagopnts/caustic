//! Helpers shared by the integration tests: hex, an independent CRC, and a
//! raw section builder for inputs the encoder never produces, such as
//! legacy lengths and malformed descriptors.

#![allow(dead_code)]

/// `s` as bytes, two hex digits each.
pub fn hex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// `bytes` as lowercase hex.
pub fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The MPEG-2 CRC-32, bit by bit, independent of the crate's table.
pub fn mpeg2_crc(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Rewrites the trailing CRC of an assembled section.
pub fn fix_crc(section: &mut [u8]) {
    let n = section.len();
    let crc = mpeg2_crc(&section[..n - 4]);
    section[n - 4..].copy_from_slice(&crc.to_be_bytes());
}

/// Whether `section` ends with a valid CRC.
pub fn crc_ok(section: &[u8]) -> bool {
    mpeg2_crc(section) == 0
}

/// An MSB-first bit accumulator for hand-built fields.
#[derive(Default)]
pub struct Bits {
    data: Vec<u8>,
    nbits: usize,
}

impl Bits {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn bit(&mut self, value: bool) {
        if self.nbits.is_multiple_of(8) {
            self.data.push(0);
        }
        if value {
            self.data[self.nbits / 8] |= 1 << (7 - self.nbits % 8);
        }
        self.nbits += 1;
    }

    pub fn put(&mut self, n: u32, value: u64) {
        for i in (0..n).rev() {
            self.bit((value >> i) & 1 != 0);
        }
    }

    pub fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.put(8, u64::from(byte));
        }
    }

    pub fn finish(self) -> Vec<u8> {
        self.data
    }
}

/// A whole `splice_info_section` with a valid CRC, from raw parts, with
/// `splice_command_length` set independently of the command, so it can be
/// the legacy `0xFFF`.
pub fn raw_section(
    pts_adjustment: u64,
    splice_command_length: u16,
    splice_command_type: u8,
    command: &[u8],
    descriptors: &[u8],
) -> Vec<u8> {
    let section_length = 11 + command.len() + 2 + descriptors.len() + 4;
    let mut b = Bits::new();
    b.put(8, 0xFC); // table_id
    b.bit(false); // section_syntax_indicator
    b.bit(false); // private_indicator
    b.put(2, 3); // sap_type
    b.put(12, section_length as u64);
    b.put(8, 0); // protocol_version
    b.bit(false); // encrypted_packet
    b.put(6, 0); // encryption_algorithm
    b.put(33, pts_adjustment);
    b.put(8, 0); // cw_index
    b.put(12, 0xFFF); // tier
    b.put(12, u64::from(splice_command_length));
    b.put(8, u64::from(splice_command_type));
    b.bytes(command);
    b.put(16, descriptors.len() as u64);
    b.bytes(descriptors);

    let mut out = b.finish();
    let crc = mpeg2_crc(&out);
    out.extend_from_slice(&crc.to_be_bytes());
    out
}

/// A `time_signal()` body: one byte without a time, five with one.
pub fn time_signal_body(pts: Option<u64>) -> Vec<u8> {
    let mut b = Bits::new();
    match pts {
        Some(pts) => {
            b.bit(true);
            b.put(6, 0x3F);
            b.put(33, pts);
        }
        None => {
            b.bit(false);
            b.put(7, 0x7F);
        }
    }
    b.finish()
}

/// A section carrying a `time_signal` at `pts` and `descriptors`, raw.
pub fn time_signal(pts: u64, descriptors: &[u8]) -> Vec<u8> {
    let command = time_signal_body(Some(pts));
    raw_section(0, command.len() as u16, 0x06, &command, descriptors)
}

/// A descriptor: `tag`, length, and `body`.
pub fn descriptor(tag: u8, body: &[u8]) -> Vec<u8> {
    [&[tag, body.len() as u8][..], body].concat()
}
