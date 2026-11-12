//! MSB-first bit reading and writing.
//!
//! SCTE-35 packs its fields without byte alignment: a 33-bit PTS, a 40-bit
//! duration, single-bit flags. The reader is strict: reading past the end is
//! [`Error::Truncated`], never zeros, so a truncated section is rejected
//! instead of decoding into invented fields. The writer checks that every
//! value fits its field, so encoding never truncates one silently.

use crate::{EncodeError, Error};

/// Reads up to 64 bits at a time, most significant bit first.
pub(crate) struct BitReader<'a> {
    data: &'a [u8],
    /// The position in bits from the start of `data`.
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    /// Bits not read yet.
    pub(crate) fn remaining_bits(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.bit_pos)
    }

    /// The position in bits.
    pub(crate) fn bit_pos(&self) -> usize {
        self.bit_pos
    }

    fn need(&self, n: usize) -> Result<(), Error> {
        let remaining = self.remaining_bits();
        if remaining < n {
            return Err(Error::Truncated {
                offset: self.bit_pos,
                needed: n - remaining,
            });
        }
        Ok(())
    }

    /// Reads `n` bits (`0..=64`) into the low bits of a `u64`.
    pub(crate) fn read(&mut self, n: u32) -> Result<u64, Error> {
        debug_assert!(n <= 64);
        let n = n as usize;
        self.need(n)?;
        let mut value: u64 = 0;
        let mut got = 0;
        while got < n {
            let available = 8 - self.bit_pos % 8;
            let take = available.min(n - got);
            let byte = u64::from(self.data[self.bit_pos / 8]);
            let bits = (byte >> (available - take)) & ((1 << take) - 1);
            value = (value << take) | bits;
            self.bit_pos += take;
            got += take;
        }
        Ok(value)
    }

    /// Reads one bit.
    pub(crate) fn read_bit(&mut self) -> Result<bool, Error> {
        Ok(self.read(1)? != 0)
    }

    /// Skips `n` bits.
    pub(crate) fn skip(&mut self, n: usize) -> Result<(), Error> {
        self.need(n)?;
        self.bit_pos += n;
        Ok(())
    }

    /// The next `n` whole bytes. Only valid at a byte boundary, which every
    /// byte string in SCTE-35 starts on.
    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8], Error> {
        debug_assert_eq!(self.bit_pos % 8, 0, "bytes requires byte alignment");
        self.need(n.saturating_mul(8))?;
        let start = self.bit_pos / 8;
        self.bit_pos += n * 8;
        Ok(&self.data[start..start + n])
    }
}

/// Accumulates bits, most significant bit first.
pub(crate) struct BitWriter {
    data: Vec<u8>,
    /// Bits written so far.
    bit_pos: usize,
}

impl BitWriter {
    pub(crate) fn with_capacity(bytes: usize) -> Self {
        Self {
            data: Vec::with_capacity(bytes),
            bit_pos: 0,
        }
    }

    /// Writes one bit.
    pub(crate) fn write_bit(&mut self, value: bool) {
        if self.bit_pos.is_multiple_of(8) {
            self.data.push(0);
        }
        if value {
            self.data[self.bit_pos / 8] |= 1 << (7 - self.bit_pos % 8);
        }
        self.bit_pos += 1;
    }

    /// Writes the low `n` bits (`0..=64`) of `value`, for constants and
    /// values whose type already bounds them.
    pub(crate) fn write(&mut self, n: u32, value: u64) {
        for i in (0..n).rev() {
            self.write_bit((value >> i) & 1 != 0);
        }
    }

    /// Writes `value` into the `n`-bit field `field`, or fails if it does
    /// not fit.
    pub(crate) fn write_field(
        &mut self,
        field: &'static str,
        n: u32,
        value: u64,
    ) -> Result<(), EncodeError> {
        debug_assert!((1..=64).contains(&n));
        let max = u64::MAX >> (64 - n);
        if value > max {
            return Err(EncodeError::Overflow { field, value, max });
        }
        self.write(n, value);
        Ok(())
    }

    /// Writes the length `len` into the `n`-bit field `field`, or fails if
    /// it does not fit.
    pub(crate) fn write_len(
        &mut self,
        field: &'static str,
        n: u32,
        len: usize,
    ) -> Result<(), EncodeError> {
        self.write_field(field, n, len as u64)
    }

    /// Appends whole bytes. Only valid at a byte boundary.
    pub(crate) fn write_bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.bit_pos % 8, 0, "write_bytes requires byte alignment");
        self.data.extend_from_slice(bytes);
        self.bit_pos += bytes.len() * 8;
    }

    /// The bytes written so far; whole at a byte boundary.
    pub(crate) fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// The bytes written.
    pub(crate) fn into_bytes(self) -> Vec<u8> {
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_single_bits_msb_first() {
        let mut r = BitReader::new(&[0xA5]); // 1010_0101
        for want in [true, false, true, false, false, true, false, true] {
            assert_eq!(r.read_bit().unwrap(), want);
        }
        assert_eq!(r.remaining_bits(), 0);
    }

    #[test]
    fn reads_across_byte_boundaries() {
        let mut r = BitReader::new(&[0xAB, 0xCD]);
        assert_eq!(r.read(12).unwrap(), 0xABC);
        assert_eq!(r.read(4).unwrap(), 0xD);
    }

    #[test]
    fn reads_33_and_40_bit_fields() {
        let mut r = BitReader::new(&[0xFF, 0xFF, 0xFF, 0xFF, 0x80]);
        assert_eq!(r.read(33).unwrap(), 0x1_FFFF_FFFF);
        let mut r = BitReader::new(&[0x12, 0x34, 0x56, 0x78, 0x9A]);
        assert_eq!(r.read(40).unwrap(), 0x12_3456_789A);
    }

    #[test]
    fn reading_past_the_end_is_truncated_and_does_not_advance() {
        let mut r = BitReader::new(&[0xFF]);
        assert_eq!(
            r.read(9),
            Err(Error::Truncated {
                offset: 0,
                needed: 1
            })
        );
        assert_eq!(r.read(8).unwrap(), 0xFF);
        assert!(r.skip(1).is_err());
    }

    #[test]
    fn byte_strings_are_bounded() {
        let mut r = BitReader::new(&[1, 2, 3]);
        r.skip(8).unwrap();
        assert_eq!(r.bytes(2).unwrap(), &[2, 3]);
        assert!(r.bytes(1).is_err());
        assert!(BitReader::new(&[]).bytes(usize::MAX).is_err());
    }

    #[test]
    fn writes_multibit_fields_then_pads() {
        let mut w = BitWriter::with_capacity(5);
        w.write(1, 1);
        w.write(6, 0x3F);
        w.write(33, 900_000);
        assert_eq!(w.into_bytes(), vec![0xFE, 0x00, 0x0D, 0xBB, 0xA0]);
    }

    #[test]
    fn checked_fields_reject_values_that_do_not_fit() {
        let mut w = BitWriter::with_capacity(8);
        w.write_field("pts_time", 33, (1 << 33) - 1).unwrap();
        assert_eq!(
            w.write_field("pts_time", 33, 1 << 33),
            Err(EncodeError::Overflow {
                field: "pts_time",
                value: 1 << 33,
                max: (1 << 33) - 1,
            })
        );
        assert_eq!(w.as_bytes().len(), 5, "a rejected field writes nothing");
        assert!(w.write_len("descriptor_length", 8, 256).is_err());
    }

    #[test]
    fn writer_and_reader_agree() {
        let mut w = BitWriter::with_capacity(8);
        w.write(8, 0xFC);
        w.write_bit(false);
        w.write_bit(true);
        w.write(2, 3);
        w.write(12, 0x123);
        w.write(33, 900_000);
        w.write(7, 0);
        let bytes = w.into_bytes();

        let mut r = BitReader::new(&bytes);
        assert_eq!(r.read(8).unwrap(), 0xFC);
        assert!(!r.read_bit().unwrap());
        assert!(r.read_bit().unwrap());
        assert_eq!(r.read(2).unwrap(), 3);
        assert_eq!(r.read(12).unwrap(), 0x123);
        assert_eq!(r.read(33).unwrap(), 900_000);
        assert_eq!(r.bit_pos(), 57);
    }
}
