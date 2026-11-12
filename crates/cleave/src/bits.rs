//! A big-endian (MSB-first) bit reader with Exp-Golomb and AV1 `uvlc`
//! support, plus RBSP emulation-prevention removal: the primitives the
//! parameter-set, SEI, and OBU parsers are built on.

use std::borrow::Cow;

/// Reads bits MSB-first from a byte slice.
///
/// Every read is bounds-checked: a read past the end returns `None` instead of
/// panicking, so a truncated bitstream degrades gracefully.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Absolute bit position from the start of `data`.
    pos: usize,
}

impl<'a> BitReader<'a> {
    /// A reader over `data`, positioned at its first bit.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Bits not yet consumed.
    pub fn remaining(&self) -> usize {
        (self.data.len() * 8).saturating_sub(self.pos)
    }

    /// Reads one bit; `None` at the end of the data.
    pub fn read_bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos / 8)?;
        let shift = 7 - (self.pos % 8);
        self.pos += 1;
        Some(u32::from((byte >> shift) & 1))
    }

    /// Reads one bit as a flag.
    pub fn read_flag(&mut self) -> Option<bool> {
        Some(self.read_bit()? == 1)
    }

    /// Reads `n` (0 to 32) bits, MSB first; `None` if fewer remain.
    pub fn read_bits(&mut self, n: u32) -> Option<u32> {
        debug_assert!(n <= 32);
        Some(self.read_bits64(n)? as u32)
    }

    /// Reads `n` (0 to 64) bits, MSB first; `None` if fewer remain.
    pub fn read_bits64(&mut self, n: u32) -> Option<u64> {
        debug_assert!(n <= 64);
        if n as usize > self.remaining() {
            return None;
        }
        let mut value = 0u64;
        for _ in 0..n {
            value = (value << 1) | u64::from(self.read_bit()?);
        }
        Some(value)
    }

    /// Skips `n` bits; `None` if fewer remain.
    pub fn skip_bits(&mut self, n: u32) -> Option<()> {
        if n as usize > self.remaining() {
            return None;
        }
        self.pos += n as usize;
        Some(())
    }

    /// Reads an unsigned Exp-Golomb code, `ue(v)`.
    ///
    /// `None` on exhaustion, or on a malformed code with more than 31 leading
    /// zeros, which would overflow a `u32` (FFmpeg's `get_ue_golomb` guard).
    pub fn read_ue(&mut self) -> Option<u32> {
        let mut leading_zeros = 0u32;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
            if leading_zeros > 31 {
                return None;
            }
        }
        let suffix = self.read_bits(leading_zeros)?;
        // Computed in u64 so the 1 << 31 edge cannot overflow before the
        // subtraction.
        Some(((1u64 << leading_zeros) - 1 + u64::from(suffix)) as u32)
    }

    /// Reads a signed Exp-Golomb code, `se(v)`: the unsigned code `k` maps to
    /// `(-1)^(k+1) * ceil(k/2)`.
    pub fn read_se(&mut self) -> Option<i32> {
        let k = self.read_ue()?;
        let magnitude = k.div_ceil(2) as i32;
        Some(if k % 2 == 0 { -magnitude } else { magnitude })
    }

    /// Reads an AV1 variable-length code, `uvlc()`: 32 or more leading zeros
    /// saturate to `u32::MAX`, as the specification says.
    pub fn read_uvlc(&mut self) -> Option<u32> {
        let mut leading_zeros = 0u32;
        while self.read_bit()? == 0 {
            leading_zeros += 1;
        }
        if leading_zeros >= 32 {
            return Some(u32::MAX);
        }
        let value = self.read_bits(leading_zeros)?;
        Some(((1u64 << leading_zeros) - 1 + u64::from(value)) as u32)
    }
}

/// Removes RBSP emulation-prevention bytes: the `03` of every `00 00 03` is
/// dropped. `00 00 00` and `00 00 01` are left intact.
///
/// Borrows the input (zero-copy) when it holds no escapes, the common case.
pub fn remove_emulation_prevention(data: &[u8]) -> Cow<'_, [u8]> {
    let Some(first) = data.windows(3).position(|window| window == [0, 0, 3]) else {
        return Cow::Borrowed(data);
    };
    let mut out = Vec::with_capacity(data.len());
    out.extend_from_slice(&data[..first + 2]);
    let mut i = first + 3;
    while i < data.len() {
        if i + 2 < data.len() && data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 3 {
            out.extend_from_slice(&[0, 0]);
            i += 3;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_bits_msb_first() {
        let mut r = BitReader::new(&[0b1011_0010, 0b1100_0001]);
        assert_eq!(r.read_bit(), Some(1));
        assert_eq!(r.read_bits(3), Some(0b011));
        assert_eq!(r.read_bits(4), Some(0b0010));
        assert_eq!(r.read_bits(8), Some(0b1100_0001));
        assert_eq!(r.read_bit(), None);
    }

    #[test]
    fn reads_past_the_end_fail_without_moving() {
        let mut r = BitReader::new(&[0xFF]);
        assert_eq!(r.read_bits(9), None);
        assert_eq!(r.read_bits(8), Some(0xFF));
        assert_eq!(r.remaining(), 0);
        assert_eq!(r.skip_bits(1), None);
    }

    #[test]
    fn unsigned_exp_golomb() {
        // 1 -> 0; 010 -> 1; 011 -> 2; 00100 -> 3; 00111 -> 6
        let cases: &[(&[u8], u32)] = &[
            (&[0b1000_0000], 0),
            (&[0b0100_0000], 1),
            (&[0b0110_0000], 2),
            (&[0b0010_0000], 3),
            (&[0b0011_1000], 6),
        ];
        for &(bytes, want) in cases {
            assert_eq!(BitReader::new(bytes).read_ue(), Some(want), "{bytes:?}");
        }
    }

    #[test]
    fn signed_exp_golomb() {
        // ue k -> se: 0 -> 0, 1 -> +1, 2 -> -1, 3 -> +2, 4 -> -2
        let cases: &[(&[u8], i32)] = &[
            (&[0b1000_0000], 0),
            (&[0b0100_0000], 1),
            (&[0b0110_0000], -1),
            (&[0b0010_0000], 2),
            (&[0b0010_1000], -2),
        ];
        for &(bytes, want) in cases {
            assert_eq!(BitReader::new(bytes).read_se(), Some(want), "{bytes:?}");
        }
    }

    #[test]
    fn exp_golomb_overflow_is_rejected() {
        let data = [0u8, 0, 0, 0, 0b0000_1000];
        assert_eq!(BitReader::new(&data).read_ue(), None);
    }

    #[test]
    fn av1_uvlc() {
        assert_eq!(BitReader::new(&[0b1000_0000]).read_uvlc(), Some(0));
        assert_eq!(BitReader::new(&[0b0110_0000]).read_uvlc(), Some(2));
        let saturating = [0u8, 0, 0, 0, 0b1000_0000];
        assert_eq!(BitReader::new(&saturating).read_uvlc(), Some(u32::MAX));
    }

    #[test]
    fn emulation_prevention_removes_only_03() {
        assert_eq!(
            &*remove_emulation_prevention(&[0x00, 0x00, 0x03, 0x01]),
            &[0x00, 0x00, 0x01]
        );
        let intact = [0x00, 0x00, 0x00, 0x00, 0x00, 0x01];
        assert!(matches!(
            remove_emulation_prevention(&intact),
            Cow::Borrowed(_)
        ));
        let doubled = [0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0xAB];
        assert_eq!(
            &*remove_emulation_prevention(&doubled),
            &[0x00, 0x00, 0x00, 0x00, 0xAB]
        );
    }
}
