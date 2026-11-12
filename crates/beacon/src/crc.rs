//! The MPEG-2 systems CRC-32: polynomial `0x04C11DB7`, MSB first, initial
//! value `0xFFFFFFFF`, no final XOR (ISO/IEC 13818-1 Annex B).
//!
//! A `splice_info_section` ends with a `CRC_32` over everything before it.

const fn table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static TABLE: [u32; 256] = table();

/// The CRC-32 of `data`.
pub(crate) fn compute(data: &[u8]) -> u32 {
    data.iter().fold(0xFFFF_FFFF, |crc, &byte| {
        (crc << 8) ^ TABLE[usize::from((crc >> 24) as u8 ^ byte)]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vector() {
        // The canonical check string; MPEG-2 CRC-32 = 0x0376E6E7.
        assert_eq!(compute(b"123456789"), 0x0376_E6E7);
        assert_eq!(compute(&[]), 0xFFFF_FFFF);
    }

    #[test]
    fn data_followed_by_its_crc_computes_to_zero() {
        let mut section = vec![0xFC, 0x30, 0x27, 0x00, 0x00, 0x00, 0x00, 0x00];
        let crc = compute(&section);
        section.extend_from_slice(&crc.to_be_bytes());
        assert_eq!(compute(&section), 0);
        section[2] ^= 0xFF;
        assert_ne!(compute(&section), 0);
    }
}
