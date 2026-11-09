//! MPEG-2 systems CRC-32 (polynomial `0x04C11DB7`, MSB-first).
//!
//! PSI sections (PAT, PMT, …) carry a trailing CRC computed over the entire
//! section including the four CRC bytes themselves, so a valid section CRCs to
//! zero. See ISO/IEC 13818-1 Annex B.

/// Builds the byte-indexed CRC lookup table at compile time.
const fn build_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut crc = (i as u32) << 24;
        let mut j = 0;
        while j < 8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
            j += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

static CRC32_TABLE: [u32; 256] = build_table();

/// Computes the MPEG-2 CRC-32 over `data`.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(name = "crc32", level = "trace", skip_all, fields(bytes = data.len()))
)]
pub(crate) fn compute(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        let idx = ((crc >> 24) as u8) ^ b;
        crc = (crc << 8) ^ CRC32_TABLE[idx as usize];
    }
    crc
}

/// Returns `true` if `data` is a PSI section with a valid trailing CRC-32.
///
/// A correct section (including its 4 CRC bytes) computes to zero.
pub(crate) fn is_valid(data: &[u8]) -> bool {
    data.len() >= 4 && compute(data) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_crc_is_init_value() {
        // CRC of nothing is the initial register value.
        assert_eq!(compute(&[]), 0xFFFF_FFFF);
    }

    #[test]
    fn appending_crc_makes_section_crc_to_zero() {
        // The defining property: a section followed by its own CRC verifies to 0.
        let payload = [0x00u8, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00];
        let crc = compute(&payload);
        let mut section = payload.to_vec();
        section.extend_from_slice(&crc.to_be_bytes());
        assert!(is_valid(&section));
    }

    #[test]
    fn corrupting_a_byte_fails_verification() {
        let payload = [0x00u8, 0xB0, 0x0D, 0x00, 0x01, 0xC1, 0x00, 0x00];
        let crc = compute(&payload);
        let mut section = payload.to_vec();
        section.extend_from_slice(&crc.to_be_bytes());
        section[2] ^= 0xFF;
        assert!(!is_valid(&section));
    }

    #[test]
    fn too_short_is_invalid() {
        assert!(!is_valid(&[0, 0, 0]));
    }
}
