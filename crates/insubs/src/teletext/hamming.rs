//! Error-protection codecs used by World System Teletext (ETSI EN 300 706 §8):
//! Hamming 8/4, Hamming 24/18, and the odd-parity guard on text bytes.
//!
//! All inputs are *logical* bytes — i.e. after the transport layer has reversed
//! the on-wire LSB-first bit order (see [`reverse_bits`]). In a logical byte a
//! text character occupies the low seven bits with odd parity in bit 7, and a
//! Hamming-24/18 triplet numbers transmission bit *N* (1-based) at bit `N-1` of
//! the little-endian 24-bit word `b0 | b1<<8 | b2<<16`.

/// Reverses the eight bits of `b` (bit 0 ↔ bit 7, bit 1 ↔ bit 6, …).
///
/// Teletext is transmitted LSB-first; DVB stores each byte MSB-first, so every
/// byte is bit-reversed once on entry to recover natural bit order.
#[must_use]
pub(crate) const fn reverse_bits(b: u8) -> u8 {
    b.reverse_bits()
}

/// Decodes a Hamming 8/4 protected byte to its 4-bit value, or [`None`] on an
/// uncorrectable error.
///
/// The byte must already be in logical order. Single-bit errors are silently
/// corrected; the table encodes EN 300 706 Table 8.
#[must_use]
pub(crate) const fn decode_hamming_8_4(b: u8) -> Option<u8> {
    let v = HAMMING_8_4_DECODE[b as usize];
    if v == 0xFF { None } else { Some(v) }
}

/// Decodes a Hamming 24/18 protected triplet (three logical bytes) to its
/// 18-bit payload, or [`None`] on an uncorrectable error.
///
/// Implements the extended Hamming(24,18) code of EN 300 706 §8.3: five check
/// bits at transmission positions 1, 2, 4, 8, 16 protect data positions 3, 5–7,
/// 9–15, 17–23, and position 24 is an overall parity bit. As with teletext
/// Hamming 8/4, every parity equation carries a leading `1` constant (so the
/// all-zero payload encodes to a non-zero codeword, `0x00_80_8B`); the decoder
/// folds that constant back in. A single-bit error is located by the syndrome
/// and corrected; a non-zero syndrome with clean overall parity is an
/// uncorrectable double error.
///
/// The 18 data bits are returned with D1 (position 3) as the least-significant
/// bit, matching the field layout used by packets 26/28/29.
#[must_use]
pub(crate) const fn decode_hamming_24_18(b0: u8, b1: u8, b2: u8) -> Option<u32> {
    let word = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);

    // Five Hamming check groups over positions 1..=23 (1-based). Group k
    // (weight 2^k) XORs every position whose 1-based index has bit k set, plus
    // the spec's leading `1`. A clean codeword yields an all-zero syndrome.
    let mut syndrome = 0u32;
    let mut k = 0;
    while k < 5 {
        let mut parity = 1u32;
        let mut pos = 1u32;
        while pos <= 23 {
            if (pos >> k) & 1 == 1 {
                parity ^= (word >> (pos - 1)) & 1;
            }
            pos += 1;
        }
        syndrome |= parity << k;
        k += 1;
    }

    // Overall parity (position 24) across all 24 bits, again including the
    // leading `1`. Clean ⇒ 0.
    let overall = (word.count_ones() & 1) ^ 1;

    let mut corrected = word;
    if syndrome != 0 {
        if overall == 0 {
            // Non-zero syndrome but clean overall parity ⇒ double-bit error.
            return None;
        }
        if syndrome <= 23 {
            corrected ^= 1 << (syndrome - 1);
        } else {
            // Syndrome 24..=31 names no real bit position ⇒ uncorrectable.
            return None;
        }
    }
    // syndrome == 0 with bad overall parity is an error confined to the
    // position-24 parity bit; the data is already correct.

    // Extract the 18 data bits (positions 3,5,6,7,9..15,17..23), D1 = LSB.
    let mut out = 0u32;
    let mut bit = 0;
    let mut i = 0;
    while i < 18 {
        let pos = DATA_POSITIONS_24_18[i];
        out |= ((corrected >> (pos - 1)) & 1) << bit;
        bit += 1;
        i += 1;
    }
    Some(out)
}

/// The 1-based transmission positions of the 18 data bits in a 24/18 triplet,
/// in payload order (D1 first).
const DATA_POSITIONS_24_18: [u32; 18] = [
    3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 18, 19, 20, 21, 22, 23,
];

/// Returns the seven payload bits of an odd-parity-protected text byte
/// (EN 300 706 §8.1), discarding the parity bit in bit 7.
///
/// A byte whose eight bits do not have odd parity is a detected (uncorrectable)
/// error; it is blanked to a space.
#[must_use]
pub(crate) const fn strip_parity(b: u8) -> u8 {
    if b.count_ones() % 2 == 1 {
        b & 0x7F
    } else {
        b' '
    }
}

/// Hamming 8/4 decode table, indexed by the logical (de-reversed) byte. Each
/// entry is the recovered 4-bit value, or `0xFF` for an uncorrectable error.
/// Mirrors EN 300 706 Table 8.
#[rustfmt::skip]
const HAMMING_8_4_DECODE: [u8; 256] = [
    0x01, 0xFF, 0x01, 0x01, 0xFF, 0x00, 0x01, 0xFF, 0xFF, 0x02, 0x01, 0xFF, 0x0A, 0xFF, 0xFF, 0x07,
    0xFF, 0x00, 0x01, 0xFF, 0x00, 0x00, 0xFF, 0x00, 0x06, 0xFF, 0xFF, 0x0B, 0xFF, 0x00, 0x03, 0xFF,
    0xFF, 0x0C, 0x01, 0xFF, 0x04, 0xFF, 0xFF, 0x07, 0x06, 0xFF, 0xFF, 0x07, 0xFF, 0x07, 0x07, 0x07,
    0x06, 0xFF, 0xFF, 0x05, 0xFF, 0x00, 0x0D, 0xFF, 0x06, 0x06, 0x06, 0xFF, 0x06, 0xFF, 0xFF, 0x07,
    0xFF, 0x02, 0x01, 0xFF, 0x04, 0xFF, 0xFF, 0x09, 0x02, 0x02, 0xFF, 0x02, 0xFF, 0x02, 0x03, 0xFF,
    0x08, 0xFF, 0xFF, 0x05, 0xFF, 0x00, 0x03, 0xFF, 0xFF, 0x02, 0x03, 0xFF, 0x03, 0xFF, 0x03, 0x03,
    0x04, 0xFF, 0xFF, 0x05, 0x04, 0x04, 0x04, 0xFF, 0xFF, 0x02, 0x0F, 0xFF, 0x04, 0xFF, 0xFF, 0x07,
    0xFF, 0x05, 0x05, 0x05, 0x04, 0xFF, 0xFF, 0x05, 0x06, 0xFF, 0xFF, 0x05, 0xFF, 0x0E, 0x03, 0xFF,
    0xFF, 0x0C, 0x01, 0xFF, 0x0A, 0xFF, 0xFF, 0x09, 0x0A, 0xFF, 0xFF, 0x0B, 0x0A, 0x0A, 0x0A, 0xFF,
    0x08, 0xFF, 0xFF, 0x0B, 0xFF, 0x00, 0x0D, 0xFF, 0xFF, 0x0B, 0x0B, 0x0B, 0x0A, 0xFF, 0xFF, 0x0B,
    0x0C, 0x0C, 0xFF, 0x0C, 0xFF, 0x0C, 0x0D, 0xFF, 0xFF, 0x0C, 0x0F, 0xFF, 0x0A, 0xFF, 0xFF, 0x07,
    0xFF, 0x0C, 0x0D, 0xFF, 0x0D, 0xFF, 0x0D, 0x0D, 0x06, 0xFF, 0xFF, 0x0B, 0xFF, 0x0E, 0x0D, 0xFF,
    0x08, 0xFF, 0xFF, 0x09, 0xFF, 0x09, 0x09, 0x09, 0xFF, 0x02, 0x0F, 0xFF, 0x0A, 0xFF, 0xFF, 0x09,
    0x08, 0x08, 0x08, 0xFF, 0x08, 0xFF, 0xFF, 0x09, 0x08, 0xFF, 0xFF, 0x0B, 0xFF, 0x0E, 0x03, 0xFF,
    0xFF, 0x0C, 0x0F, 0xFF, 0x04, 0xFF, 0xFF, 0x09, 0x0F, 0xFF, 0x0F, 0x0F, 0xFF, 0x0E, 0x0F, 0xFF,
    0x08, 0xFF, 0xFF, 0x05, 0xFF, 0x0E, 0x0D, 0xFF, 0xFF, 0x0E, 0x0F, 0xFF, 0x0E, 0x0E, 0xFF, 0x0E,
];

#[cfg(test)]
mod tests {
    use super::*;

    /// Re-encodes a nibble with Hamming 8/4 (EN 300 706 Table 8) for round-trip
    /// testing.
    const HAMMING_8_4_ENCODE: [u8; 16] = [
        0x15, 0x02, 0x49, 0x5E, 0x64, 0x73, 0x38, 0x2F, 0xD0, 0xC7, 0x8C, 0x9B, 0xA1,
        0xB6, 0xFD, 0xEA,
    ];

    #[test]
    fn hamming_8_4_round_trips_every_nibble() {
        for n in 0u8..16 {
            let enc = HAMMING_8_4_ENCODE[n as usize];
            assert_eq!(decode_hamming_8_4(enc), Some(n), "decode(encode({n}))");
        }
    }

    #[test]
    fn hamming_8_4_corrects_single_bit_errors() {
        for n in 0u8..16 {
            let enc = HAMMING_8_4_ENCODE[n as usize];
            for bit in 0..8 {
                assert_eq!(
                    decode_hamming_8_4(enc ^ (1 << bit)),
                    Some(n),
                    "single-bit error at {bit} of nibble {n}"
                );
            }
        }
    }

    /// Encodes an 18-bit payload into a Hamming 24/18 triplet, inverse of
    /// [`decode_hamming_24_18`], for round-trip testing. Uses the EN 300 706
    /// leading-`1` parity convention, so it reproduces real teletext codewords.
    fn encode_hamming_24_18(payload: u32) -> (u8, u8, u8) {
        let mut word = 0u32;
        // Place the 18 data bits.
        for (i, &pos) in DATA_POSITIONS_24_18.iter().enumerate() {
            word |= ((payload >> i) & 1) << (pos - 1);
        }
        // Compute the five check bits (positions 1,2,4,8,16) so each group's
        // parity over positions 1..=23, plus a leading 1, is zero.
        for k in 0..5u32 {
            let ppos = 1u32 << k; // 1,2,4,8,16
            let mut parity = 1u32;
            for pos in 1u32..=23 {
                if pos != ppos && (pos >> k) & 1 == 1 {
                    parity ^= (word >> (pos - 1)) & 1;
                }
            }
            word |= parity << (ppos - 1);
        }
        // Overall parity at position 24, including the leading 1.
        let overall = (word.count_ones() & 1) ^ 1;
        word |= overall << 23;
        (word as u8, (word >> 8) as u8, (word >> 16) as u8)
    }

    #[test]
    fn hamming_24_18_round_trips() {
        for &payload in &[0u32, 0x3FFFF, 0x12345, 0x2AAAA, 0x15555, 1, 0x20000] {
            let (b0, b1, b2) = encode_hamming_24_18(payload);
            assert_eq!(
                decode_hamming_24_18(b0, b1, b2),
                Some(payload),
                "round-trip payload {payload:#x}"
            );
        }
    }

    /// EN 300 706 codewords use the leading-`1` parity convention.
    #[test]
    fn hamming_24_18_canonical_vectors() {
        assert_eq!(decode_hamming_24_18(0x8B, 0x80, 0x00), Some(0x00000));
        assert_eq!(decode_hamming_24_18(0x74, 0x7F, 0xFF), Some(0x3FFFF));
        assert_eq!(decode_hamming_24_18(0x59, 0xAA, 0xD5), Some(0x2AAAA));
        assert_eq!(decode_hamming_24_18(0x2F, 0xB4, 0x24), Some(0x12345));
        // The all-zero payload must encode to the non-zero canonical codeword.
        assert_eq!(encode_hamming_24_18(0x00000), (0x8B, 0x80, 0x00));
    }

    #[test]
    fn hamming_24_18_corrects_single_bit_errors() {
        let payload = 0x12345;
        let (b0, b1, b2) = encode_hamming_24_18(payload);
        let base = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
        for bit in 0..24 {
            let w = base ^ (1 << bit);
            assert_eq!(
                decode_hamming_24_18(w as u8, (w >> 8) as u8, (w >> 16) as u8),
                Some(payload),
                "single-bit error at {bit}"
            );
        }
    }

    #[test]
    fn hamming_24_18_rejects_double_bit_errors() {
        let payload = 0x12345;
        let (b0, b1, b2) = encode_hamming_24_18(payload);
        let base = (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16);
        // Flip two data-carrying bits: detectable but uncorrectable.
        let w = base ^ 0b101_0000; // positions 5 and 7 (data bits)
        assert_eq!(
            decode_hamming_24_18(w as u8, (w >> 8) as u8, (w >> 16) as u8),
            None
        );
    }

    #[test]
    fn parity_helpers() {
        assert_eq!(strip_parity(0xC1), 0x41); // 'A' carried with odd parity
        assert_eq!(strip_parity(0x20), 0x20); // space: one bit set, odd parity
        // A byte that fails odd parity is a detected error → blanked to space.
        assert_eq!(strip_parity(0x41), b' '); // bare 'A' has even parity
    }
}
