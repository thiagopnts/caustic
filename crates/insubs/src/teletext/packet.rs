//! Teletext packet addressing: recovering the magazine and packet (row) number
//! from the two Hamming 8/4 address bytes that prefix every packet
//! (EN 300 706 §9.3).

use super::hamming::decode_hamming_8_4;

/// The address of a teletext packet: which magazine it belongs to and which row
/// (packet number) it carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Address {
    /// Magazine number, 1–8 (the on-wire value 0 maps to 8).
    pub(crate) magazine: u8,
    /// Packet number 0–31. Rows 0–24 are display rows (0 is the header);
    /// 26–29 carry enhancement and page-function data; 30–31 are independent
    /// data lines.
    pub(crate) row: u8,
}

impl Address {
    /// Decodes the magazine/packet address from a packet's first two
    /// (Hamming 8/4) bytes, or [`None`] if either is uncorrectable.
    pub(crate) fn decode(b0: u8, b1: u8) -> Option<Address> {
        let lo = decode_hamming_8_4(b0)?;
        let hi = decode_hamming_8_4(b1)?;
        let addr = (hi << 4) | lo;
        let magazine = match addr & 0x07 {
            0 => 8,
            m => m,
        };
        Some(Address {
            magazine,
            row: (addr >> 3) & 0x1F,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HAMMING_8_4_ENCODE: [u8; 16] = [
        0x15, 0x02, 0x49, 0x5E, 0x64, 0x73, 0x38, 0x2F, 0xD0, 0xC7, 0x8C, 0x9B, 0xA1,
        0xB6, 0xFD, 0xEA,
    ];

    fn encode_address(magazine: u8, row: u8) -> (u8, u8) {
        let mag = if magazine == 8 { 0 } else { magazine };
        let addr = (mag & 0x07) | ((row & 0x1F) << 3);
        (
            HAMMING_8_4_ENCODE[(addr & 0x0F) as usize],
            HAMMING_8_4_ENCODE[((addr >> 4) & 0x0F) as usize],
        )
    }

    #[test]
    fn decodes_magazine_and_row() {
        for magazine in 1u8..=8 {
            for row in 0u8..=31 {
                let (b0, b1) = encode_address(magazine, row);
                let a = Address::decode(b0, b1).expect("valid address");
                assert_eq!(a.magazine, magazine, "magazine {magazine} row {row}");
                assert_eq!(a.row, row, "magazine {magazine} row {row}");
            }
        }
    }

    #[test]
    fn header_and_display_rows() {
        let (b0, b1) = encode_address(1, 0);
        assert_eq!(Address::decode(b0, b1).unwrap().row, 0);
        let (b0, b1) = encode_address(1, 20);
        assert_eq!(Address::decode(b0, b1).unwrap().row, 20);
        let (b0, b1) = encode_address(1, 26);
        assert_eq!(Address::decode(b0, b1).unwrap().row, 26);
    }
}
