//! Decoding and encoding errors.

use crate::SegmentationType;

/// Why bytes are not a usable `splice_info_section`.
///
/// [`SpliceInfoSection::decode`](crate::SpliceInfoSection::decode) and
/// [`retime`](crate::retime) return it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// The data ended in the middle of a field.
    #[error("unexpected end of data: needed {needed} more bit(s) at bit offset {offset}")]
    Truncated {
        /// The bit offset of the read.
        offset: usize,
        /// How many more bits the field needed.
        needed: usize,
    },

    /// The data is shorter than the smallest `splice_info_section`: the
    /// header, the fixed fields, an empty descriptor loop, and the CRC.
    #[error("section too short: {got} bytes, need at least {min}")]
    SectionTooShort {
        /// The length given.
        got: usize,
        /// The minimum length.
        min: usize,
    },

    /// The `table_id` is not `0xFC`, so this is not a `splice_info_section`.
    #[error("invalid table_id 0x{0:02X}, expected 0xFC")]
    BadTableId(u8),

    /// The `section_length` field disagrees with the length of the data.
    #[error("section_length declares {declared} bytes, but the section has {actual}")]
    LengthMismatch {
        /// The length the header declares, header included.
        declared: usize,
        /// The length given.
        actual: usize,
    },

    /// `encrypted_packet` is set. The command and descriptors are then
    /// ciphertext, which beacon does not decrypt.
    #[error("encrypted sections are not supported (encrypted_packet = 1)")]
    Encrypted,

    /// `splice_command_length` is the `0xFFF` "unknown length" value and the
    /// command type is one beacon cannot decode, so nothing says where the
    /// command ends and the descriptor loop begins.
    #[error("cannot delimit command type 0x{0:02X} of unspecified length (0xFFF)")]
    UndelimitedCommand(u8),

    /// The trailing `CRC_32` does not match the section.
    #[error("CRC-32 mismatch: computed 0x{computed:08X}, stored 0x{stored:08X}")]
    CrcMismatch {
        /// The CRC of the section body.
        computed: u32,
        /// The CRC in its last four bytes.
        stored: u32,
    },
}

/// Why a [`SpliceInfoSection`](crate::SpliceInfoSection) cannot be encoded.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum EncodeError {
    /// A value, count, or length does not fit its field, such as a
    /// `pts_time` of 2³³ or more, or a descriptor body over 255 bytes.
    #[error("{field} is {value}, above its maximum of {max}")]
    Overflow {
        /// The field, by its name in ANSI/SCTE 35.
        field: &'static str,
        /// The value given.
        value: u64,
        /// The largest value the field holds.
        max: u64,
    },

    /// Sub-segment numbers were given for a segmentation type that does not
    /// carry them.
    #[error("{} (0x{:02X}) segmentation carries no sub-segments", .0, .0.raw())]
    SubSegment(SegmentationType),
}
