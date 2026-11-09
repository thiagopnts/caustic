//! Error type for the low-level section/packet parsers.

/// An error from one of the low-level parsing functions ([`parse_packet`],
/// [`parse_pes`], [`parse_pat_section`], [`parse_pmt_section`]).
///
/// The streaming [`Demuxer`] never surfaces these — it silently skips packets
/// and sections that fail to parse, exactly as a real-world receiver tolerates
/// corruption in a transport stream. They are returned only by the public
/// parser functions, which are useful on their own and in tests.
///
/// [`parse_packet`]: crate::parse_packet
/// [`parse_pes`]: crate::parse_pes
/// [`parse_pat_section`]: crate::parse_pat_section
/// [`parse_pmt_section`]: crate::parse_pmt_section
/// [`Demuxer`]: crate::Demuxer
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ParseError {
    /// A transport packet was not exactly 188 bytes.
    #[error("transport packet has wrong size: {got} bytes, expected {expected}")]
    PacketSize {
        /// The size that was supplied.
        got: usize,
        /// The required size (188).
        expected: usize,
    },

    /// The packet did not begin with the 0x47 sync byte.
    #[error("invalid sync byte 0x{0:02X}, expected 0x47")]
    SyncByte(u8),

    /// A PES packet was shorter than the 6-byte minimum header.
    #[error("PES packet too short: {0} bytes")]
    PesTooShort(usize),

    /// The PES packet did not begin with the 0x00_00_01 start-code prefix.
    #[error("invalid PES start code")]
    PesStartCode,

    /// A PSI payload was empty (not even a pointer field).
    #[error("PSI payload too short")]
    PsiTooShort,

    /// The PSI pointer field pointed past the end of the payload.
    #[error("PSI pointer field out of range")]
    PsiPointerOutOfRange,

    /// A PSI section was shorter than the minimum for its table type.
    #[error("{table} section too short")]
    SectionTooShort {
        /// The table being parsed ("PAT" or "PMT").
        table: &'static str,
    },

    /// A PSI section's trailing CRC-32 did not verify.
    #[error("{table} section CRC-32 mismatch")]
    CrcMismatch {
        /// The table being parsed ("PAT" or "PMT").
        table: &'static str,
    },
}
