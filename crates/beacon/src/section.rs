//! The `splice_info_section`, SCTE-35's outermost structure, and retiming
//! one in place.

use crate::bits::{BitReader, BitWriter};
use crate::command::{self, SPLICE_INSERT, SPLICE_NULL, SpliceCommand, TIME_SIGNAL};
use crate::descriptor::{self, SpliceDescriptor};
use crate::{EncodeError, Error, crc};

/// `table_id` of a `splice_info_section`.
const TABLE_ID: u8 = 0xFC;
/// Bytes from `protocol_version` through `splice_command_type`.
const FIXED_HEADER_BYTES: usize = 11;
/// Where the splice command starts: the 3-byte prefix plus the fixed header.
const COMMAND_OFFSET: usize = 3 + FIXED_HEADER_BYTES;
/// The `splice_command_length` that leaves the length unspecified.
const UNSPECIFIED_COMMAND_LENGTH: u16 = 0xFFF;
/// The width of the trailing `CRC_32`.
const CRC_LEN: usize = 4;
/// The smallest section: prefix, fixed header, `descriptor_loop_length`, and
/// CRC.
const MIN_SECTION_LEN: usize = COMMAND_OFFSET + 2 + CRC_LEN;
/// The largest `section_length` an MPEG-2 private section may declare.
const MAX_SECTION_LENGTH: usize = 4093;
/// The modulus of the 33-bit, 90 kHz PTS clock.
pub(crate) const PTS_MODULUS: u64 = 1 << 33;

/// A decoded SCTE-35 `splice_info_section`.
///
/// Decode one with [`decode`](Self::decode) and write it back with
/// [`encode`](Self::encode). The default is a `splice_null` heartbeat with
/// no SAP type, no adjustment, and the `0xFFF` tier.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpliceInfoSection {
    /// `sap_type` (2 bits): the stream access point type of the splice
    /// point, 0 to 2 for SAP types 1 to 3, or 3 when not specified.
    pub sap_type: u8,
    /// `pts_adjustment` (33 bits): 90 kHz ticks to add, modulo 2³³, to every
    /// `pts_time` in the section to get its splice time.
    pub pts_adjustment: u64,
    /// `tier` (12 bits): the authorization tier, or `0xFFF` for none.
    pub tier: u16,
    /// The splice command.
    pub command: SpliceCommand,
    /// The descriptor loop.
    pub descriptors: Vec<SpliceDescriptor>,
}

impl Default for SpliceInfoSection {
    fn default() -> Self {
        Self {
            sap_type: 3,
            pts_adjustment: 0,
            tier: 0xFFF,
            command: SpliceCommand::Null,
            descriptors: Vec::new(),
        }
    }
}

impl SpliceInfoSection {
    /// Decodes one whole `splice_info_section`, from `table_id` through
    /// `CRC_32`.
    ///
    /// Fails on a length that disagrees with `section_length`, a `table_id`
    /// other than `0xFC`, a bad CRC, an encrypted section, truncated fields,
    /// or an unknown command of unspecified length. Never panics.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            name = "scte35_decode",
            skip_all,
            fields(bytes = data.len())
        )
    )]
    pub fn decode(data: &[u8]) -> Result<Self, Error> {
        check(data)?;
        let mut r = BitReader::new(data);
        r.skip(8 + 1 + 1)?; // table_id, section_syntax_indicator, private_indicator
        let sap_type = r.read(2)? as u8;
        r.skip(12 + 8)?; // section_length, protocol_version
        if r.read_bit()? {
            return Err(Error::Encrypted);
        }
        r.skip(6)?; // encryption_algorithm
        let pts_adjustment = r.read(33)?;
        r.skip(8)?; // cw_index
        let tier = r.read(12)? as u16;
        let command_length = r.read(12)? as u16;
        let command_type = r.read(8)? as u8;
        debug_assert_eq!(r.bit_pos(), COMMAND_OFFSET * 8);

        let body_end = data.len() - CRC_LEN;
        let (command, command_end) = if command_length == UNSPECIFIED_COMMAND_LENGTH {
            if !matches!(command_type, SPLICE_NULL | SPLICE_INSERT | TIME_SIGNAL) {
                return Err(Error::UndelimitedCommand(command_type));
            }
            let (command, len) =
                command::decode(command_type, &data[COMMAND_OFFSET..body_end])?;
            (command, COMMAND_OFFSET + len)
        } else {
            let end = COMMAND_OFFSET + usize::from(command_length);
            let Some(region) = data[..body_end].get(COMMAND_OFFSET..end) else {
                return Err(Error::Truncated {
                    offset: COMMAND_OFFSET * 8,
                    needed: (end - body_end) * 8,
                });
            };
            (command::decode(command_type, region)?.0, end)
        };

        // descriptor_loop_length follows the command, before the CRC.
        let loop_start = command_end + 2;
        if loop_start > body_end {
            return Err(Error::Truncated {
                offset: command_end * 8,
                needed: (loop_start - body_end) * 8,
            });
        }
        let loop_length = usize::from(u16::from_be_bytes([
            data[command_end],
            data[command_end + 1],
        ]));
        // A loop length that runs into the CRC is clamped to the section.
        let loop_end = loop_start.saturating_add(loop_length).min(body_end);
        let descriptors = descriptor::decode_loop(&data[loop_start..loop_end]);

        Ok(Self {
            sap_type,
            pts_adjustment,
            tier,
            command,
            descriptors,
        })
    }

    /// Encodes the section, `CRC_32` included.
    ///
    /// `cw_index` is written as 0, and reserved bits and compliance flags as
    /// 1s, so re-encoding a decoded section reproduces it apart from those.
    /// Fails when a value does not fit its field, or the section would
    /// exceed the 4,096 bytes a section may span.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            level = "trace",
            name = "scte35_encode",
            skip_all,
            fields(
                command = self.command.command_type(),
                descriptors = self.descriptors.len()
            )
        )
    )]
    pub fn encode(&self) -> Result<Vec<u8>, EncodeError> {
        let command = self.command.encode_body()?;
        let mut descriptors = BitWriter::with_capacity(64);
        for descriptor in &self.descriptors {
            descriptor.encode(&mut descriptors)?;
        }
        let descriptors = descriptors.into_bytes();

        // section_length counts everything after itself.
        let section_length =
            FIXED_HEADER_BYTES + command.len() + 2 + descriptors.len() + CRC_LEN;
        if section_length > MAX_SECTION_LENGTH {
            return Err(EncodeError::Overflow {
                field: "section_length",
                value: section_length as u64,
                max: MAX_SECTION_LENGTH as u64,
            });
        }

        let mut w = BitWriter::with_capacity(3 + section_length);
        w.write(8, u64::from(TABLE_ID));
        w.write_bit(false); // section_syntax_indicator
        w.write_bit(false); // private_indicator
        w.write_field("sap_type", 2, u64::from(self.sap_type))?;
        w.write(12, section_length as u64);
        w.write(8, 0); // protocol_version
        w.write_bit(false); // encrypted_packet
        w.write(6, 0); // encryption_algorithm
        w.write_field("pts_adjustment", 33, self.pts_adjustment)?;
        w.write(8, 0); // cw_index
        w.write_field("tier", 12, u64::from(self.tier))?;
        // The section limit keeps the command well under the 0xFFF that
        // would leave its length unspecified.
        w.write(12, command.len() as u64);
        w.write(8, u64::from(self.command.command_type()));
        w.write_bytes(&command);
        w.write(16, descriptors.len() as u64);
        w.write_bytes(&descriptors);
        let crc = crc::compute(w.as_bytes());
        w.write(32, u64::from(crc));
        Ok(w.into_bytes())
    }

    /// When the command splices the whole program, on the program clock: its
    /// `pts_time` plus `pts_adjustment`, modulo 2³³, in 90 kHz ticks.
    ///
    /// `None` for commands without one, such as immediate splices and
    /// `splice_null`.
    pub fn splice_time(&self) -> Option<u64> {
        let pts_time = self.command.pts_time()?;
        Some(pts_time.wrapping_add(self.pts_adjustment) % PTS_MODULUS)
    }
}

impl TryFrom<&[u8]> for SpliceInfoSection {
    type Error = Error;

    fn try_from(data: &[u8]) -> Result<Self, Error> {
        Self::decode(data)
    }
}

/// Moves every splice time in an encoded `section` by `ticks` of the 90 kHz
/// clock: adds `ticks` to `pts_adjustment`, modulo 2³³, and rewrites
/// `CRC_32`.
///
/// Shifting a stream's timestamps by `ticks` and its cues with this keeps
/// each cue on the frames it points at. Nothing else is decoded or
/// rewritten, so encrypted sections work too: `pts_adjustment` and `CRC_32`
/// are in the clear. A section that is malformed or fails its CRC is left
/// untouched.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(
        level = "trace",
        name = "scte35_retime",
        skip_all,
        fields(bytes = section.len(), ticks = ticks)
    )
)]
pub fn retime(section: &mut [u8], ticks: i64) -> Result<(), Error> {
    check(section)?;
    let shift = ticks.rem_euclid(PTS_MODULUS as i64) as u64;
    let adjustment = (pts_adjustment(section) + shift) % PTS_MODULUS;
    // pts_adjustment is the last bit of byte 4 and all of bytes 5 to 8.
    section[4] = (section[4] & 0xFE) | (adjustment >> 32) as u8;
    section[5..9].copy_from_slice(&(adjustment as u32).to_be_bytes());
    let body = section.len() - CRC_LEN;
    let crc = crc::compute(&section[..body]);
    section[body..].copy_from_slice(&crc.to_be_bytes());
    Ok(())
}

/// The `pts_adjustment` of a checked section.
fn pts_adjustment(section: &[u8]) -> u64 {
    let low = u32::from_be_bytes([section[5], section[6], section[7], section[8]]);
    (u64::from(section[4] & 1) << 32) | u64::from(low)
}

/// Checks that `data` is one whole `splice_info_section` with a valid CRC.
fn check(data: &[u8]) -> Result<(), Error> {
    if data.len() < MIN_SECTION_LEN {
        return Err(Error::SectionTooShort {
            got: data.len(),
            min: MIN_SECTION_LEN,
        });
    }
    if data[0] != TABLE_ID {
        return Err(Error::BadTableId(data[0]));
    }
    let declared = 3 + usize::from(u16::from_be_bytes([data[1], data[2]]) & 0x0FFF);
    if declared != data.len() {
        return Err(Error::LengthMismatch {
            declared,
            actual: data.len(),
        });
    }
    let (body, stored) = data.split_at(data.len() - CRC_LEN);
    let stored = u32::from_be_bytes([stored[0], stored[1], stored[2], stored[3]]);
    let computed = crc::compute(body);
    if computed != stored {
        return Err(Error::CrcMismatch { computed, stored });
    }
    Ok(())
}
