//! Splice commands: what a `splice_info_section` signals.
//!
//! `splice_null`, `splice_insert`, and `time_signal` are modelled field for
//! field. Any other command type is kept verbatim as
//! [`SpliceCommand::Unknown`], so a section still round-trips.

use crate::bits::{BitReader, BitWriter};
use crate::{EncodeError, Error};

pub(crate) const SPLICE_NULL: u8 = 0x00;
pub(crate) const SPLICE_INSERT: u8 = 0x05;
pub(crate) const TIME_SIGNAL: u8 = 0x06;

/// The `splice_command` of a [`SpliceInfoSection`](crate::SpliceInfoSection).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SpliceCommand {
    /// `splice_null()`: a heartbeat without data (type `0x00`).
    Null,
    /// `splice_insert()`: a splice out of or back into the network feed
    /// (type `0x05`).
    Insert(SpliceInsert),
    /// `time_signal()`: a time on the program clock, usually described by
    /// segmentation descriptors (type `0x06`).
    TimeSignal(SpliceTime),
    /// A command type beacon does not decode, kept as its raw body so it
    /// re-encodes unchanged.
    Unknown {
        /// The `splice_command_type`.
        command_type: u8,
        /// The command body, without its type and length.
        data: Vec<u8>,
    },
}

impl SpliceCommand {
    /// The `splice_command_type`.
    pub const fn command_type(&self) -> u8 {
        match self {
            Self::Null => SPLICE_NULL,
            Self::Insert(_) => SPLICE_INSERT,
            Self::TimeSignal(_) => TIME_SIGNAL,
            Self::Unknown { command_type, .. } => *command_type,
        }
    }

    /// The time this command splices the whole program at, on the program
    /// clock and before `pts_adjustment`: a `time_signal`'s time, or a
    /// scheduled program `splice_insert`'s.
    pub fn pts_time(&self) -> Option<u64> {
        match self {
            Self::TimeSignal(time) => time.pts_time,
            Self::Insert(SpliceInsert {
                splice:
                    Some(Splice {
                        mode: SpliceMode::Program(time),
                        ..
                    }),
                ..
            }) => time.pts_time,
            _ => None,
        }
    }

    /// The command body: the bytes between `splice_command_type` and
    /// `descriptor_loop_length`.
    pub(crate) fn encode_body(&self) -> Result<Vec<u8>, EncodeError> {
        let mut w = BitWriter::with_capacity(32);
        match self {
            Self::Null => {}
            Self::Insert(insert) => insert.encode(&mut w)?,
            Self::TimeSignal(time) => time.encode(&mut w)?,
            Self::Unknown { data, .. } => w.write_bytes(data),
        }
        Ok(w.into_bytes())
    }
}

/// Decodes a command of `command_type` from `data`, returning it and the
/// bytes it spans, which delimit it when `splice_command_length` is the
/// unknown-length value.
///
/// `data` is the command for an explicit length, and runs to the CRC
/// otherwise. Unknown command types take all of it.
pub(crate) fn decode(
    command_type: u8,
    data: &[u8],
) -> Result<(SpliceCommand, usize), Error> {
    let mut r = BitReader::new(data);
    let command = match command_type {
        SPLICE_NULL => SpliceCommand::Null,
        SPLICE_INSERT => SpliceCommand::Insert(SpliceInsert::decode(&mut r)?),
        TIME_SIGNAL => SpliceCommand::TimeSignal(SpliceTime::decode(&mut r)?),
        command_type => {
            log::debug!("SCTE-35 command type 0x{command_type:02X} kept verbatim");
            let data = data.to_vec();
            let len = data.len();
            return Ok((SpliceCommand::Unknown { command_type, data }, len));
        }
    };
    // Every modelled command ends on a byte boundary.
    Ok((command, r.bit_pos().div_ceil(8)))
}

/// `splice_time()`: a time on the program's 33-bit, 90 kHz PTS clock, before
/// the section's `pts_adjustment`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpliceTime {
    /// `pts_time`, or `None` when `time_specified_flag` is clear.
    pub pts_time: Option<u64>,
}

impl SpliceTime {
    /// A specified time, `pts_time` ticks of the 90 kHz program clock.
    pub const fn at(pts_time: u64) -> Self {
        Self {
            pts_time: Some(pts_time),
        }
    }

    fn decode(r: &mut BitReader) -> Result<Self, Error> {
        let pts_time = if r.read_bit()? {
            r.skip(6)?;
            Some(r.read(33)?)
        } else {
            r.skip(7)?;
            None
        };
        Ok(Self { pts_time })
    }

    fn encode(&self, w: &mut BitWriter) -> Result<(), EncodeError> {
        match self.pts_time {
            Some(pts) => {
                w.write_bit(true); // time_specified_flag
                w.write(6, 0x3F);
                w.write_field("pts_time", 33, pts)
            }
            None => {
                w.write_bit(false);
                w.write(7, 0x7F);
                Ok(())
            }
        }
    }
}

/// `break_duration()`: how long a break lasts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BreakDuration {
    /// `auto_return`: the splice returns to the network by itself once
    /// `duration` has passed.
    pub auto_return: bool,
    /// The duration, in 90 kHz ticks (33 bits).
    pub duration: u64,
}

impl BreakDuration {
    fn decode(r: &mut BitReader) -> Result<Self, Error> {
        let auto_return = r.read_bit()?;
        r.skip(6)?;
        let duration = r.read(33)?;
        Ok(Self {
            auto_return,
            duration,
        })
    }

    fn encode(&self, w: &mut BitWriter) -> Result<(), EncodeError> {
        w.write_bit(self.auto_return);
        w.write(6, 0x3F);
        w.write_field("break_duration", 33, self.duration)
    }
}

/// `splice_insert()`: a splice out of the network feed into a break, or
/// back.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SpliceInsert {
    /// `splice_event_id`.
    pub event_id: u32,
    /// The splice, or `None` when this message cancels event `event_id`
    /// (`splice_event_cancel_indicator`).
    pub splice: Option<Splice>,
}

/// What a `splice_insert` that is not a cancellation signals.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Splice {
    /// `out_of_network_indicator`: `true` splices out of the network feed,
    /// into a break; `false` returns to it.
    pub out_of_network: bool,
    /// What splices, and when.
    pub mode: SpliceMode,
    /// `break_duration()`, when `duration_flag` is set.
    pub break_duration: Option<BreakDuration>,
    /// `unique_program_id`.
    pub unique_program_id: u16,
    /// `avail_num`: this avail's number, or 0 when unused.
    pub avail_num: u8,
    /// `avails_expected`: how many avails the break holds, or 0 when unused.
    pub avails_expected: u8,
}

/// What a [`Splice`] splices, and when: `program_splice_flag` and
/// `splice_immediate_flag`, with the times they call for.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum SpliceMode {
    /// The whole program, as soon as possible.
    #[default]
    ProgramImmediate,
    /// The whole program, at a time.
    Program(SpliceTime),
    /// The components listed by `component_tag`, as soon as possible.
    ComponentsImmediate(Vec<u8>),
    /// The components listed by `component_tag`, each at its own time.
    Components(Vec<(u8, SpliceTime)>),
}

impl SpliceInsert {
    fn decode(r: &mut BitReader) -> Result<Self, Error> {
        let event_id = r.read(32)? as u32;
        let cancel = r.read_bit()?;
        r.skip(7)?;
        if cancel {
            return Ok(Self {
                event_id,
                splice: None,
            });
        }

        let out_of_network = r.read_bit()?;
        let program = r.read_bit()?;
        let has_duration = r.read_bit()?;
        let immediate = r.read_bit()?;
        r.skip(4)?; // event_id_compliance_flag, reserved
        let mode = match (program, immediate) {
            (true, true) => SpliceMode::ProgramImmediate,
            (true, false) => SpliceMode::Program(SpliceTime::decode(r)?),
            (false, true) => {
                let count = r.read(8)?;
                let tags = (0..count).map(|_| Ok(r.read(8)? as u8));
                SpliceMode::ComponentsImmediate(tags.collect::<Result<_, Error>>()?)
            }
            (false, false) => {
                let count = r.read(8)?;
                let components =
                    (0..count).map(|_| Ok((r.read(8)? as u8, SpliceTime::decode(r)?)));
                SpliceMode::Components(components.collect::<Result<_, Error>>()?)
            }
        };
        let break_duration = if has_duration {
            Some(BreakDuration::decode(r)?)
        } else {
            None
        };
        let splice = Splice {
            out_of_network,
            mode,
            break_duration,
            unique_program_id: r.read(16)? as u16,
            avail_num: r.read(8)? as u8,
            avails_expected: r.read(8)? as u8,
        };
        Ok(Self {
            event_id,
            splice: Some(splice),
        })
    }

    fn encode(&self, w: &mut BitWriter) -> Result<(), EncodeError> {
        w.write(32, u64::from(self.event_id));
        w.write_bit(self.splice.is_none()); // splice_event_cancel_indicator
        w.write(7, 0x7F);
        let Some(splice) = &self.splice else {
            return Ok(());
        };

        let (program, immediate) = match &splice.mode {
            SpliceMode::ProgramImmediate => (true, true),
            SpliceMode::Program(_) => (true, false),
            SpliceMode::ComponentsImmediate(_) => (false, true),
            SpliceMode::Components(_) => (false, false),
        };
        w.write_bit(splice.out_of_network);
        w.write_bit(program);
        w.write_bit(splice.break_duration.is_some()); // duration_flag
        w.write_bit(immediate);
        w.write_bit(true); // event_id_compliance_flag
        w.write(3, 0x7);
        match &splice.mode {
            SpliceMode::ProgramImmediate => {}
            SpliceMode::Program(time) => time.encode(w)?,
            SpliceMode::ComponentsImmediate(tags) => {
                w.write_len("component_count", 8, tags.len())?;
                for &tag in tags {
                    w.write(8, u64::from(tag));
                }
            }
            SpliceMode::Components(components) => {
                w.write_len("component_count", 8, components.len())?;
                for (tag, time) in components {
                    w.write(8, u64::from(*tag));
                    time.encode(w)?;
                }
            }
        }
        if let Some(duration) = &splice.break_duration {
            duration.encode(w)?;
        }
        w.write(16, u64::from(splice.unique_program_id));
        w.write(8, u64::from(splice.avail_num));
        w.write(8, u64::from(splice.avails_expected));
        Ok(())
    }
}
