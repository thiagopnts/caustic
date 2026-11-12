//! SEI messages, and the payloads read from them: SMPTE clock timestamps,
//! ATSC A/53 caption data, and recovery points.
//!
//! The message syntax is shared by H.264 and H.265. Pass [`messages`] an SEI
//! NAL's RBSP: the bytes after the NAL header, emulation prevention removed.

use crate::bits::BitReader;

/// `pic_timing`, which carries H.264 clock timestamps.
pub const PIC_TIMING: u32 = 1;
/// `user_data_registered_itu_t_t35`, which carries A/53 captions.
pub const USER_DATA_REGISTERED: u32 = 4;
/// `user_data_unregistered`, identified by a UUID.
pub const USER_DATA_UNREGISTERED: u32 = 5;
/// `recovery_point`: decoding can start here.
pub const RECOVERY_POINT: u32 = 6;
/// H.265 `time_code`.
pub const TIME_CODE: u32 = 136;

/// One SEI message.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Message<'a> {
    /// The payload type.
    pub payload_type: u32,
    /// The payload bytes.
    pub payload: &'a [u8],
}

/// The messages of an SEI RBSP.
pub fn messages(rbsp: &[u8]) -> Messages<'_> {
    Messages { rbsp, pos: 0 }
}

/// Iterator over the messages of an SEI RBSP; see [`messages`]. It stops at
/// the trailing bits, or at the first truncated message.
#[derive(Clone, Debug)]
pub struct Messages<'a> {
    rbsp: &'a [u8],
    pos: usize,
}

impl Messages<'_> {
    /// Reads an `ff`-extended value: the type or size of a message.
    fn extended(&mut self) -> Option<u32> {
        let mut value = 0u32;
        loop {
            let byte = *self.rbsp.get(self.pos)?;
            self.pos += 1;
            value = value.checked_add(u32::from(byte))?;
            if byte != 0xFF {
                return Some(value);
            }
        }
    }
}

impl<'a> Iterator for Messages<'a> {
    type Item = Message<'a>;

    fn next(&mut self) -> Option<Message<'a>> {
        // rbsp_trailing_bits: a lone 0x80 ends the message loop.
        if self.rbsp.get(self.pos..)? == [0x80] {
            return None;
        }
        let payload_type = self.extended()?;
        let size = self.extended()? as usize;
        let payload = self.rbsp.get(self.pos..self.pos.checked_add(size)?)?;
        self.pos += size;
        Some(Message {
            payload_type,
            payload,
        })
    }
}

/// A clock timestamp, as H.264 `pic_timing`, H.265 `time_code`, and AV1
/// timecode metadata carry it.
///
/// A partial timestamp leaves out its hours, then minutes, then seconds,
/// meaning they did not change; [`complete`](Self::complete) fills them in.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct ClockTimestamp {
    /// The frame number within the second.
    pub frames: u16,
    /// Seconds, when present.
    pub seconds: Option<u8>,
    /// Minutes, when present.
    pub minutes: Option<u8>,
    /// Hours, when present.
    pub hours: Option<u8>,
    /// Whether the count skips labels, as drop-frame timecode does: a
    /// dropping `counting_type` with `cnt_dropped_flag` set, the way FFmpeg
    /// reads it.
    pub drop_frame: bool,
    /// Whether the count jumped since the previous timestamp.
    pub discontinuity: bool,
}

impl ClockTimestamp {
    /// This timestamp with the fields it leaves out taken from `previous`.
    pub fn complete(self, previous: Option<ClockTimestamp>) -> ClockTimestamp {
        let previous = previous.unwrap_or_default();
        Self {
            seconds: self.seconds.or(previous.seconds),
            minutes: self.minutes.or(previous.minutes),
            hours: self.hours.or(previous.hours),
            ..self
        }
    }

    /// The label `(hours, minutes, seconds, frames)`, when every field is
    /// present.
    pub fn label(self) -> Option<(u8, u8, u8, u16)> {
        Some((self.hours?, self.minutes?, self.seconds?, self.frames))
    }
}

/// Reads the part of a clock timestamp the three syntaxes share, from
/// `counting_type` through the hours; `frame_bits` is 8 in H.264 and 9 in
/// H.265 and AV1.
pub(crate) fn counted_timestamp(
    r: &mut BitReader,
    frame_bits: u32,
) -> Option<ClockTimestamp> {
    let counting_type = r.read_bits(5)?;
    let full = r.read_flag()?;
    let discontinuity = r.read_flag()?;
    let dropped = r.read_flag()?;
    let mut timestamp = ClockTimestamp {
        frames: r.read_bits(frame_bits)? as u16,
        drop_frame: dropped && (2..=6).contains(&counting_type),
        discontinuity,
        ..ClockTimestamp::default()
    };
    if full {
        timestamp.seconds = Some(r.read_bits(6)? as u8);
        timestamp.minutes = Some(r.read_bits(6)? as u8);
        timestamp.hours = Some(r.read_bits(5)? as u8);
    } else if r.read_flag()? {
        timestamp.seconds = Some(r.read_bits(6)? as u8);
        if r.read_flag()? {
            timestamp.minutes = Some(r.read_bits(6)? as u8);
            if r.read_flag()? {
                timestamp.hours = Some(r.read_bits(5)? as u8);
            }
        }
    }
    Some(timestamp)
}

/// Reads an H.265 `time_code` payload: its first clock timestamp.
pub fn time_code(payload: &[u8]) -> Option<ClockTimestamp> {
    let mut r = BitReader::new(payload);
    let count = r.read_bits(2)?;
    for _ in 0..count {
        if !r.read_flag()? {
            continue;
        }
        r.skip_bits(1)?; // units_field_based_flag
        return counted_timestamp(&mut r, 9);
    }
    None
}

/// ATSC's `user_identifier` for A/53 user data, "GA94".
const GA94: [u8; 4] = *b"GA94";

/// The A/53 `cc_data` triplets in an ITU-T T.35 payload, country code first:
/// the payload of a `user_data_registered_itu_t_t35` SEI message, or of an
/// AV1 ITU-T T.35 metadata OBU. `None` unless it carries captions.
pub fn a53_cc_data(payload: &[u8]) -> Option<&[u8]> {
    // itu_t_t35_country_code (0xB5, United States), then the ATSC
    // provider_code 0x0031.
    let rest = match payload {
        [0xB5, 0x00, 0x31, rest @ ..] => rest,
        _ => return None,
    };
    // user_identifier "GA94", then user_data_type_code 3: cc_data().
    let cc_data = rest.strip_prefix(&GA94)?.strip_prefix(&[0x03])?;
    let (&flags, cc_data) = cc_data.split_first()?;
    let process_cc_data = flags & 0x40 != 0;
    let count = usize::from(flags & 0x1F);
    // One reserved byte (em_data), then three bytes per caption pair.
    let triplets = cc_data.get(1..1 + 3 * count)?;
    process_cc_data.then_some(triplets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_walk_extended_types_and_sizes() {
        // Type 5 of 3 bytes, then type 255 + 1 = 256 of 1 byte, then trailing bits.
        let rbsp = [5, 3, 0xAA, 0xBB, 0xCC, 0xFF, 1, 1, 0x11, 0x80];
        let all: Vec<_> = messages(&rbsp).collect();
        assert_eq!(
            all,
            [
                Message {
                    payload_type: 5,
                    payload: &[0xAA, 0xBB, 0xCC]
                },
                Message {
                    payload_type: 256,
                    payload: &[0x11]
                },
            ]
        );
    }

    #[test]
    fn messages_stop_at_a_truncated_payload() {
        let rbsp = [4, 10, 0xB5];
        assert_eq!(messages(&rbsp).count(), 0);
    }

    #[test]
    fn partial_timestamps_take_what_they_leave_out() {
        let full = ClockTimestamp {
            frames: 3,
            seconds: Some(59),
            minutes: Some(59),
            hours: Some(0),
            ..ClockTimestamp::default()
        };
        let partial = ClockTimestamp {
            frames: 4,
            seconds: Some(59),
            ..ClockTimestamp::default()
        };
        assert_eq!(partial.label(), None);
        assert_eq!(partial.complete(Some(full)).label(), Some((0, 59, 59, 4)));
    }

    #[test]
    fn a53_payloads_yield_their_triplets() {
        let mut payload = vec![0xB5, 0x00, 0x31];
        payload.extend_from_slice(b"GA94");
        payload.extend_from_slice(&[0x03, 0x40 | 2, 0xFF]);
        payload.extend_from_slice(&[0xFC, 0x94, 0x2C, 0xFD, 0x80, 0x80, 0xFF]);
        assert_eq!(
            a53_cc_data(&payload),
            Some(&[0xFC, 0x94, 0x2C, 0xFD, 0x80, 0x80][..])
        );

        // Not ATSC, not cc_data, or not meant to be processed: no captions.
        assert_eq!(a53_cc_data(&[0xB5, 0x00, 0x2F, 0, 0]), None);
        let mut unprocessed = payload.clone();
        unprocessed[8] = 2;
        assert_eq!(a53_cc_data(&unprocessed), None);
    }
}
