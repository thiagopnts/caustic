//! AV1: OBUs in the low-overhead bitstream format, sequence headers (profile,
//! level, tier, bit depth, chroma, maximum frame size, timing), key frames,
//! the codec string, and metadata OBUs carrying timecode or ITU-T T.35
//! payloads; plus the start code format of AV1's MPEG-2 TS carriage.

use crate::bits::{BitReader, remove_emulation_prevention};
use crate::sei::{ClockTimestamp, counted_timestamp};

/// Sequence header OBU.
pub const OBU_SEQUENCE_HEADER: u8 = 1;
/// Temporal delimiter OBU: it begins each temporal unit.
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
/// Frame header OBU.
pub const OBU_FRAME_HEADER: u8 = 3;
/// Tile group OBU.
pub const OBU_TILE_GROUP: u8 = 4;
/// Metadata OBU.
pub const OBU_METADATA: u8 = 5;
/// Frame OBU: a frame header and its tile group.
pub const OBU_FRAME: u8 = 6;
/// Redundant frame header OBU.
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
/// Tile list OBU.
pub const OBU_TILE_LIST: u8 = 8;
/// Padding OBU.
pub const OBU_PADDING: u8 = 15;

/// `METADATA_TYPE_ITUT_T35`.
pub const METADATA_ITUT_T35: u64 = 4;
/// `METADATA_TYPE_TIMECODE`.
pub const METADATA_TIMECODE: u64 = 5;

/// One OBU.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Obu<'a> {
    /// `obu_type`.
    pub obu_type: u8,
    /// `temporal_id`, or 0 without an extension header.
    pub temporal_id: u8,
    /// `spatial_id`, or 0 without an extension header.
    pub spatial_id: u8,
    /// The whole OBU: header, size field, and payload.
    pub bytes: &'a [u8],
    /// The payload.
    pub payload: &'a [u8],
}

/// Reads the OBU at the start of `data`. `None` when `data` ends first, or
/// the OBU is malformed: the forbidden bit set, or a size beyond 2³² − 1.
///
/// An OBU without `obu_size` runs to the end of `data`.
pub fn parse_obu(data: &[u8]) -> Option<Obu<'_>> {
    let Extent::Whole { len, payload } = extent(data) else {
        return None;
    };
    let (temporal_id, spatial_id) = match data[0] & 0x04 {
        0 => (0, 0),
        _ => (data[1] >> 5, (data[1] >> 3) & 0x03),
    };
    Some(Obu {
        obu_type: (data[0] >> 3) & 0x0F,
        temporal_id,
        spatial_id,
        bytes: &data[..len],
        payload: &data[payload..len],
    })
}

/// The OBUs of a low-overhead bitstream, until the first that is truncated or
/// malformed.
pub fn obus(data: &[u8]) -> Obus<'_> {
    Obus { data }
}

/// Iterator over the OBUs of a low-overhead bitstream; see [`obus`].
#[derive(Clone, Debug)]
pub struct Obus<'a> {
    data: &'a [u8],
}

impl<'a> Iterator for Obus<'a> {
    type Item = Obu<'a>;

    fn next(&mut self) -> Option<Obu<'a>> {
        let obu = parse_obu(self.data)?;
        self.data = &self.data[obu.bytes.len()..];
        Some(obu)
    }
}

/// How much of a buffer the OBU at its start takes.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Extent {
    /// The OBU is `len` bytes long, with its payload from `payload`.
    Whole { len: usize, payload: usize },
    /// The buffer ends first. `len` is the OBU's length, once its size field
    /// has been read.
    Partial { len: Option<usize> },
    /// The OBU is malformed.
    Invalid,
}

pub(crate) fn extent(data: &[u8]) -> Extent {
    let Some(&header) = data.first() else {
        return Extent::Partial { len: None };
    };
    if header & 0x80 != 0 {
        return Extent::Invalid; // obu_forbidden_bit
    }
    let header_len = 1 + usize::from(header & 0x04 != 0);
    if data.len() < header_len {
        return Extent::Partial { len: None };
    }
    if header & 0x02 == 0 {
        return Extent::Whole {
            len: data.len(),
            payload: header_len,
        };
    }
    match leb128(&data[header_len..]) {
        Leb128::Value(size, size_len) => {
            let payload = header_len + size_len;
            let Some(len) = usize::try_from(size)
                .ok()
                .and_then(|n| n.checked_add(payload))
            else {
                return Extent::Invalid;
            };
            if data.len() < len {
                Extent::Partial { len: Some(len) }
            } else {
                Extent::Whole { len, payload }
            }
        }
        Leb128::Partial => Extent::Partial { len: None },
        Leb128::Invalid => Extent::Invalid,
    }
}

enum Leb128 {
    /// The value and the bytes it took.
    Value(u64, usize),
    Partial,
    Invalid,
}

/// Reads `leb128()`: at most eight bytes, with a value below 2³².
fn leb128(data: &[u8]) -> Leb128 {
    let mut value = 0u64;
    for (i, &byte) in data.iter().take(8).enumerate() {
        value |= u64::from(byte & 0x7F) << (7 * i);
        if byte & 0x80 == 0 {
            return if value <= u64::from(u32::MAX) {
                Leb128::Value(value, i + 1)
            } else {
                Leb128::Invalid
            };
        }
    }
    if data.len() >= 8 {
        Leb128::Invalid
    } else {
        Leb128::Partial
    }
}

/// The decoded fields of a sequence header OBU.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct SequenceHeader {
    /// `seq_profile`: 0 Main, 1 High, 2 Professional.
    pub profile: u8,
    /// `still_picture`.
    pub still_picture: bool,
    /// `reduced_still_picture_header`.
    pub reduced_still_picture_header: bool,
    /// `seq_level_idx[0]`.
    pub level: u8,
    /// `seq_tier[0]`: 0 Main, 1 High.
    pub tier: u8,
    /// `initial_display_delay_minus_1[0]`, when present.
    pub initial_display_delay_minus_1: Option<u8>,
    /// `num_units_in_display_tick`, or 0 without timing information.
    pub num_units_in_display_tick: u32,
    /// `time_scale`, or 0 without timing information.
    pub time_scale: u32,
    /// Display ticks per picture, when every picture lasts the same:
    /// `num_ticks_per_picture_minus_1 + 1`.
    pub ticks_per_picture: Option<u32>,
    /// `max_frame_width_minus_1 + 1`.
    pub max_frame_width: u32,
    /// `max_frame_height_minus_1 + 1`.
    pub max_frame_height: u32,
    /// `BitDepth`: 8, 10, or 12.
    pub bit_depth: u8,
    /// `mono_chrome`.
    pub monochrome: bool,
    /// `subsampling_x`.
    pub subsampling_x: bool,
    /// `subsampling_y`.
    pub subsampling_y: bool,
    /// `chroma_sample_position`.
    pub chroma_sample_position: u8,
}

impl SequenceHeader {
    /// Parses a sequence header OBU's payload. `None` when it is too short.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "av1_sequence_header", level = "trace", skip_all, fields(bytes = payload.len()))
    )]
    pub fn parse(payload: &[u8]) -> Option<Self> {
        let mut r = BitReader::new(payload);
        let mut seq = Self {
            profile: r.read_bits(3)? as u8,
            still_picture: r.read_flag()?,
            reduced_still_picture_header: r.read_flag()?,
            ..Self::default()
        };
        if seq.reduced_still_picture_header {
            seq.level = r.read_bits(5)? as u8;
        } else {
            let mut buffer_delay_len = 0;
            let mut decoder_model = false;
            if r.read_flag()? {
                // timing_info()
                seq.num_units_in_display_tick = r.read_bits(32)?;
                seq.time_scale = r.read_bits(32)?;
                if r.read_flag()? {
                    seq.ticks_per_picture = Some(r.read_uvlc()?.saturating_add(1));
                }
                decoder_model = r.read_flag()?;
                if decoder_model {
                    // decoder_model_info()
                    buffer_delay_len = r.read_bits(5)? + 1;
                    r.skip_bits(32 + 5 + 5)?;
                }
            }
            let initial_display_delay = r.read_flag()?;
            let operating_points = r.read_bits(5)? + 1;
            for i in 0..operating_points {
                r.skip_bits(12)?; // operating_point_idc
                let level = r.read_bits(5)? as u8;
                let tier = if level > 7 { r.read_bits(1)? as u8 } else { 0 };
                if decoder_model && r.read_flag()? {
                    // operating_parameters_info()
                    r.skip_bits(2 * buffer_delay_len + 1)?;
                }
                let mut delay = None;
                if initial_display_delay && r.read_flag()? {
                    delay = Some(r.read_bits(4)? as u8);
                }
                if i == 0 {
                    (seq.level, seq.tier, seq.initial_display_delay_minus_1) =
                        (level, tier, delay);
                }
            }
        }
        let width_bits = r.read_bits(4)? + 1;
        let height_bits = r.read_bits(4)? + 1;
        seq.max_frame_width = r.read_bits(width_bits)? + 1;
        seq.max_frame_height = r.read_bits(height_bits)? + 1;
        if !seq.reduced_still_picture_header && r.read_flag()? {
            // frame_id_numbers_present_flag
            r.skip_bits(4 + 3)?;
        }
        r.skip_bits(3)?; // use_128x128_superblock, filter intra, intra edge
        if !seq.reduced_still_picture_header {
            r.skip_bits(4)?; // interintra, masked, warped motion, dual filter
            let order_hint = r.read_flag()?;
            if order_hint {
                r.skip_bits(2)?; // enable_jnt_comp, enable_ref_frame_mvs
            }
            let screen_content_tools = if r.read_flag()? { 2 } else { r.read_bits(1)? };
            if screen_content_tools > 0 && !r.read_flag()? {
                r.skip_bits(1)?; // seq_force_integer_mv
            }
            if order_hint {
                r.skip_bits(3)?; // order_hint_bits_minus_1
            }
        }
        r.skip_bits(3)?; // enable_superres, enable_cdef, enable_restoration
        seq.color_config(&mut r)?;
        Some(seq)
    }

    /// Parses `color_config()`: bit depth, chroma format and position.
    fn color_config(&mut self, r: &mut BitReader) -> Option<()> {
        let high_bitdepth = r.read_flag()?;
        self.bit_depth = match (self.profile, high_bitdepth) {
            (2, true) if r.read_flag()? => 12,
            (_, true) => 10,
            (_, false) => 8,
        };
        self.monochrome = self.profile != 1 && r.read_flag()?;
        let (mut primaries, mut transfer, mut matrix) = (2, 2, 2);
        if r.read_flag()? {
            primaries = r.read_bits(8)?;
            transfer = r.read_bits(8)?;
            matrix = r.read_bits(8)?;
        }
        if self.monochrome {
            (self.subsampling_x, self.subsampling_y) = (true, true);
            return Some(());
        }
        // BT.709 primaries, sRGB transfer, identity matrix: 4:4:4, full range.
        if (primaries, transfer, matrix) == (1, 13, 0) {
            return Some(());
        }
        r.skip_bits(1)?; // color_range
        (self.subsampling_x, self.subsampling_y) = match self.profile {
            0 => (true, true),
            1 => (false, false),
            _ if self.bit_depth == 12 => {
                let x = r.read_flag()?;
                (x, x && r.read_flag()?)
            }
            _ => (true, false),
        };
        if self.subsampling_x && self.subsampling_y {
            self.chroma_sample_position = r.read_bits(2)? as u8;
        }
        Some(())
    }

    /// The picture rate the timing information signals, as `(frames,
    /// seconds)`: `time_scale / (num_units_in_display_tick ×
    /// ticks_per_picture)`, one tick per picture when pictures vary.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        let seconds = self
            .num_units_in_display_tick
            .checked_mul(self.ticks_per_picture.unwrap_or(1))?;
        (self.time_scale > 0 && seconds > 0).then_some((self.time_scale, seconds))
    }

    /// The codec string from the AV1 ISOBMFF binding, such as
    /// `av01.0.04M.08`.
    pub fn codec_string(&self) -> String {
        let tier = if self.tier == 1 { 'H' } else { 'M' };
        format!(
            "av01.{}.{:02}{}.{:02}",
            self.profile, self.level, tier, self.bit_depth
        )
    }
}

/// Whether a frame header OBU or frame OBU payload starts a key frame. A
/// frame that shows an existing frame is not one, whatever it shows.
pub fn is_key_frame(frame_header: &[u8], sequence: &SequenceHeader) -> Option<bool> {
    if sequence.reduced_still_picture_header {
        return Some(true);
    }
    let mut r = BitReader::new(frame_header);
    if r.read_flag()? {
        return Some(false); // show_existing_frame
    }
    Some(r.read_bits(2)? == 0) // frame_type == KEY_FRAME
}

/// A metadata OBU's content.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum Metadata<'a> {
    /// `METADATA_TYPE_TIMECODE`.
    Timecode(ClockTimestamp),
    /// `METADATA_TYPE_ITUT_T35`: the payload from the country code on,
    /// trailing bits removed, as [`a53_cc_data`](crate::sei::a53_cc_data)
    /// takes it.
    ItuTT35(&'a [u8]),
    /// Any other type, unparsed.
    Other {
        /// `metadata_type`.
        metadata_type: u64,
        /// The payload after the type, trailing bits included.
        payload: &'a [u8],
    },
}

/// Reads a metadata OBU's payload.
pub fn metadata(payload: &[u8]) -> Option<Metadata<'_>> {
    let Leb128::Value(metadata_type, len) = leb128(payload) else {
        return None;
    };
    let body = &payload[len..];
    Some(match metadata_type {
        METADATA_TIMECODE => {
            Metadata::Timecode(counted_timestamp(&mut BitReader::new(body), 9)?)
        }
        METADATA_ITUT_T35 => Metadata::ItuTT35(without_trailing_bits(body)),
        _ => Metadata::Other {
            metadata_type,
            payload: body,
        },
    })
}

/// A byte-aligned payload without its `trailing_bits()`: the last nonzero
/// byte, `0x80`, and any zeros after it.
fn without_trailing_bits(body: &[u8]) -> &[u8] {
    match body.iter().rposition(|&byte| byte != 0) {
        Some(last) if body[last] == 0x80 => &body[..last],
        Some(last) => &body[..=last],
        None => &[],
    }
}

/// Converts OBUs in the start code format of AOM's "Carriage of AV1 in
/// MPEG-2 TS" to the low-overhead format: start codes and emulation
/// prevention bytes are removed, and every OBU gets an `obu_size`.
///
/// Each OBU follows a `00 00 01` start code. The carriage makes `obu_size`
/// optional. An OBU with one ends where its size says, so bytes past it,
/// such as the `03` that ends an escaped trailing zero, are dropped; one
/// without runs to the next start code, less trailing zeros. OBUs with the
/// forbidden bit set, or shorter than their size, are dropped.
pub fn from_start_codes(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let start_code = memchr::memmem::Finder::new(&[0u8, 0, 1]);
    let Some(first) = start_code.find(data) else {
        return out;
    };
    let mut rest = &data[first + 3..];
    loop {
        let (unit, next) = match start_code.find(rest) {
            Some(end) => (&rest[..end], Some(&rest[end + 3..])),
            None => (rest, None),
        };
        if let Some(&header) = unit.first() {
            normalize(header, unit, &mut out);
        }
        match next {
            Some(next) => rest = next,
            None => return out,
        }
    }
}

/// Appends one carried OBU, starting with `header`, in the low-overhead
/// format.
fn normalize(header: u8, unit: &[u8], out: &mut Vec<u8>) {
    let header_len = 1 + usize::from(header & 0x04 != 0);
    if header & 0x80 != 0 || unit.len() < header_len {
        log::debug!("dropping a malformed AV1 OBU from TS carriage");
        return;
    }
    if header & 0x02 != 0 {
        let obu = remove_emulation_prevention(unit);
        match extent(&obu) {
            Extent::Whole { len, .. } => out.extend_from_slice(&obu[..len]),
            _ => log::debug!("dropping an AV1 OBU shorter than its size"),
        }
        return;
    }
    // Zeros before the next start code are not the OBU's: a payload ending
    // in zeros is escaped.
    let end = unit
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |i| i + 1);
    let obu = remove_emulation_prevention(&unit[..end.max(header_len)]);
    out.push(header | 0x02);
    out.extend_from_slice(&obu[1..header_len]);
    write_leb128(out, (obu.len() - header_len) as u64);
    out.extend_from_slice(&obu[header_len..]);
}

/// Converts low-overhead OBUs to the start code format of AV1's MPEG-2 TS
/// carriage: each OBU follows a `00 00 01` start code, with emulation
/// prevention bytes inserted, and keeps its `obu_size`, as the carriage
/// recommends. Stops at the first truncated or malformed OBU.
pub fn to_start_codes(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 64 + 16);
    for obu in obus(data) {
        out.extend_from_slice(&[0, 0, 1]);
        let mut zeros = 0;
        for &byte in obu.bytes {
            if zeros >= 2 && byte <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
        // A trailing zero would run into the next start code.
        if zeros > 0 {
            out.push(3);
        }
    }
    out
}

/// Appends `value` as a minimal `leb128()`.
fn write_leb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264::tests::BitWriter;

    #[test]
    fn start_codes_round_trip_through_the_low_overhead_format() {
        let fixture = include_bytes!("../testdata/av1_25.obu");
        let start_coded = to_start_codes(fixture);
        assert!(start_coded.starts_with(&[0, 0, 1]));
        assert!(
            !start_coded
                .windows(3)
                .any(|w| w == [0, 0, 0] || w == [0, 0, 2]),
            "no forbidden sequences"
        );
        assert_eq!(from_start_codes(&start_coded), fixture);
    }

    #[test]
    fn obus_without_a_size_get_one_and_escapes_are_removed() {
        // A metadata OBU with an extension header and no obu_size, whose
        // payload needs escaping: 00 00 01 inside it.
        let payload = [0x04, 0x00, 0x00, 0x01, 0xAA];
        let mut carried = vec![0, 0, 1, (5 << 3) | 0x04, 0x28];
        carried.extend_from_slice(&[0x04, 0x00, 0x00, 0x03, 0x01, 0xAA]);
        // A temporal delimiter with a size of zero.
        carried.extend_from_slice(&[0, 0, 1, 0x12, 0x00]);

        let mut want = vec![(5 << 3) | 0x06, 0x28, payload.len() as u8];
        want.extend_from_slice(&payload);
        want.extend_from_slice(&[0x12, 0x00]);
        assert_eq!(from_start_codes(&carried), want);
        assert_eq!(from_start_codes(&to_start_codes(&want)), want);
    }

    #[test]
    fn trailing_zeros_are_escaped_and_sizes_cut_what_follows() {
        // A padding OBU whose payload ends in zeros.
        let obu = [(15 << 3) | 0x02, 3, 0xAB, 0x00, 0x00];
        let carried = to_start_codes(&obu);
        assert_eq!(carried, [0, 0, 1, 0x7A, 3, 0xAB, 0x00, 0x00, 0x03]);
        assert_eq!(from_start_codes(&carried), obu);
        let single = [(15 << 3) | 0x02, 2, 0xAB, 0x00];
        assert_eq!(from_start_codes(&to_start_codes(&single)), single);
    }

    #[test]
    fn malformed_carried_obus_are_dropped() {
        // The forbidden bit, then an OBU shorter than its size.
        let carried = [
            0, 0, 1, 0x80, 0x01, 0, 0, 1, 0x7A, 9, 0xAB, 0, 0, 1, 0x12, 0x00,
        ];
        assert_eq!(from_start_codes(&carried), [0x12, 0x00]);
        assert!(from_start_codes(&[]).is_empty());
    }

    #[test]
    fn leb128_encodings_are_minimal() {
        for (value, bytes) in [(0, &[0x00][..]), (127, &[0x7F]), (128, &[0x80, 0x01])] {
            let mut out = Vec::new();
            write_leb128(&mut out, value);
            assert_eq!(out, bytes);
            assert!(
                matches!(leb128(&out), Leb128::Value(v, n) if v == value && n == out.len())
            );
        }
    }

    #[test]
    fn obus_carry_their_size_and_extension() {
        // A temporal delimiter, then a padding OBU with an extension header
        // (temporal 2, spatial 1) and a two-byte payload.
        let data = [0x12, 0x00, 0x7E, 0b0100_1000, 0x02, 0xAA, 0xBB];
        let all: Vec<Obu> = obus(&data).collect();
        assert_eq!(all.len(), 2);
        assert_eq!(
            (all[0].obu_type, all[0].payload),
            (OBU_TEMPORAL_DELIMITER, &[][..])
        );
        assert_eq!(all[1].obu_type, OBU_PADDING);
        assert_eq!((all[1].temporal_id, all[1].spatial_id), (2, 1));
        assert_eq!(all[1].payload, &[0xAA, 0xBB]);

        assert_eq!(extent(&data[2..5]), Extent::Partial { len: Some(5) });
        assert_eq!(extent(&[0x0A]), Extent::Partial { len: None });
        assert_eq!(extent(&[0x8A, 0x00]), Extent::Invalid, "forbidden bit");
        let huge = [0x0A, 0x80, 0x80, 0x80, 0x80, 0x10];
        assert_eq!(extent(&huge), Extent::Invalid, "a size of 2^32");
    }

    /// A Main-profile sequence header: one operating point at `level`, 8-bit
    /// 4:2:0, optionally with timing information.
    fn sequence_header(
        width: u32,
        height: u32,
        level: u32,
        timing: Option<(u32, u32)>,
    ) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(0, 3); // seq_profile
        w.bits(0, 2); // still_picture, reduced_still_picture_header
        w.bit(u32::from(timing.is_some()));
        if let Some((units, scale)) = timing {
            w.bits(u64::from(units), 32);
            w.bits(u64::from(scale), 32);
            w.bit(1); // equal_picture_interval
            w.bit(1); // num_ticks_per_picture_minus_1 = 0
            w.bit(0); // decoder_model_info_present_flag
        }
        w.bit(0); // initial_display_delay_present_flag
        w.bits(0, 5); // operating_points_cnt_minus_1
        w.bits(0, 12);
        w.bits(u64::from(level), 5);
        if level > 7 {
            w.bit(1); // seq_tier
        }
        w.bits(15, 4);
        w.bits(15, 4);
        w.bits(u64::from(width - 1), 16);
        w.bits(u64::from(height - 1), 16);
        w.bit(0); // frame_id_numbers_present_flag
        w.bits(0, 3);
        w.bits(0, 4);
        w.bit(1); // enable_order_hint
        w.bits(0, 2);
        w.bit(1); // seq_choose_screen_content_tools
        w.bit(1); // seq_choose_integer_mv
        w.bits(6, 3); // order_hint_bits_minus_1
        w.bits(0, 3);
        w.bit(0); // high_bitdepth
        w.bit(0); // mono_chrome
        w.bit(0); // color_description_present_flag
        w.bit(0); // color_range
        w.bits(0, 2); // chroma_sample_position
        w.bit(0); // separate_uv_delta_q
        w.bit(0); // film_grain_params_present
        w.finish()
    }

    #[test]
    fn sequence_headers_give_size_level_and_rate() {
        let seq =
            SequenceHeader::parse(&sequence_header(1920, 1080, 8, Some((1001, 30000))))
                .unwrap();
        assert_eq!((seq.max_frame_width, seq.max_frame_height), (1920, 1080));
        assert_eq!((seq.level, seq.tier, seq.bit_depth), (8, 1, 8));
        assert!(seq.subsampling_x && seq.subsampling_y && !seq.monochrome);
        assert_eq!(seq.frame_rate(), Some((30_000, 1_001)));
        assert_eq!(seq.codec_string(), "av01.0.08H.08");

        let plain = SequenceHeader::parse(&sequence_header(160, 90, 0, None)).unwrap();
        assert_eq!((plain.max_frame_width, plain.max_frame_height), (160, 90));
        assert_eq!(plain.frame_rate(), None);
        assert_eq!(plain.codec_string(), "av01.0.00M.08");
        assert_eq!(SequenceHeader::parse(&[0x00, 0x00]), None);
    }

    #[test]
    fn key_frames_are_read_from_the_frame_header() {
        let seq = SequenceHeader::default();
        assert_eq!(is_key_frame(&[0b0001_0000], &seq), Some(true)); // KEY_FRAME, shown
        assert_eq!(is_key_frame(&[0b0011_0000], &seq), Some(false)); // INTER_FRAME
        assert_eq!(is_key_frame(&[0b1000_0000], &seq), Some(false)); // show_existing_frame
        let still = SequenceHeader {
            reduced_still_picture_header: true,
            ..seq
        };
        assert_eq!(is_key_frame(&[], &still), Some(true));
    }

    #[test]
    fn metadata_obus_carry_timecode_and_t35() {
        let mut w = BitWriter::default();
        w.bits(5, 8); // metadata_type = TIMECODE
        w.bits(0, 5); // counting_type
        w.bits(0b100, 3); // full_timestamp_flag
        w.bits(12, 9);
        w.bits(34, 6);
        w.bits(56, 6);
        w.bits(1, 5);
        w.bits(0, 5); // time_offset_length
        w.bit(1); // trailing_one_bit
        let Some(Metadata::Timecode(timecode)) = metadata(&w.finish()) else {
            panic!("not a timecode");
        };
        assert_eq!(timecode.label(), Some((1, 56, 34, 12)));

        let t35 = [4, 0xB5, 0x00, 0x31, 0x80, 0x00];
        assert_eq!(metadata(&t35), Some(Metadata::ItuTT35(&[0xB5, 0x00, 0x31])));
        assert!(matches!(
            metadata(&[1, 0xAA]),
            Some(Metadata::Other {
                metadata_type: 1,
                ..
            })
        ));
    }
}
