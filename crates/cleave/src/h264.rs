//! H.264 / AVC: NAL classification, sequence parameter sets (resolution,
//! profile and level, frame rate, and the HRD fields `pic_timing` needs), the
//! slice-header reads access-unit detection and keyframe detection use, and
//! `pic_timing` clock timestamps.

use crate::bits::{BitReader, remove_emulation_prevention};
use crate::sei::{ClockTimestamp, counted_timestamp};

/// Coded slice of a non-IDR picture.
pub const NAL_SLICE: u8 = 1;
/// Coded slice data partition A.
pub const NAL_DPA: u8 = 2;
/// Coded slice of an IDR picture.
pub const NAL_IDR: u8 = 5;
/// Supplemental enhancement information.
pub const NAL_SEI: u8 = 6;
/// Sequence parameter set.
pub const NAL_SPS: u8 = 7;
/// Picture parameter set.
pub const NAL_PPS: u8 = 8;
/// Access unit delimiter.
pub const NAL_AUD: u8 = 9;
/// Filler data.
pub const NAL_FILLER: u8 = 12;

/// Profiles whose SPS carries the chroma, bit-depth, and scaling-list
/// extension. FFmpeg's `h264_ps.c` set, 144 ("old High 4:4:4") included.
const HIGH_PROFILES: [u8; 11] = [100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 144];

/// The `nal_unit_type` of an H.264 NAL header byte: its low five bits.
pub const fn nal_type(header: u8) -> u8 {
    header & 0x1F
}

/// Whether `nal_type` is an IDR slice: an instantaneous decoder refresh.
pub const fn is_idr(nal_type: u8) -> bool {
    nal_type == NAL_IDR
}

/// Whether `nal_type` is a VCL slice: part of a coded picture.
pub const fn is_vcl(nal_type: u8) -> bool {
    matches!(nal_type, 1..=5)
}

/// The decoded fields of an H.264 sequence parameter set.
///
/// Resolution, profile, and level are always set; the VUI fields (frame rate
/// and the `pic_timing` layout) are best effort, as in [`Sps::parse`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Sps {
    /// Cropped (display) width in luma samples.
    pub width: u32,
    /// Cropped (display) height in luma samples.
    pub height: u32,
    /// `profile_idc`.
    pub profile_idc: u8,
    /// The eight `constraint_set` flags.
    pub constraint_flags: u8,
    /// `level_idc`.
    pub level_idc: u8,
    /// `seq_parameter_set_id`.
    pub id: u32,
    /// `chroma_format_idc`: 1 is 4:2:0.
    pub chroma_format_idc: u8,
    /// `bit_depth_luma_minus8`.
    pub bit_depth_luma_minus8: u8,
    /// `bit_depth_chroma_minus8`.
    pub bit_depth_chroma_minus8: u8,
    /// VUI `num_units_in_tick`, or 0 without timing information.
    pub num_units_in_tick: u32,
    /// VUI `time_scale`, or 0 without timing information.
    pub time_scale: u32,
    /// VUI `fixed_frame_rate_flag`.
    pub fixed_frame_rate: bool,
    /// Whether `pic_timing` messages carry `pic_struct`.
    pub pic_struct_present: bool,
    /// Whether HRD parameters are present, which puts the CPB and DPB delays
    /// in front of `pic_struct`.
    pub hrd_present: bool,
    /// `cpb_removal_delay` length in bits.
    pub cpb_removal_delay_len: u32,
    /// `dpb_output_delay` length in bits.
    pub dpb_output_delay_len: u32,
    /// `time_offset` length in bits.
    pub time_offset_len: u32,
    /// VUI `max_num_reorder_frames`: how many frames can precede a frame in
    /// decode order and follow it in output order. `None` without bitstream
    /// restrictions.
    pub max_num_reorder_frames: Option<u32>,
}

impl Sps {
    /// Parses an SPS NAL unit, header byte included, start code excluded.
    ///
    /// `None` only when the NAL is too short for the resolution. A failure
    /// later, in the optional VUI, keeps what was decoded: FFmpeg likewise
    /// prefers a usable resolution over a hard failure.
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "h264_sps", level = "trace", skip_all, fields(bytes = nal.len()))
    )]
    pub fn parse(nal: &[u8]) -> Option<Self> {
        if nal.len() < 5 {
            return None;
        }
        let rbsp = remove_emulation_prevention(&nal[1..]);
        if rbsp.len() < 4 {
            return None;
        }
        let mut sps = Self {
            profile_idc: rbsp[0],
            constraint_flags: rbsp[1],
            level_idc: rbsp[2],
            chroma_format_idc: 1,
            ..Self::default()
        };
        let mut r = BitReader::new(&rbsp[3..]);
        sps.id = r.read_ue()?;
        if HIGH_PROFILES.contains(&sps.profile_idc) {
            sps.chroma_format_idc =
                u8::try_from(r.read_ue()?).ok().filter(|&c| c <= 3)?;
            if sps.chroma_format_idc == 3 {
                r.read_bit()?; // separate_colour_plane_flag
            }
            sps.bit_depth_luma_minus8 = r.read_ue()? as u8;
            sps.bit_depth_chroma_minus8 = r.read_ue()? as u8;
            r.read_bit()?; // qpprime_y_zero_transform_bypass_flag
            if r.read_flag()? {
                let lists = if sps.chroma_format_idc == 3 { 12 } else { 8 };
                for i in 0..lists {
                    if r.read_flag()? {
                        skip_scaling_list(&mut r, if i < 6 { 16 } else { 64 })?;
                    }
                }
            }
        }
        r.read_ue()?; // log2_max_frame_num_minus4
        match r.read_ue()? {
            0 => {
                r.read_ue()?; // log2_max_pic_order_cnt_lsb_minus4
            }
            1 => {
                r.read_bit()?; // delta_pic_order_always_zero_flag
                r.read_se()?; // offset_for_non_ref_pic
                r.read_se()?; // offset_for_top_to_bottom_field
                for _ in 0..r.read_ue()? {
                    r.read_se()?; // offset_for_ref_frame
                }
            }
            _ => {}
        }
        r.read_ue()?; // max_num_ref_frames
        r.read_bit()?; // gaps_in_frame_num_value_allowed_flag
        let width_in_mbs = r.read_ue()? + 1;
        let height_in_map_units = r.read_ue()? + 1;
        let frame_mbs_only = r.read_bit()?;
        if frame_mbs_only == 0 {
            r.read_bit()?; // mb_adaptive_frame_field_flag
        }
        r.read_bit()?; // direct_8x8_inference_flag
        let (mut left, mut right, mut top, mut bottom) = (0, 0, 0, 0);
        if r.read_flag()? {
            left = r.read_ue()?;
            right = r.read_ue()?;
            top = r.read_ue()?;
            bottom = r.read_ue()?;
        }
        // Coded size in macroblocks, then the crop in units of the chroma
        // subsampling (FFmpeg's h264_ps.c CropUnit).
        let height_in_mbs = height_in_map_units.checked_mul(2 - frame_mbs_only)?;
        let hsub = u32::from(matches!(sps.chroma_format_idc, 1 | 2));
        let vsub = u32::from(sps.chroma_format_idc == 1);
        let step_x = 1 << hsub;
        let step_y = (2 - frame_mbs_only) << vsub;
        let crop = |a: u32, b: u32, step: u32| a.saturating_add(b).saturating_mul(step);
        sps.width = width_in_mbs
            .checked_mul(16)?
            .saturating_sub(crop(left, right, step_x));
        sps.height = height_in_mbs
            .checked_mul(16)?
            .saturating_sub(crop(top, bottom, step_y));
        if r.read_bit() == Some(1) {
            // The VUI is optional: keep whatever it yields before running out.
            let _ = parse_vui(&mut r, &mut sps);
        }
        Some(sps)
    }

    /// The frame rate the VUI signals, as `(frames, seconds)`: a field-based
    /// tick, so `time_scale / (2 × num_units_in_tick)`. 59.94 fps is
    /// signaled as 120000 / 1001 and reads as `(120000, 2002)`.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        let seconds = self.num_units_in_tick.checked_mul(2)?;
        (self.time_scale > 0 && seconds > 0).then_some((self.time_scale, seconds))
    }

    /// The RFC 6381 codec string, such as `avc1.64001F`.
    pub fn codec_string(&self) -> String {
        format!(
            "avc1.{:02X}{:02X}{:02X}",
            self.profile_idc, self.constraint_flags, self.level_idc
        )
    }
}

/// The `pic_parameter_set_id` of a PPS NAL unit, header byte included.
pub fn pps_id(nal: &[u8]) -> Option<u32> {
    let rbsp = remove_emulation_prevention(nal.get(1..nal.len().min(9))?);
    BitReader::new(&rbsp).read_ue()
}

/// Walks and discards a scaling list of `size` coefficients.
fn skip_scaling_list(r: &mut BitReader, size: usize) -> Option<()> {
    let mut last = 8i64;
    let mut next = 8i64;
    for _ in 0..size {
        if next != 0 {
            next = (last + i64::from(r.read_se()?)).rem_euclid(256);
        }
        if next != 0 {
            last = next;
        }
    }
    Some(())
}

/// Parses the VUI fields frame rates, `pic_timing`, and decode order need.
/// Best effort: it stops at the first read that runs out of bits.
fn parse_vui(r: &mut BitReader, sps: &mut Sps) -> Option<()> {
    if r.read_flag()? && r.read_bits(8)? == 255 {
        r.skip_bits(32)?; // sar_width, sar_height
    }
    if r.read_flag()? {
        r.read_bit()?; // overscan_appropriate_flag
    }
    if r.read_flag()? {
        r.skip_bits(4)?; // video_format, video_full_range_flag
        if r.read_flag()? {
            r.skip_bits(24)?; // colour_primaries, transfer, matrix
        }
    }
    if r.read_flag()? {
        r.read_ue()?; // chroma_sample_loc_type_top_field
        r.read_ue()?; // chroma_sample_loc_type_bottom_field
    }
    if r.read_flag()? {
        sps.num_units_in_tick = r.read_bits(32)?;
        sps.time_scale = r.read_bits(32)?;
        sps.fixed_frame_rate = r.read_flag()?;
    }
    let nal_hrd = r.read_flag()?;
    if nal_hrd {
        parse_hrd(r, sps)?;
    }
    let vcl_hrd = r.read_flag()?;
    if vcl_hrd {
        parse_hrd(r, sps)?;
    }
    if nal_hrd || vcl_hrd {
        r.read_bit()?; // low_delay_hrd_flag
    }
    sps.pic_struct_present = r.read_flag()?;
    if r.read_flag()? {
        r.read_bit()?; // motion_vectors_over_pic_boundaries_flag
        for _ in 0..4 {
            // max_bytes_per_pic_denom, max_bits_per_mb_denom, and the
            // horizontal and vertical log2_max_mv_length
            r.read_ue()?;
        }
        sps.max_num_reorder_frames = Some(r.read_ue()?);
    }
    Some(())
}

/// Parses `hrd_parameters()`, recording the delay lengths.
fn parse_hrd(r: &mut BitReader, sps: &mut Sps) -> Option<()> {
    let cpb_count = r.read_ue()? + 1;
    r.skip_bits(8)?; // bit_rate_scale, cpb_size_scale
    for _ in 0..cpb_count {
        r.read_ue()?; // bit_rate_value_minus1
        r.read_ue()?; // cpb_size_value_minus1
        r.read_bit()?; // cbr_flag
    }
    r.skip_bits(5)?; // initial_cpb_removal_delay_length_minus1
    sps.cpb_removal_delay_len = r.read_bits(5)? + 1;
    sps.dpb_output_delay_len = r.read_bits(5)? + 1;
    sps.time_offset_len = r.read_bits(5)?;
    sps.hrd_present = true;
    Some(())
}

/// Reads the first fields of a VCL NAL's slice header: `first_mb_in_slice`
/// and `slice_type`.
fn slice_header_start(nal: &[u8]) -> Option<(u32, u32)> {
    // Both fields are leading Exp-Golomb codes, so a short prefix is enough.
    let rbsp = remove_emulation_prevention(nal.get(1..nal.len().min(17))?);
    let mut r = BitReader::new(&rbsp);
    Some((r.read_ue()?, r.read_ue()?))
}

/// `first_mb_in_slice`, the leading field of a slice header. A slice that
/// does not advance past the previous slice's starts a new picture.
pub fn first_mb_in_slice(nal: &[u8]) -> Option<u32> {
    let rbsp = remove_emulation_prevention(nal.get(1..nal.len().min(17))?);
    BitReader::new(&rbsp).read_ue()
}

/// Whether a VCL NAL is an intra slice (I or SI), which with a recovery
/// point makes a random-access point in a stream without IDR pictures.
pub fn is_intra_slice(nal: &[u8]) -> bool {
    slice_header_start(nal).is_some_and(|(_, slice_type)| matches!(slice_type % 5, 2 | 4))
}

/// Reads the first clock timestamp of a `pic_timing` payload, using the
/// layout `sps` describes. `None` unless the SPS announced `pic_struct` and
/// HRD parameters, without which the payload cannot be laid out.
pub fn pic_timing(payload: &[u8], sps: &Sps) -> Option<ClockTimestamp> {
    if !sps.pic_struct_present || !sps.hrd_present {
        return None;
    }
    let mut r = BitReader::new(payload);
    r.skip_bits(sps.cpb_removal_delay_len)?;
    r.skip_bits(sps.dpb_output_delay_len)?;
    let clock_timestamps = match r.read_bits(4)? {
        3 | 4 | 7 => 2,
        5 | 6 | 8 => 3,
        _ => 1,
    };
    for _ in 0..clock_timestamps {
        if r.read_flag()? {
            r.skip_bits(3)?; // ct_type, nuit_field_based_flag
            return counted_timestamp(&mut r, 8);
        }
    }
    None
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// An MSB-first bit writer with Exp-Golomb codes, for building test
    /// bitstreams.
    #[derive(Default)]
    pub(crate) struct BitWriter {
        out: Vec<u8>,
        current: u8,
        filled: u8,
    }

    impl BitWriter {
        pub(crate) fn bit(&mut self, bit: u32) {
            self.current = (self.current << 1) | (bit as u8 & 1);
            self.filled += 1;
            if self.filled == 8 {
                self.out.push(self.current);
                self.current = 0;
                self.filled = 0;
            }
        }

        pub(crate) fn bits(&mut self, value: u64, n: u32) {
            for i in (0..n).rev() {
                self.bit(((value >> i) & 1) as u32);
            }
        }

        pub(crate) fn ue(&mut self, value: u32) {
            let coded = u64::from(value) + 1;
            let len = 64 - coded.leading_zeros();
            self.bits(0, len - 1);
            self.bits(coded, len);
        }

        pub(crate) fn finish(mut self) -> Vec<u8> {
            if self.filled > 0 {
                self.current <<= 8 - self.filled;
                self.out.push(self.current);
            }
            self.out
        }

        /// The bytes with emulation prevention applied, as a NAL unit
        /// carries its RBSP.
        pub(crate) fn finish_escaped(self) -> Vec<u8> {
            let mut out = Vec::new();
            for byte in self.finish() {
                if out.ends_with(&[0, 0]) && byte <= 3 {
                    out.push(3);
                }
                out.push(byte);
            }
            out
        }
    }

    /// A baseline SPS for `width` × `height`, without cropping or a VUI.
    fn baseline_sps(width: u32, height: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.ue(0); // seq_parameter_set_id
        w.ue(0); // log2_max_frame_num_minus4
        w.ue(0); // pic_order_cnt_type
        w.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        w.ue(1); // max_num_ref_frames
        w.bit(0); // gaps_in_frame_num_value_allowed_flag
        w.ue(width / 16 - 1);
        w.ue(height / 16 - 1);
        w.bit(1); // frame_mbs_only_flag
        w.bit(0); // direct_8x8_inference_flag
        w.bit(0); // frame_cropping_flag
        w.bit(0); // vui_parameters_present_flag
        let mut nal = vec![0x67, 66, 0, 30];
        nal.extend_from_slice(&w.finish());
        nal
    }

    #[test]
    fn nal_classification() {
        assert_eq!(nal_type(0x65), NAL_IDR);
        assert_eq!(nal_type(0x67), NAL_SPS);
        assert!(is_idr(NAL_IDR) && !is_idr(NAL_SLICE));
        assert!(is_vcl(NAL_SLICE) && is_vcl(NAL_IDR) && !is_vcl(NAL_SPS));
    }

    #[test]
    fn sps_resolution_and_codec_string() {
        let sps = Sps::parse(&baseline_sps(320, 240)).unwrap();
        assert_eq!((sps.width, sps.height), (320, 240));
        assert_eq!((sps.profile_idc, sps.level_idc), (66, 30));
        assert_eq!(sps.codec_string(), "avc1.42001E");
        assert_eq!(sps.frame_rate(), None, "no VUI, no timing");
        assert_eq!(
            Sps::parse(&baseline_sps(1280, 720)).map(|s| (s.width, s.height)),
            Some((1280, 720))
        );
        assert_eq!(Sps::parse(&[0x67, 0x42]), None);
    }

    #[test]
    fn bitstream_restrictions_declare_the_reorder_depth() {
        // A baseline SPS for 320 × 240 with a VUI: timing and, maybe,
        // bitstream restrictions.
        let sps = |restricted: bool| {
            let mut w = BitWriter::default();
            w.ue(0);
            for value in [0, 0, 0, 1] {
                w.ue(value);
            }
            w.bit(0);
            w.ue(19);
            w.ue(14);
            w.bits(0b100, 3); // frame_mbs_only, no 8x8 inference or cropping
            w.bit(1); // vui_parameters_present_flag
            w.bits(0, 4); // no aspect ratio, overscan, signal type, chroma loc
            w.bit(1); // timing_info_present_flag
            w.bits(1_001, 32);
            w.bits(48_000, 32);
            w.bit(1); // fixed_frame_rate_flag
            w.bits(0, 3); // no NAL or VCL HRD, no pic_struct
            w.bit(u32::from(restricted));
            if restricted {
                w.bit(1); // motion_vectors_over_pic_boundaries_flag
                for value in [2, 1, 16, 16] {
                    w.ue(value);
                }
                w.ue(2); // max_num_reorder_frames
                w.ue(4); // max_dec_frame_buffering
            }
            let mut nal = vec![0x67, 66, 0, 30];
            nal.extend_from_slice(&w.finish());
            Sps::parse(&nal).unwrap()
        };
        let restricted = sps(true);
        assert_eq!(restricted.max_num_reorder_frames, Some(2));
        assert_eq!(restricted.frame_rate(), Some((48_000, 2_002)));
        assert_eq!(sps(false).max_num_reorder_frames, None);
    }

    #[test]
    fn parameter_set_ids() {
        let mut w = BitWriter::default();
        w.ue(3); // seq_parameter_set_id
        for value in [0, 0, 0, 1] {
            w.ue(value);
        }
        w.bit(0);
        w.ue(19); // 320 / 16 - 1
        w.ue(14); // 240 / 16 - 1
        w.bits(0b1000, 4); // frame_mbs_only, then no 8x8 inference, cropping, or VUI
        let mut sps = vec![0x67, 66, 0, 30];
        sps.extend_from_slice(&w.finish());
        assert_eq!(Sps::parse(&sps).map(|s| (s.id, s.width)), Some((3, 320)));
        // pic_parameter_set_id = 2 ("011"), seq_parameter_set_id = 0 ("1").
        assert_eq!(pps_id(&[0x68, 0b0111_0000]), Some(2));
        assert_eq!(pps_id(&[0x68]), None);
    }

    #[test]
    fn slice_headers_give_position_and_type() {
        // first_mb_in_slice = 0 ("1"), slice_type = 7, an I slice ("0001000").
        assert_eq!(first_mb_in_slice(&[0x41, 0x80]), Some(0));
        assert_eq!(first_mb_in_slice(&[0x41, 0x60]), Some(2));
        assert!(is_intra_slice(&[0x41, 0b1000_1000]));
        // slice_type = 5, a P slice ("00110").
        assert!(!is_intra_slice(&[0x41, 0b1001_1000]));
    }

    #[test]
    fn pic_timing_reads_drop_frame_timecode() {
        let sps = Sps {
            pic_struct_present: true,
            hrd_present: true,
            cpb_removal_delay_len: 4,
            dpb_output_delay_len: 4,
            time_offset_len: 0,
            ..Sps::default()
        };
        let mut w = BitWriter::default();
        w.bits(0, 4); // cpb_removal_delay
        w.bits(0, 4); // dpb_output_delay
        w.bits(0, 4); // pic_struct: frame
        w.bit(1); // clock_timestamp_flag
        w.bits(0, 2); // ct_type
        w.bit(0); // nuit_field_based_flag
        w.bits(4, 5); // counting_type: drops of 0 and 1 each minute
        w.bit(1); // full_timestamp_flag
        w.bit(0); // discontinuity_flag
        w.bit(1); // cnt_dropped_flag
        w.bits(29, 8); // n_frames
        w.bits(59, 6);
        w.bits(59, 6);
        w.bits(0, 5);
        let timestamp = pic_timing(&w.finish(), &sps).unwrap();
        assert_eq!(timestamp.label(), Some((0, 59, 59, 29)));
        assert!(timestamp.drop_frame);

        let unannounced = Sps {
            pic_struct_present: false,
            ..sps
        };
        assert_eq!(pic_timing(&[0x00, 0x80], &unannounced), None);
    }
}
