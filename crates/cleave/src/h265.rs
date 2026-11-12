//! H.265 / HEVC: NAL classification, sequence parameter sets (resolution with
//! the conformance-window crop, profile, tier, and level, chroma and bit
//! depth), video parameter set timing, the RFC 6381 codec string, and the
//! `first_slice_segment_in_pic_flag` read access-unit detection uses.

use crate::bits::{BitReader, remove_emulation_prevention};

/// First IRAP NAL type (BLA_W_LP).
pub const NAL_IRAP_FIRST: u8 = 16;
/// Last IRAP NAL type (RSV_IRAP_VCL23), FFmpeg's `IS_IRAP_NAL` bound.
pub const NAL_IRAP_LAST: u8 = 23;
/// IDR with leading RADL pictures.
pub const NAL_IDR_W_RADL: u8 = 19;
/// IDR without leading pictures.
pub const NAL_IDR_N_LP: u8 = 20;
/// Clean random access.
pub const NAL_CRA: u8 = 21;
/// Video parameter set.
pub const NAL_VPS: u8 = 32;
/// Sequence parameter set.
pub const NAL_SPS: u8 = 33;
/// Picture parameter set.
pub const NAL_PPS: u8 = 34;
/// Access unit delimiter.
pub const NAL_AUD: u8 = 35;
/// End of sequence.
pub const NAL_EOS: u8 = 36;
/// End of bitstream.
pub const NAL_EOB: u8 = 37;
/// Filler data.
pub const NAL_FILLER: u8 = 38;
/// Prefix SEI.
pub const NAL_SEI_PREFIX: u8 = 39;
/// Suffix SEI.
pub const NAL_SEI_SUFFIX: u8 = 40;

/// The six-bit `nal_unit_type` from the first byte of an HEVC NAL header.
pub const fn nal_type(header0: u8) -> u8 {
    (header0 >> 1) & 0x3F
}

/// `nuh_layer_id` from the two bytes of an HEVC NAL header.
pub const fn layer_id(header0: u8, header1: u8) -> u8 {
    ((header0 & 0x01) << 5) | (header1 >> 3)
}

/// `TemporalId` from the second byte of an HEVC NAL header:
/// `nuh_temporal_id_plus1 - 1`.
pub const fn temporal_id(header1: u8) -> u8 {
    (header1 & 0x07).saturating_sub(1)
}

/// Whether `nal_type` is an IRAP picture (16 to 23): an IDR, CRA, or BLA, the
/// HEVC random-access points.
pub const fn is_irap(nal_type: u8) -> bool {
    nal_type >= NAL_IRAP_FIRST && nal_type <= NAL_IRAP_LAST
}

/// Whether `nal_type` is a VCL slice: trailing and leading pictures (0 to 9)
/// or IRAP pictures (16 to 21).
pub const fn is_vcl(nal_type: u8) -> bool {
    nal_type <= 9 || (nal_type >= 16 && nal_type <= 21)
}

/// Whether `nal_type` is a sub-layer non-reference picture (TRAIL_N, TSA_N,
/// STSA_N, RADL_N, RASL_N): no picture of its own temporal sub-layer
/// references it.
pub const fn is_sub_layer_non_reference(nal_type: u8) -> bool {
    nal_type <= 14 && nal_type.is_multiple_of(2)
}

/// The general profile, tier, and level.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ProfileTierLevel {
    /// `general_tier_flag`: 0 is the Main tier, 1 the High tier.
    pub tier_flag: u8,
    /// `general_profile_idc`.
    pub profile_idc: u8,
    /// `general_profile_compatibility_flags`.
    pub profile_compatibility_flags: u32,
    /// `general_constraint_indicator_flags`, in the low six bytes.
    pub constraint_indicator_flags: u64,
    /// `general_level_idc`.
    pub level_idc: u8,
}

/// The decoded fields of an HEVC sequence parameter set.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Sps {
    /// Cropped (display) width in luma samples.
    pub width: u32,
    /// Cropped (display) height in luma samples.
    pub height: u32,
    /// `sps_seq_parameter_set_id`.
    pub id: u32,
    /// `sps_max_sub_layers_minus1`: the highest `TemporalId` in the stream.
    pub max_sub_layers_minus1: u8,
    /// `sps_temporal_id_nesting_flag`.
    pub temporal_id_nesting: bool,
    /// Profile, tier, and level.
    pub ptl: ProfileTierLevel,
    /// `chroma_format_idc`.
    pub chroma_format_idc: u8,
    /// `bit_depth_luma_minus8`.
    pub bit_depth_luma_minus8: u8,
    /// `bit_depth_chroma_minus8`.
    pub bit_depth_chroma_minus8: u8,
    /// VUI `vui_num_units_in_tick`, or 0 without timing information.
    pub num_units_in_tick: u32,
    /// VUI `vui_time_scale`, or 0 without timing information.
    pub time_scale: u32,
    /// `sps_max_num_reorder_pics` of the highest sub-layer: how many
    /// pictures can precede a picture in decode order and follow it in
    /// output order. `None` when the SPS ends before it.
    pub max_num_reorder_pics: Option<u32>,
}

impl Sps {
    /// Parses an SPS NAL unit, two-byte header included, start code excluded.
    ///
    /// `None` when it is too short for the mandatory syntax, through the bit
    /// depths, or invalid there. The VUI timing is best effort, as in
    /// [`h264::Sps::parse`](crate::h264::Sps::parse).
    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(name = "hevc_sps", level = "trace", skip_all, fields(bytes = nal.len()))
    )]
    pub fn parse(nal: &[u8]) -> Option<Self> {
        if nal.len() < 4 {
            return None;
        }
        let rbsp = remove_emulation_prevention(&nal[2..]);
        let mut r = BitReader::new(&rbsp);
        r.skip_bits(4)?; // sps_video_parameter_set_id
        let max_sub_layers_minus1 = r.read_bits(3)?;
        let temporal_id_nesting = r.read_flag()?;
        let ptl = profile_tier_level(&mut r, max_sub_layers_minus1)?;
        let id = r.read_ue()?;
        let chroma_format_idc = u8::try_from(r.read_ue()?).ok().filter(|&c| c <= 3)?;
        if chroma_format_idc == 3 {
            r.read_bit()?; // separate_colour_plane_flag
        }
        let mut width = r.read_ue()?;
        let mut height = r.read_ue()?;
        if width == 0 || height == 0 {
            return None;
        }
        if r.read_flag()? {
            // conformance_window_flag, in units of the chroma subsampling
            let (left, right, top, bottom) =
                (r.read_ue()?, r.read_ue()?, r.read_ue()?, r.read_ue()?);
            let (sub_width, sub_height) = match chroma_format_idc {
                1 => (2, 2),
                2 => (2, 1),
                _ => (1, 1),
            };
            let crop =
                |a: u32, b: u32, step: u32| a.saturating_add(b).saturating_mul(step);
            width = width.saturating_sub(crop(left, right, sub_width));
            height = height.saturating_sub(crop(top, bottom, sub_height));
        }
        let mut sps = Self {
            width,
            height,
            id,
            max_sub_layers_minus1: max_sub_layers_minus1 as u8,
            temporal_id_nesting,
            ptl,
            chroma_format_idc,
            bit_depth_luma_minus8: u8::try_from(r.read_ue()?).ok().filter(|&b| b <= 8)?,
            bit_depth_chroma_minus8: u8::try_from(r.read_ue()?)
                .ok()
                .filter(|&b| b <= 8)?,
            num_units_in_tick: 0,
            time_scale: 0,
            max_num_reorder_pics: None,
        };
        // The VUI is optional: keep whatever it yields before running out.
        let _ = sps.parse_timing(&mut r);
        Some(sps)
    }

    /// Walks from `log2_max_pic_order_cnt_lsb_minus4` to the VUI, recording
    /// the reorder depth on the way and the VUI's timing information.
    fn parse_timing(&mut self, r: &mut BitReader) -> Option<()> {
        let poc_lsb_bits = r.read_ue().filter(|&bits| bits <= 12)? + 4;
        let max_sub_layer = u32::from(self.max_sub_layers_minus1);
        let first = if r.read_flag()? { 0 } else { max_sub_layer };
        for _ in first..=max_sub_layer {
            r.read_ue()?; // sps_max_dec_pic_buffering_minus1
            self.max_num_reorder_pics = Some(r.read_ue()?);
            r.read_ue()?; // sps_max_latency_increase_plus1
        }
        for _ in 0..6 {
            r.read_ue()?; // coding and transform block sizes, hierarchy depths
        }
        if r.read_flag()? && r.read_flag()? {
            skip_scaling_list_data(r)?;
        }
        r.skip_bits(2)?; // amp_enabled_flag, sample_adaptive_offset_enabled_flag
        if r.read_flag()? {
            // pcm_enabled_flag
            r.skip_bits(8)?;
            r.read_ue()?;
            r.read_ue()?;
            r.skip_bits(1)?;
        }
        let set_count = r.read_ue().filter(|&count| count <= 64)?;
        let mut sets = Vec::with_capacity(set_count as usize);
        for _ in 0..set_count {
            let set = short_term_ref_pic_set(r, sets.last())?;
            sets.push(set);
        }
        if r.read_flag()? {
            // long_term_ref_pics_present_flag
            for _ in 0..r.read_ue()? {
                r.skip_bits(poc_lsb_bits + 1)?;
            }
        }
        r.skip_bits(2)?; // sps_temporal_mvp_enabled_flag, strong_intra_smoothing
        if !r.read_flag()? {
            return Some(()); // vui_parameters_present_flag
        }
        if r.read_flag()? && r.read_bits(8)? == 255 {
            r.skip_bits(32)?; // sar_width, sar_height
        }
        if r.read_flag()? {
            r.skip_bits(1)?; // overscan_appropriate_flag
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
        r.skip_bits(3)?; // neutral chroma, field_seq_flag, frame_field_info
        if r.read_flag()? {
            for _ in 0..4 {
                r.read_ue()?; // default display window offsets
            }
        }
        if r.read_flag()? {
            self.num_units_in_tick = r.read_bits(32)?;
            self.time_scale = r.read_bits(32)?;
        }
        Some(())
    }

    /// The picture rate the VUI signals, as `(frames, seconds)`:
    /// `time_scale / num_units_in_tick`.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        (self.time_scale > 0 && self.num_units_in_tick > 0)
            .then_some((self.time_scale, self.num_units_in_tick))
    }

    /// The RFC 6381 codec string, such as `hev1.1.6.L93.B0`.
    pub fn codec_string(&self) -> String {
        let ptl = &self.ptl;
        let tier = if ptl.tier_flag == 1 { 'H' } else { 'L' };
        let mut codec = format!(
            "hev1.{}.{:X}.{}{}",
            ptl.profile_idc,
            ptl.profile_compatibility_flags.reverse_bits(),
            tier,
            ptl.level_idc
        );
        // The six constraint bytes, big-endian, trailing zero bytes trimmed.
        let bytes = ptl.constraint_indicator_flags.to_be_bytes();
        let constraints = &bytes[2..];
        if let Some(last) = constraints.iter().rposition(|&b| b != 0) {
            for byte in &constraints[..=last] {
                codec.push_str(&format!(".{byte:X}"));
            }
        }
        codec
    }
}

/// The decoded fields of an HEVC video parameter set: its timing.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Vps {
    /// `vps_num_units_in_tick`, or 0 without timing information.
    pub num_units_in_tick: u32,
    /// `vps_time_scale`, or 0 without timing information.
    pub time_scale: u32,
}

impl Vps {
    /// Parses a VPS NAL unit, two-byte header included, start code excluded.
    pub fn parse(nal: &[u8]) -> Option<Self> {
        let rbsp = remove_emulation_prevention(nal.get(2..)?);
        let mut r = BitReader::new(&rbsp);
        r.skip_bits(4 + 1 + 1 + 6)?; // id, base layer flags, vps_max_layers_minus1
        let max_sub_layers_minus1 = r.read_bits(3)?;
        r.skip_bits(1 + 16)?; // vps_temporal_id_nesting_flag, reserved 0xffff
        profile_tier_level(&mut r, max_sub_layers_minus1)?;
        let all_sub_layers = r.read_flag()?;
        let first = if all_sub_layers {
            0
        } else {
            max_sub_layers_minus1
        };
        for _ in first..=max_sub_layers_minus1 {
            r.read_ue()?; // vps_max_dec_pic_buffering_minus1
            r.read_ue()?; // vps_max_num_reorder_pics
            r.read_ue()?; // vps_max_latency_increase_plus1
        }
        let max_layer_id = r.read_bits(6)?;
        let layer_sets = r.read_ue()?;
        for _ in 0..layer_sets {
            r.skip_bits(max_layer_id + 1)?; // layer_id_included_flag
        }
        let mut vps = Self::default();
        if r.read_flag()? {
            vps.num_units_in_tick = r.read_bits(32)?;
            vps.time_scale = r.read_bits(32)?;
        }
        Some(vps)
    }

    /// The picture rate the VPS signals, as `(frames, seconds)`:
    /// `time_scale / num_units_in_tick`.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        (self.time_scale > 0 && self.num_units_in_tick > 0)
            .then_some((self.time_scale, self.num_units_in_tick))
    }
}

/// The delta picture order counts of a short-term reference picture set:
/// the negative ones (`DeltaPocS0`), then the positive ones (`DeltaPocS1`).
type ReferenceSet = (Vec<i32>, Vec<i32>);

/// Parses `st_ref_pic_set()` in an SPS, where a predicted set refers to the
/// one before it. Its length depends on the referenced set's deltas, so
/// those are derived as H.265 §7.4.8 does.
fn short_term_ref_pic_set(
    r: &mut BitReader,
    previous: Option<&ReferenceSet>,
) -> Option<ReferenceSet> {
    if let Some((ref_s0, ref_s1)) = previous
        && r.read_flag()?
    {
        // inter_ref_pic_set_prediction_flag
        let negative = r.read_flag()?;
        let magnitude = r.read_ue().filter(|&m| m < 1 << 15)? as i32 + 1;
        let delta_rps = if negative { -magnitude } else { magnitude };
        let count = ref_s0.len() + ref_s1.len();
        let mut use_delta = Vec::with_capacity(count + 1);
        for _ in 0..=count {
            let used_by_curr_pic = r.read_flag()?;
            use_delta.push(used_by_curr_pic || r.read_flag()?);
        }
        // Entry j is DeltaPocS0[j], then DeltaPocS1[j - n0], then the
        // referenced picture itself at `count`.
        let n0 = ref_s0.len();
        let shifted = |deltas: &[i32], offset: usize| -> Vec<(i32, bool)> {
            deltas
                .iter()
                .enumerate()
                .map(|(j, &delta)| (delta + delta_rps, use_delta[offset + j]))
                .collect()
        };
        let (s0, s1) = (shifted(ref_s0, 0), shifted(ref_s1, n0));
        let own = (delta_rps, use_delta[count]);
        let negatives = s1.iter().rev().chain([&own]).chain(s0.iter());
        let positives = s0.iter().rev().chain([&own]).chain(s1.iter());
        let keep =
            |&&(delta, used): &&(i32, bool), sign: i32| used && delta.signum() == sign;
        let delta_s0: Vec<i32> = negatives.filter(|e| keep(e, -1)).map(|e| e.0).collect();
        let delta_s1: Vec<i32> = positives.filter(|e| keep(e, 1)).map(|e| e.0).collect();
        return (delta_s0.len() + delta_s1.len() <= 32).then_some((delta_s0, delta_s1));
    }
    let negative = r.read_ue().filter(|&n| n <= 16)?;
    let positive = r.read_ue().filter(|&n| n <= 16)?;
    let mut deltas = |count: u32, sign: i32| -> Option<Vec<i32>> {
        let mut poc = 0i32;
        let mut out = Vec::with_capacity(count as usize);
        for _ in 0..count {
            poc += sign * (r.read_ue().filter(|&d| d < 1 << 15)? as i32 + 1);
            out.push(poc);
            r.skip_bits(1)?; // used_by_curr_pic_flag
        }
        Some(out)
    };
    let delta_s0 = deltas(negative, -1)?;
    let delta_s1 = deltas(positive, 1)?;
    Some((delta_s0, delta_s1))
}

/// Walks and discards `scaling_list_data()`.
fn skip_scaling_list_data(r: &mut BitReader) -> Option<()> {
    for size_id in 0..4u32 {
        let matrices = if size_id == 3 { 2 } else { 6 };
        for _ in 0..matrices {
            if !r.read_flag()? {
                r.read_ue()?; // scaling_list_pred_matrix_id_delta
                continue;
            }
            if size_id > 1 {
                r.read_se()?; // scaling_list_dc_coef_minus8
            }
            for _ in 0..64.min(1 << (4 + (size_id << 1))) {
                r.read_se()?; // scaling_list_delta_coef
            }
        }
    }
    Some(())
}

/// Parses `profile_tier_level`: the general layer in full, the sub-layers
/// skipped.
fn profile_tier_level(
    r: &mut BitReader,
    max_sub_layers_minus1: u32,
) -> Option<ProfileTierLevel> {
    r.skip_bits(2)?; // general_profile_space
    let ptl = ProfileTierLevel {
        tier_flag: r.read_bits(1)? as u8,
        profile_idc: r.read_bits(5)? as u8,
        profile_compatibility_flags: r.read_bits(32)?,
        constraint_indicator_flags: r.read_bits64(48)?,
        level_idc: r.read_bits(8)? as u8,
    };
    let sub_layers = max_sub_layers_minus1 as usize;
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for i in 0..sub_layers {
        profile_present[i] = r.read_flag()?;
        level_present[i] = r.read_flag()?;
    }
    // reserved_zero_2bits pad to eight entries only when there are
    // sub-layers (H.265 §7.3.3; FFmpeg's `parse_ptl`).
    if sub_layers > 0 {
        r.skip_bits(2 * (8 - sub_layers as u32))?;
    }
    for i in 0..sub_layers {
        if profile_present[i] {
            r.skip_bits(88)?; // the sub-layer profile fields
        }
        if level_present[i] {
            r.skip_bits(8)?; // sub_layer_level_idc
        }
    }
    Some(ptl)
}

/// The `vps_video_parameter_set_id` of a VPS NAL unit, header included.
pub fn vps_id(nal: &[u8]) -> Option<u8> {
    nal.get(2).map(|byte| byte >> 4)
}

/// The `pps_pic_parameter_set_id` of a PPS NAL unit, header included.
pub fn pps_id(nal: &[u8]) -> Option<u32> {
    let rbsp = remove_emulation_prevention(nal.get(2..nal.len().min(10))?);
    BitReader::new(&rbsp).read_ue()
}

/// `first_slice_segment_in_pic_flag`: the top bit of the first RBSP byte
/// after the two-byte NAL header of a VCL NAL.
pub fn first_slice_segment_in_pic(nal: &[u8]) -> Option<bool> {
    nal.get(2).map(|&byte| byte & 0x80 != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264::tests::BitWriter;

    fn ptl(w: &mut BitWriter, profile: u8, level: u8) {
        w.bits(0, 2); // general_profile_space
        w.bit(0); // general_tier_flag
        w.bits(u64::from(profile), 5);
        w.bits(0x6000_0000, 32);
        w.bits(0, 48);
        w.bits(u64::from(level), 8);
    }

    /// A Main-profile SPS without sub-layers, the common case.
    fn sps(width: u32, coded_height: u32, crop_bottom: u32) -> Vec<u8> {
        let mut w = BitWriter::default();
        w.bits(0, 4);
        w.bits(0, 3); // sps_max_sub_layers_minus1
        w.bit(1);
        ptl(&mut w, 1, 123);
        w.ue(0);
        w.ue(1); // 4:2:0
        w.ue(width);
        w.ue(coded_height);
        if crop_bottom > 0 {
            w.bit(1);
            w.ue(0);
            w.ue(0);
            w.ue(0);
            w.ue(crop_bottom);
        } else {
            w.bit(0);
        }
        w.ue(0);
        w.ue(0);
        let mut nal = vec![0x42, 0x01];
        nal.extend_from_slice(&w.finish_escaped());
        nal
    }

    #[test]
    fn nal_classification() {
        assert_eq!(nal_type(0x40), NAL_VPS);
        assert_eq!(nal_type(0x42), NAL_SPS);
        assert_eq!(nal_type(0x26), NAL_IDR_W_RADL);
        assert_eq!(nal_type(0x4E), NAL_SEI_PREFIX);
        assert!((16..=23).all(is_irap) && !is_irap(15) && !is_irap(24));
        assert!(is_vcl(0) && is_vcl(9) && is_vcl(19) && is_vcl(21));
        assert!(!is_vcl(32) && !is_vcl(39));
        assert_eq!(layer_id(0x42, 0x01), 0);
        assert_eq!(layer_id(0x43, 0x09), (1 << 5) | 1);
        assert_eq!((temporal_id(0x01), temporal_id(0x03)), (0, 2));
        assert!(is_sub_layer_non_reference(0) && is_sub_layer_non_reference(8));
        assert!(!is_sub_layer_non_reference(1) && !is_sub_layer_non_reference(19));
    }

    #[test]
    fn parameter_set_ids() {
        assert_eq!(vps_id(&[0x40, 0x01, 0x3C]), Some(3));
        // pps_pic_parameter_set_id = 1 ("010").
        assert_eq!(pps_id(&[0x44, 0x01, 0b0100_0000]), Some(1));
        assert_eq!(pps_id(&[0x44, 0x01]), None);
        let sps = Sps::parse(&sps(1920, 1080, 0)).unwrap();
        assert_eq!((sps.id, sps.max_sub_layers_minus1), (0, 0));
        assert!(sps.temporal_id_nesting);
    }

    #[test]
    fn sps_resolution_with_and_without_crop() {
        let plain = Sps::parse(&sps(1920, 1080, 0)).unwrap();
        assert_eq!((plain.width, plain.height), (1920, 1080));
        assert_eq!((plain.ptl.profile_idc, plain.ptl.level_idc), (1, 123));
        assert_eq!(plain.ptl.profile_compatibility_flags, 0x6000_0000);
        // 1088 coded rows, a bottom offset of 4 (× SubHeightC 2) crops 8.
        let cropped = Sps::parse(&sps(1920, 1088, 4)).unwrap();
        assert_eq!((cropped.width, cropped.height), (1920, 1080));
        assert_eq!(Sps::parse(&[0x42, 0x01, 0x01]), None);
    }

    #[test]
    fn codec_strings() {
        let main = Sps {
            ptl: ProfileTierLevel {
                profile_idc: 1,
                level_idc: 93,
                profile_compatibility_flags: 0x4000_0000,
                constraint_indicator_flags: 0xB000_0000_0000,
                ..ProfileTierLevel::default()
            },
            ..Sps::default()
        };
        assert_eq!(main.codec_string(), "hev1.1.2.L93.B0");
        let high = Sps {
            ptl: ProfileTierLevel {
                profile_idc: 2,
                tier_flag: 1,
                level_idc: 120,
                profile_compatibility_flags: 0x2000_0000,
                constraint_indicator_flags: 0,
            },
            ..Sps::default()
        };
        assert_eq!(high.codec_string(), "hev1.2.4.H120");
    }

    #[test]
    fn vps_timing_gives_the_frame_rate() {
        let mut w = BitWriter::default();
        w.bits(0, 4 + 1 + 1 + 6);
        w.bits(0, 3); // vps_max_sub_layers_minus1
        w.bits(0, 1);
        w.bits(0xFFFF, 16);
        ptl(&mut w, 1, 93);
        w.bit(1); // vps_sub_layer_ordering_info_present_flag
        w.ue(4);
        w.ue(0);
        w.ue(0);
        w.bits(0, 6); // vps_max_layer_id
        w.ue(0); // vps_num_layer_sets_minus1
        w.bit(1); // vps_timing_info_present_flag
        w.bits(1001, 32);
        w.bits(30000, 32);
        let mut nal = vec![0x40, 0x01];
        nal.extend_from_slice(&w.finish_escaped());
        assert_eq!(
            Vps::parse(&nal).unwrap().frame_rate(),
            Some((30_000, 1_001))
        );
    }

    #[test]
    fn first_slice_flag_is_the_top_bit() {
        assert_eq!(first_slice_segment_in_pic(&[0x26, 0x01, 0x80]), Some(true));
        assert_eq!(first_slice_segment_in_pic(&[0x26, 0x01, 0x40]), Some(false));
        assert_eq!(first_slice_segment_in_pic(&[0x26, 0x01]), None);
    }
}
