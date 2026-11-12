//! Decoder configuration records: the `AVCDecoderConfigurationRecord` and
//! `HEVCDecoderConfigurationRecord` of ISO/IEC 14496-15, and AV1's
//! `AV1CodecConfigurationRecord`. MP4, CMAF, MoQ catalogs, and WebCodecs
//! carry them to initialize a decoder. The NAL-based records built here
//! declare four-byte NAL lengths (`lengthSizeMinusOne = 3`), and
//! [`avc_parameter_sets`] and [`hevc_parameter_sets`] read any record's
//! parameter sets back, for streams that must carry them in-band.

use bytes::{BufMut, Bytes, BytesMut};

use crate::{av1, h264, h265};

/// Builds an `AVCDecoderConfigurationRecord` (avcC) listing `sps_nals` and
/// `pps_nals`, NAL header included and start code excluded. `sps` is the
/// first SPS, parsed: it supplies the profile and level.
///
/// High profiles get the chroma and bit-depth extension the record defines
/// for them (§5.3.3.1.2). The record holds at most 31 SPS and 255 PPS.
pub fn avc_decoder_config<N: AsRef<[u8]>>(
    sps: &h264::Sps,
    sps_nals: &[N],
    pps_nals: &[N],
) -> Bytes {
    let sps_nals = &sps_nals[..sps_nals.len().min(31)];
    let pps_nals = &pps_nals[..pps_nals.len().min(255)];
    let mut b = BytesMut::with_capacity(11 + nals_len(sps_nals) + nals_len(pps_nals));
    b.put_u8(1); // configurationVersion
    b.put_u8(sps.profile_idc); // AVCProfileIndication
    b.put_u8(sps.constraint_flags); // profile_compatibility
    b.put_u8(sps.level_idc); // AVCLevelIndication
    b.put_u8(0xFF); // reserved | lengthSizeMinusOne = 3
    b.put_u8(0xE0 | sps_nals.len() as u8); // reserved | numOfSequenceParameterSets
    put_nals(&mut b, sps_nals);
    b.put_u8(pps_nals.len() as u8); // numOfPictureParameterSets
    put_nals(&mut b, pps_nals);
    if matches!(sps.profile_idc, 100 | 110 | 122 | 144) {
        b.put_u8(0xFC | (sps.chroma_format_idc & 0x03));
        b.put_u8(0xF8 | (sps.bit_depth_luma_minus8 & 0x07));
        b.put_u8(0xF8 | (sps.bit_depth_chroma_minus8 & 0x07));
        b.put_u8(0); // numOfSequenceParameterSetExt
    }
    b.freeze()
}

/// Builds an `HEVCDecoderConfigurationRecord` (hvcC) with one array each for
/// `vps_nals`, `sps_nals`, and `pps_nals`, NAL header included and start code
/// excluded. `sps` is the first SPS, parsed: it supplies the profile, tier,
/// level, chroma, bit depths, and temporal layering.
///
/// Arrays are marked incomplete, since the stream may repeat or update
/// parameter sets in-band (`hev1`).
pub fn hevc_decoder_config<N: AsRef<[u8]>>(
    sps: &h265::Sps,
    vps_nals: &[N],
    sps_nals: &[N],
    pps_nals: &[N],
) -> Bytes {
    let ptl = &sps.ptl;
    let len = 23 + 9 + nals_len(vps_nals) + nals_len(sps_nals) + nals_len(pps_nals);
    let mut b = BytesMut::with_capacity(len);
    b.put_u8(1); // configurationVersion
    // general_profile_space = 0 | general_tier_flag | general_profile_idc
    b.put_u8(((ptl.tier_flag & 1) << 5) | (ptl.profile_idc & 0x1F));
    b.put_u32(ptl.profile_compatibility_flags);
    b.put_slice(&ptl.constraint_indicator_flags.to_be_bytes()[2..]);
    b.put_u8(ptl.level_idc);
    b.put_u16(0xF000); // reserved | min_spatial_segmentation_idc = 0
    b.put_u8(0xFC); // reserved | parallelismType = 0
    b.put_u8(0xFC | (sps.chroma_format_idc & 0x03));
    b.put_u8(0xF8 | (sps.bit_depth_luma_minus8 & 0x07));
    b.put_u8(0xF8 | (sps.bit_depth_chroma_minus8 & 0x07));
    b.put_u16(0); // avgFrameRate: unspecified
    // constantFrameRate = 0 | numTemporalLayers | temporalIdNested |
    // lengthSizeMinusOne = 3
    let layers = (sps.max_sub_layers_minus1 + 1) & 0x07;
    b.put_u8((layers << 3) | (u8::from(sps.temporal_id_nesting) << 2) | 0x03);
    b.put_u8(3); // numOfArrays
    for (nal_type, nals) in [
        (h265::NAL_VPS, vps_nals),
        (h265::NAL_SPS, sps_nals),
        (h265::NAL_PPS, pps_nals),
    ] {
        let nals = &nals[..nals.len().min(usize::from(u16::MAX))];
        b.put_u8(nal_type); // array_completeness = 0 | reserved | NAL_unit_type
        b.put_u16(nals.len() as u16); // numNalus
        put_nals(&mut b, nals);
    }
    b.freeze()
}

/// Builds an `AV1CodecConfigurationRecord` (av1C) from a sequence header
/// OBU, header and `obu_size` included, and its parsed fields.
pub fn av1_codec_config(
    sequence: &av1::SequenceHeader,
    sequence_header_obu: &[u8],
) -> Bytes {
    let mut b = BytesMut::with_capacity(4 + sequence_header_obu.len());
    b.put_u8(0x81); // marker | version = 1
    b.put_u8((sequence.profile << 5) | (sequence.level & 0x1F));
    b.put_u8(
        (sequence.tier << 7)
            | (u8::from(sequence.bit_depth > 8) << 6)
            | (u8::from(sequence.bit_depth == 12) << 5)
            | (u8::from(sequence.monochrome) << 4)
            | (u8::from(sequence.subsampling_x) << 3)
            | (u8::from(sequence.subsampling_y) << 2)
            | (sequence.chroma_sample_position & 0x03),
    );
    // reserved | initial_presentation_delay_present | its value
    b.put_u8(match sequence.initial_display_delay_minus_1 {
        Some(delay) => 0x10 | (delay & 0x0F),
        None => 0,
    });
    b.put_slice(sequence_header_obu); // configOBUs
    b.freeze()
}

/// The parameter sets an `AVCDecoderConfigurationRecord` lists: its SPS,
/// then its PPS, NAL header included and start code excluded, as slices of
/// `record`. `None` for a record that is not version 1 or is cut short.
pub fn avc_parameter_sets(record: &[u8]) -> Option<Vec<&[u8]>> {
    let (&version, rest) = record.split_first()?;
    let rest = rest.get(4..)?; // profile, compatibility, level, lengthSizeMinusOne
    if version != 1 {
        return None;
    }
    let (&sps_count, mut rest) = rest.split_first()?;
    let mut sets = Vec::new();
    for _ in 0..sps_count & 0x1F {
        let (nal, next) = take_nal(rest)?;
        sets.push(nal);
        rest = next;
    }
    let (&pps_count, mut rest) = rest.split_first()?;
    for _ in 0..pps_count {
        let (nal, next) = take_nal(rest)?;
        sets.push(nal);
        rest = next;
    }
    Some(sets)
}

/// The NAL units an `HEVCDecoderConfigurationRecord`'s arrays list, in
/// their order: its VPS, SPS, and PPS, and any SEI, NAL header included and
/// start code excluded, as slices of `record`. `None` for a record that is
/// not version 1 or is cut short.
pub fn hevc_parameter_sets(record: &[u8]) -> Option<Vec<&[u8]>> {
    if *record.first()? != 1 {
        return None;
    }
    let (&arrays, mut rest) = record.get(22..)?.split_first()?;
    let mut sets = Vec::new();
    for _ in 0..arrays {
        let (_nal_type, after) = rest.split_first()?;
        let (count, after) = after.split_first_chunk::<2>()?;
        rest = after;
        for _ in 0..u16::from_be_bytes(*count) {
            let (nal, next) = take_nal(rest)?;
            sets.push(nal);
            rest = next;
        }
    }
    Some(sets)
}

/// A NAL unit behind its 16-bit length, and what follows it.
fn take_nal(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let (length, rest) = data.split_first_chunk::<2>()?;
    rest.split_at_checked(usize::from(u16::from_be_bytes(*length)))
}

fn nals_len<N: AsRef<[u8]>>(nals: &[N]) -> usize {
    nals.iter().map(|nal| 2 + nal.as_ref().len()).sum()
}

/// Appends NAL units with their 16-bit lengths. Parameter sets are far below
/// the 64 KiB the field can express.
fn put_nals<N: AsRef<[u8]>>(b: &mut BytesMut, nals: &[N]) {
    for nal in nals {
        let nal = nal.as_ref();
        b.put_u16(nal.len() as u16);
        b.put_slice(nal);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avc_records_list_their_parameter_sets() {
        let sps_nal: &[u8] = &[0x67, 0x42, 0xE0, 0x1E, 0xAB];
        let pps_nals: [&[u8]; 2] = [&[0x68, 0xCE, 0x3C], &[0x68, 0x5B]];
        let sps = h264::Sps {
            profile_idc: 0x42,
            constraint_flags: 0xE0,
            level_idc: 0x1E,
            ..h264::Sps::default()
        };
        let record = avc_decoder_config(&sps, &[sps_nal], &pps_nals);
        assert_eq!(&record[..6], &[1, 0x42, 0xE0, 0x1E, 0xFF, 0xE1]);
        assert_eq!(&record[6..8], &5u16.to_be_bytes());
        assert_eq!(&record[8..13], sps_nal);
        assert_eq!(&record[13..16], &[2, 0, 3]);
        assert_eq!(&record[16..19], pps_nals[0]);
        assert_eq!(
            &record[19..],
            &[0, 2, 0x68, 0x5B],
            "baseline has no extension"
        );
    }

    #[test]
    fn records_give_their_parameter_sets_back() {
        let sps = h264::Sps {
            profile_idc: 100,
            ..h264::Sps::default()
        };
        let sps_nal: &[u8] = &[0x67, 100, 0, 40];
        let pps_nals: [&[u8]; 2] = [&[0x68, 0xEB], &[0x68, 0xCE, 0x3C]];
        let record = avc_decoder_config(&sps, &[sps_nal], &pps_nals);
        assert_eq!(
            avc_parameter_sets(&record).unwrap(),
            [sps_nal, pps_nals[0], pps_nals[1]]
        );
        assert_eq!(avc_parameter_sets(&record[..9]), None, "cut short");
        assert_eq!(avc_parameter_sets(&[2, 0, 0, 0, 0xFF, 0xE0, 0]), None);

        let hevc = hevc_decoder_config(
            &h265::Sps::default(),
            &[[0x40, 0x01, 0x0C]],
            &[[0x42, 0x01, 0x01]],
            &[[0x44, 0x01, 0xC1]],
        );
        let sets = hevc_parameter_sets(&hevc).unwrap();
        assert_eq!(
            sets,
            [
                &[0x40, 0x01, 0x0C][..],
                &[0x42, 0x01, 0x01],
                &[0x44, 0x01, 0xC1]
            ]
        );
        assert_eq!(hevc_parameter_sets(&hevc[..30]), None);
        assert_eq!(hevc_parameter_sets(&[]), None);
    }

    #[test]
    fn avc_high_profile_records_carry_the_extension() {
        let sps = h264::Sps {
            profile_idc: 100,
            chroma_format_idc: 1,
            bit_depth_luma_minus8: 2,
            bit_depth_chroma_minus8: 2,
            ..h264::Sps::default()
        };
        let record =
            avc_decoder_config(&sps, &[[0x67, 100, 0, 40]], &[[0x68, 0xEB, 0, 0]]);
        assert_eq!(&record[record.len() - 4..], &[0xFD, 0xFA, 0xFA, 0x00]);
    }

    #[test]
    fn hevc_records_carry_the_profile_and_three_arrays() {
        let sps = h265::Sps {
            ptl: h265::ProfileTierLevel {
                profile_idc: 1,
                level_idc: 93,
                profile_compatibility_flags: 0x6000_0000,
                constraint_indicator_flags: 0x9000_0000_0000,
                ..h265::ProfileTierLevel::default()
            },
            chroma_format_idc: 1,
            temporal_id_nesting: true,
            ..h265::Sps::default()
        };
        let record =
            hevc_decoder_config(&sps, &[[0x40, 0x01]], &[[0x42, 0x01]], &[[0x44, 0x01]]);
        assert_eq!(record[0], 1);
        assert_eq!(record[1], 0x01);
        assert_eq!(&record[2..6], &0x6000_0000u32.to_be_bytes());
        assert_eq!(&record[6..12], &[0x90, 0, 0, 0, 0, 0]);
        assert_eq!(record[12], 93);
        assert_eq!(&record[16..19], &[0xFD, 0xF8, 0xF8]);
        // One temporal layer, nested, four-byte lengths; then three arrays.
        assert_eq!((record[21], record[22]), (0x0F, 3));
        assert_eq!(&record[23..30], &[h265::NAL_VPS, 0, 1, 0, 2, 0x40, 0x01]);
        assert_eq!(record.len(), 23 + 3 * 7);
    }

    #[test]
    fn av1_records_wrap_the_sequence_header() {
        let sequence = av1::SequenceHeader {
            profile: 0,
            level: 8,
            tier: 0,
            bit_depth: 10,
            subsampling_x: true,
            subsampling_y: true,
            ..av1::SequenceHeader::default()
        };
        let obu = [0x0A, 0x02, 0xAA, 0xBB];
        let record = av1_codec_config(&sequence, &obu);
        assert_eq!(&record[..4], &[0x81, 0x08, 0x4C, 0x00]);
        assert_eq!(&record[4..], &obu);
    }
}
