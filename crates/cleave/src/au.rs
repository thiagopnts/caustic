//! Access-unit boundary detection for H.264 and H.265.
//!
//! Each detector takes NAL units in decode order, across container packets,
//! and reports whether each begins a new access unit, when the NAL units
//! gathered so far form one coded picture. These are the rules of FFmpeg's
//! `h264_parser.c` and `hevc/parser.c` at NAL granularity, so several
//! pictures in one PES are split, and a picture spread over several PES is
//! joined.
//!
//! - **H.264:** a new access unit starts at an AUD, SPS, PPS, or SEI while a
//!   picture is open, or at a VCL slice whose `first_mb_in_slice` does not
//!   advance past the previous slice's.
//! - **H.265:** a new access unit starts at a VPS, SPS, PPS, AUD, EOS, EOB,
//!   or prefix SEI while a picture is open, or at a VCL slice with
//!   `first_slice_segment_in_pic_flag` set while a picture is open.

use crate::{h264, h265};

/// Access-unit boundary detection for H.264.
#[derive(Clone, Debug, Default)]
pub struct H264Detector {
    /// Whether the current access unit holds a VCL slice.
    picture_open: bool,
    /// `first_mb_in_slice` of the last slice in the current access unit.
    last_mb: i64,
}

impl H264Detector {
    /// A detector with no picture open.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `nal` begins a new access unit. When it does, the NAL units
    /// gathered before it form the previous one.
    pub fn is_boundary(&mut self, nal: &[u8]) -> bool {
        let Some(&header) = nal.first() else {
            return false;
        };
        match h264::nal_type(header) {
            // SEI, SPS, PPS, and AUD begin an access unit: FFmpeg's
            // `h264_find_frame_end` set.
            6..=9 => std::mem::take(&mut self.picture_open),
            // Slices that can start a primary coded picture.
            1 | 2 | 5 => match h264::first_mb_in_slice(nal) {
                Some(mb) => {
                    let mb = i64::from(mb);
                    let boundary = self.picture_open && mb <= self.last_mb;
                    self.picture_open = true;
                    self.last_mb = mb;
                    boundary
                }
                // A truncated slice header continues the current picture
                // rather than risk a spurious split.
                None => {
                    self.picture_open = true;
                    false
                }
            },
            // Partitions B and C continue the picture; filler and end of
            // sequence or stream delimit nothing.
            _ => false,
        }
    }
}

/// Access-unit boundary detection for H.265.
#[derive(Clone, Debug, Default)]
pub struct H265Detector {
    picture_open: bool,
}

impl H265Detector {
    /// A detector with no picture open.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether `nal` begins a new access unit.
    pub fn is_boundary(&mut self, nal: &[u8]) -> bool {
        let [header0, header1, ..] = *nal else {
            return false;
        };
        // Enhancement layers do not delimit base-layer access units.
        if h265::layer_id(header0, header1) > 0 {
            return false;
        }
        let nal_type = h265::nal_type(header0);
        // VPS to EOB, prefix SEI, and the reserved and unspecified non-VCL
        // ranges FFmpeg treats as delimiters.
        if matches!(nal_type, 32..=37 | 39 | 41..=44 | 48..=55) {
            return std::mem::take(&mut self.picture_open);
        }
        if h265::is_vcl(nal_type)
            && h265::first_slice_segment_in_pic(nal).unwrap_or(false)
        {
            return std::mem::replace(&mut self.picture_open, true);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPS: &[u8] = &[0x67, 0x42, 0x00, 0x1E, 0x00];
    const PPS: &[u8] = &[0x68, 0xCE];

    /// A slice of `nal_type` whose first RBSP byte encodes first_mb_in_slice.
    fn slice(header: u8, first_mb_byte: u8) -> Vec<u8> {
        vec![header, first_mb_byte]
    }

    #[test]
    fn h264_each_picture_is_an_access_unit() {
        let mut d = H264Detector::new();
        assert!(!d.is_boundary(SPS));
        assert!(!d.is_boundary(PPS));
        assert!(
            !d.is_boundary(&slice(0x65, 0x80)),
            "the IDR opens the picture"
        );
        assert!(d.is_boundary(&slice(0x41, 0x80)), "first_mb back to 0");
        assert!(d.is_boundary(&slice(0x41, 0x80)));
    }

    #[test]
    fn h264_slices_of_one_picture_stay_together() {
        let mut d = H264Detector::new();
        assert!(!d.is_boundary(&slice(0x65, 0x80))); // first_mb 0
        assert!(!d.is_boundary(&slice(0x41, 0x60)), "first_mb advances to 2");
        assert!(d.is_boundary(&slice(0x41, 0x80)));
    }

    #[test]
    fn h264_parameter_sets_after_a_picture_begin_the_next() {
        let mut d = H264Detector::new();
        assert!(!d.is_boundary(&slice(0x65, 0x80)));
        assert!(d.is_boundary(SPS));
        assert!(!d.is_boundary(PPS));
        assert!(!d.is_boundary(&slice(0x65, 0x80)));
    }

    fn hevc(nal_type: u8, first_slice: bool) -> Vec<u8> {
        vec![nal_type << 1, 0x01, if first_slice { 0x80 } else { 0x40 }]
    }

    #[test]
    fn hevc_each_picture_is_an_access_unit() {
        let mut d = H265Detector::new();
        assert!(!d.is_boundary(&hevc(h265::NAL_VPS, false)));
        assert!(!d.is_boundary(&hevc(h265::NAL_SPS, false)));
        assert!(!d.is_boundary(&hevc(h265::NAL_PPS, false)));
        assert!(!d.is_boundary(&hevc(h265::NAL_IDR_W_RADL, true)));
        assert!(d.is_boundary(&hevc(1, true)));
    }

    #[test]
    fn hevc_slice_segments_of_one_picture_stay_together() {
        let mut d = H265Detector::new();
        assert!(!d.is_boundary(&hevc(h265::NAL_IDR_W_RADL, true)));
        assert!(!d.is_boundary(&hevc(1, false)));
        assert!(d.is_boundary(&hevc(1, true)));
        assert!(d.is_boundary(&hevc(h265::NAL_VPS, false)));
    }

    #[test]
    fn hevc_enhancement_layers_are_ignored() {
        let mut d = H265Detector::new();
        assert!(!d.is_boundary(&hevc(1, true)));
        let mut enhancement = hevc(h265::NAL_VPS, false);
        enhancement[0] |= 0x01;
        assert!(!d.is_boundary(&enhancement));
    }
}
