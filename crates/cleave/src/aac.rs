//! AAC in ADTS: splitting an ADTS byte stream into frames, the header fields
//! each frame carries (sample rate, channels, samples per frame), and the
//! `AudioSpecificConfig` and codec string they map to.
//!
//! Following FFmpeg's `libavcodec/adts_header.c`:
//!
//! - `channel_configuration` maps to a channel count (7 is 8 channels);
//! - `number_of_raw_data_blocks_in_frame` counts, so a frame holds
//!   `(blocks + 1) × 1024` samples;
//! - a malformed header (bad sync, reserved sample-rate index, degenerate
//!   length) resynchronizes one byte later instead of ending the scan.

use std::ops::Range;

/// AAC sampling-frequency-index table (ISO/IEC 14496-3). Indices 13 to 15
/// are reserved and map to 0, which the parser treats as an invalid header.
pub const SAMPLE_RATES: [u32; 16] = [
    96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000,
    7350, 0, 0, 0,
];

/// AAC `channel_configuration` to channel count (ISO/IEC 14496-3, Table
/// 1.19). 0 ("defined in the stream") and the reserved 8 to 10 map to 0. ADTS
/// uses only 0 to 7; the full table serves `AudioSpecificConfig` too.
pub const CHANNEL_COUNTS: [u8; 15] = [0, 1, 2, 3, 4, 5, 6, 8, 0, 0, 0, 7, 8, 24, 8];

/// The fields of one ADTS header.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AdtsHeader {
    /// Audio object type (`profile + 1`): 2 is AAC-LC.
    pub object_type: u8,
    /// `sampling_frequency_index`.
    pub sample_rate_index: u8,
    /// Sample rate in Hz, from the sampling-frequency index.
    pub sample_rate: u32,
    /// `channel_configuration`.
    pub channel_config: u8,
    /// Channel count, mapped from `channel_configuration`.
    pub channels: u8,
    /// Frame length in bytes, header included.
    pub frame_len: usize,
    /// Header length in bytes: 7, or 9 with a CRC.
    pub header_size: usize,
    /// Samples per channel: `(number_of_raw_data_blocks + 1) × 1024`.
    pub samples: u32,
}

impl AdtsHeader {
    /// The shortest header: 7 bytes, without a CRC.
    pub const MIN_LEN: usize = 7;

    /// Parses the header at the start of `data`. `None` with fewer than seven
    /// bytes, without a sync word, with a reserved sample-rate index, or with
    /// a frame length shorter than the header.
    pub fn parse(data: &[u8]) -> Option<Self> {
        let header: &[u8; 7] = data.get(..7)?.try_into().ok()?;
        if !is_sync(header) {
            return None;
        }
        let header_size = if header[1] & 0x01 != 0 { 7 } else { 9 };
        let sample_rate_index = (header[2] >> 2) & 0x0F;
        let sample_rate = SAMPLE_RATES[usize::from(sample_rate_index)];
        let channel_config = ((header[2] & 0x01) << 2) | (header[3] >> 6);
        let frame_len = (usize::from(header[3] & 0x03) << 11)
            | (usize::from(header[4]) << 3)
            | (usize::from(header[5]) >> 5);
        if sample_rate == 0 || frame_len < header_size {
            return None;
        }
        Some(Self {
            object_type: (header[2] >> 6) + 1,
            sample_rate_index,
            sample_rate,
            channel_config,
            channels: CHANNEL_COUNTS[usize::from(channel_config)],
            frame_len,
            header_size,
            samples: (u32::from(header[6] & 0x03) + 1) * 1024,
        })
    }

    /// The two-byte `AudioSpecificConfig` this header describes.
    pub fn audio_specific_config(&self) -> [u8; 2] {
        let (object, index, channels) = (
            self.object_type,
            self.sample_rate_index,
            self.channel_config,
        );
        [
            (object << 3) | (index >> 1),
            ((index & 1) << 7) | (channels << 3),
        ]
    }

    /// The RFC 6381 codec string, such as `mp4a.40.2` for AAC-LC.
    pub fn codec_string(&self) -> String {
        format!("mp4a.40.{}", self.object_type)
    }
}

/// Whether `data` starts with the 12-bit ADTS sync word.
pub(crate) fn is_sync(data: &[u8]) -> bool {
    matches!(data, [0xFF, second, ..] if second & 0xF0 == 0xF0)
}

/// One ADTS frame within an input buffer.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct AdtsFrame {
    /// The header fields.
    pub header: AdtsHeader,
    /// Where the whole frame, header included, lies in the input.
    pub frame_range: Range<usize>,
}

impl AdtsFrame {
    /// Where the raw AAC payload, header stripped, lies in the input.
    pub fn payload_range(&self) -> Range<usize> {
        (self.frame_range.start + self.header.header_size)..self.frame_range.end
    }
}

/// The ADTS frames of `data`.
///
/// A malformed header resynchronizes one byte later, and a frame running
/// past the end of `data` ends the scan. Frames carry ranges into `data`, so
/// payloads can be sliced without copying.
pub fn adts_frames(data: &[u8]) -> AdtsFrames<'_> {
    AdtsFrames { data, pos: 0 }
}

/// Iterator over the ADTS frames of a buffer; see [`adts_frames`].
#[derive(Clone, Debug)]
pub struct AdtsFrames<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Iterator for AdtsFrames<'_> {
    type Item = AdtsFrame;

    fn next(&mut self) -> Option<AdtsFrame> {
        while self.pos + AdtsHeader::MIN_LEN <= self.data.len() {
            let Some(header) = AdtsHeader::parse(&self.data[self.pos..]) else {
                self.pos += 1;
                continue;
            };
            let end = self.pos + header.frame_len;
            if end > self.data.len() {
                break;
            }
            let frame_range = self.pos..end;
            self.pos = end;
            return Some(AdtsFrame {
                header,
                frame_range,
            });
        }
        self.pos = self.data.len();
        None
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// One AAC-LC ADTS frame, without a CRC.
    pub(crate) fn adts(
        sample_rate_index: u8,
        channel_config: u8,
        payload: &[u8],
    ) -> Vec<u8> {
        let frame_len = 7 + payload.len();
        let mut frame = vec![
            0xFF,
            0xF1, // sync, MPEG-4, layer 0, protection_absent
            (1 << 6) | (sample_rate_index << 2) | (channel_config >> 2),
            ((channel_config & 0x03) << 6) | ((frame_len >> 11) as u8 & 0x03),
            (frame_len >> 3) as u8,
            ((frame_len << 5) as u8 & 0xE0) | 0x1F,
            0xFC, // buffer fullness, one raw data block
        ];
        frame.extend_from_slice(payload);
        frame
    }

    fn frames(data: &[u8]) -> Vec<AdtsFrame> {
        adts_frames(data).collect()
    }

    #[test]
    fn single_frame() {
        let buf = adts(3, 2, &[0xAA, 0xBB, 0xCC]); // 48 kHz stereo
        let frames = frames(&buf);
        assert_eq!(frames.len(), 1);
        let header = frames[0].header;
        assert_eq!(
            (header.sample_rate, header.channels, header.object_type),
            (48_000, 2, 2)
        );
        assert_eq!((header.samples, header.header_size), (1024, 7));
        assert_eq!(frames[0].frame_range, 0..10);
        assert_eq!(&buf[frames[0].payload_range()], &[0xAA, 0xBB, 0xCC]);
    }

    #[test]
    fn headers_map_to_audio_specific_config_and_codec_string() {
        let stereo = AdtsHeader::parse(&adts(3, 2, &[0])).unwrap();
        assert_eq!(stereo.audio_specific_config(), [0x11, 0x90]);
        assert_eq!(stereo.codec_string(), "mp4a.40.2");
        let mono = AdtsHeader::parse(&adts(4, 1, &[0])).unwrap();
        assert_eq!(mono.audio_specific_config(), [0x12, 0x08]);
    }

    #[test]
    fn two_frames_back_to_back() {
        let mut buf = adts(4, 1, &[0x01, 0x02]); // 44.1 kHz mono
        buf.extend_from_slice(&adts(4, 1, &[0x03, 0x04]));
        let frames = frames(&buf);
        assert_eq!(frames.len(), 2);
        assert_eq!(
            (frames[0].header.sample_rate, frames[0].header.channels),
            (44_100, 1)
        );
        assert_eq!(frames[1].frame_range.start, 9);
    }

    #[test]
    fn channel_config_7_maps_to_8() {
        assert_eq!(frames(&adts(3, 7, &[0x00]))[0].header.channels, 8);
    }

    #[test]
    fn resyncs_past_leading_garbage() {
        let mut buf = vec![0x12, 0x34, 0x00];
        buf.extend_from_slice(&adts(3, 2, &[0xAA]));
        let frames = frames(&buf);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].frame_range.start, 3);
    }

    #[test]
    fn reserved_sample_rate_index_resyncs() {
        let mut buf = adts(13, 2, &[0xAA]); // reserved index
        buf.extend_from_slice(&adts(3, 2, &[0xBB, 0xCC]));
        let frames = frames(&buf);
        assert_eq!(frames.len(), 1);
        assert_eq!(frames[0].header.sample_rate, 48_000);
    }

    #[test]
    fn truncated_trailing_frame_ends_the_scan() {
        let mut buf = adts(3, 2, &[0xAA, 0xBB]);
        let full = buf.len();
        buf.extend_from_slice(&adts(3, 2, &[0x11, 0x22, 0x33]));
        buf.truncate(full + 4);
        assert_eq!(frames(&buf).len(), 1);
    }

    #[test]
    fn empty_and_short_inputs() {
        assert!(frames(&[]).is_empty());
        assert!(frames(&[0xFF, 0xF1]).is_empty());
        assert_eq!(AdtsHeader::parse(&[0xFF, 0xF1, 0x50]), None);
    }

    #[test]
    fn crc_present_uses_a_9_byte_header() {
        let payload = [0xAA, 0xBB];
        let mut buf = adts(3, 2, &[0, 0]); // two CRC bytes
        buf[1] = 0xF0; // protection_absent = 0
        buf.extend_from_slice(&payload);
        let frame_len = buf.len();
        buf[3] = (2 << 6) | ((frame_len >> 11) as u8 & 0x03);
        buf[4] = (frame_len >> 3) as u8;
        buf[5] = ((frame_len << 5) as u8 & 0xE0) | 0x1F;
        let frames = frames(&buf);
        assert_eq!(frames[0].header.header_size, 9);
        assert_eq!(frames[0].payload_range(), 9..11);
    }

    #[test]
    fn multiple_raw_data_blocks_count() {
        let mut buf = adts(3, 2, &[0xAA]);
        buf[6] = 0xFC | 0x01; // two raw data blocks
        assert_eq!(frames(&buf)[0].header.samples, 2048);
    }
}
