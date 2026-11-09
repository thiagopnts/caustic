//! Splitting an Annex B byte stream into NAL units.
//!
//! H.264 and H.265 elementary streams (and the output of `ffmpeg`'s
//! `h264_mp4toannexb` / `hevc_mp4toannexb` bitstream filters) delimit NAL units
//! with start codes — `00 00 01`, optionally preceded by an extra `00`. The
//! extraction functions ([`extract_captions`](crate::extract_captions) and
//! friends) operate on a single NAL unit at a time, so [`nal_units`] is the
//! bridge: hand it a raw bitstream and iterate the NAL units inside.
//!
//! Start-code scanning is accelerated with the [`memchr`] crate's SIMD
//! substring search, so this stays cheap even over large streams.

use memchr::memmem;

/// The Annex B start-code prefix. Kept `static` so the [`memmem::Finder`] can
/// borrow it for `'static`.
static START_CODE: [u8; 3] = [0, 0, 1];

/// Returns an iterator over the NAL units in an Annex B byte stream.
///
/// Each item is one NAL unit: the bytes following a start code — including the
/// NAL header byte(s) but excluding the start code itself and any trailing zero
/// padding — ready to pass to [`extract_captions`](crate::extract_captions) or
/// [`extract_captions_hevc`](crate::extract_captions_hevc). Both three-byte
/// (`00 00 01`) and four-byte (`00 00 00 01`) start codes are handled.
///
/// ```
/// use insubs::{nal_units, extract_captions, is_h264_sei, Cea608Decoder};
///
/// # fn run(bitstream: &[u8]) {
/// let mut dec = Cea608Decoder::new();
/// for nal in nal_units(bitstream) {
///     if nal.first().is_some_and(|&b| is_h264_sei(b)) {
///         if let Some(cd) = extract_captions(nal) {
///             for pair in &cd.cc608_pairs {
///                 let _ = dec.decode(pair.data[0], pair.data[1]);
///             }
///         }
///     }
/// }
/// # }
/// ```
#[must_use]
pub fn nal_units(data: &[u8]) -> NalUnits<'_> {
    NalUnits {
        data,
        pos: 0,
        finder: memmem::Finder::new(&START_CODE),
    }
}

/// Iterator over the NAL units in an Annex B byte stream. Created by
/// [`nal_units`].
#[derive(Debug, Clone)]
pub struct NalUnits<'a> {
    data: &'a [u8],
    pos: usize,
    finder: memmem::Finder<'static>,
}

impl<'a> Iterator for NalUnits<'a> {
    type Item = &'a [u8];

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "next_nal",
            level = "trace",
            skip_all,
            fields(remaining_bytes = self.data.len() - self.pos)
        )
    )]
    fn next(&mut self) -> Option<&'a [u8]> {
        let rel = self.finder.find(&self.data[self.pos..])?;
        let nal_start = self.pos + rel + START_CODE.len();

        let next = self
            .finder
            .find(&self.data[nal_start..])
            .map(|r| nal_start + r);

        // A four-byte start code (`00 00 00 01`) carries one extra leading zero
        // before the `00 00 01` that `memmem` matched; that zero belongs to the
        // start code, not the NAL. Drop exactly that one — never a NAL's own
        // trailing `00` bytes, which are significant to the payload.
        let end = match next {
            Some(n) if n > nal_start && self.data[n - 1] == 0 => n - 1,
            Some(n) => n,
            None => self.data.len(),
        };

        self.pos = next.unwrap_or(self.data.len());
        Some(&self.data[nal_start..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_three_and_four_byte_start_codes() {
        // 4-byte, 3-byte, then 4-byte start codes.
        let stream = [
            0, 0, 0, 1, 0x06, 0xAA, // NAL #1: [06 AA]
            0, 0, 1, 0x67, 0xBB, 0xCC, // NAL #2: [67 BB CC]
            0, 0, 0, 1, 0x68, // NAL #3: [68]
        ];
        let nals: Vec<&[u8]> = nal_units(&stream).collect();
        assert_eq!(
            nals,
            vec![&[0x06, 0xAA][..], &[0x67, 0xBB, 0xCC][..], &[0x68][..]]
        );
    }

    #[test]
    fn skips_leading_bytes_before_first_start_code() {
        let stream = [0xFF, 0xFF, 0, 0, 1, 0x09, 0x10];
        let nals: Vec<&[u8]> = nal_units(&stream).collect();
        assert_eq!(nals, vec![&[0x09, 0x10][..]]);
    }

    #[test]
    fn empty_and_startcodeless_input() {
        assert_eq!(nal_units(&[]).count(), 0);
        assert_eq!(nal_units(&[0x01, 0x02, 0x03]).count(), 0);
    }
}
