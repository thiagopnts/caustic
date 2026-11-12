//! Fixtures and helpers shared by the integration tests.

#![allow(dead_code)]

use bytes::Bytes;
use cleave::framing::Chunk;
use insubs::Cea608Decoder;
use lumen::meta::CaptionData;
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};

/// A fixture from `testdata/`.
pub fn fixture(name: &str) -> Bytes {
    let path = format!("{}/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
    Bytes::from(std::fs::read(path).expect("read fixture"))
}

/// `ticks` of the 90 kHz clock.
pub fn at(ticks: i64) -> Timestamp {
    Timestamp::new(ticks, Timescale::MPEG)
}

/// Runs `parser` over `data` in one chunk, which its frames share.
pub fn parse<P: Stage<In = Chunk>>(mut parser: P, data: &Bytes) -> Vec<P::Out> {
    let mut out = Vec::new();
    parser.push(Chunk::new(data.clone()), &mut out);
    parser.flush(&mut out);
    out
}

/// Runs `parser` over `data` in chunks of `size` bytes, each a copy.
pub fn parse_in<P: Stage<In = Chunk>>(
    mut parser: P,
    data: &[u8],
    size: usize,
) -> Vec<P::Out> {
    let mut out = Vec::new();
    for piece in data.chunks(size) {
        parser.push(Chunk::new(Bytes::copy_from_slice(piece)), &mut out);
    }
    parser.flush(&mut out);
    out
}

/// NAL units as an Annex B stream with four-byte start codes.
pub fn annexb<N: AsRef<[u8]>>(nals: &[N]) -> Bytes {
    let mut stream = Vec::new();
    for nal in nals {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal.as_ref());
    }
    Bytes::from(stream)
}

/// The last text a CEA-608 decoder shows for these frames' caption data:
/// valid field 1 and field 2 pairs, parity stripped.
pub fn decode_608<'a>(captions: impl IntoIterator<Item = &'a CaptionData>) -> String {
    let mut decoder = Cea608Decoder::new();
    let mut text = String::new();
    for caption in captions {
        for &[header, first, second] in caption.cc_data.as_chunks::<3>().0 {
            let field_pair = header & 0x04 != 0 && header & 0x03 <= 1; // cc_valid, 608
            if field_pair && let Some(shown) = decoder.decode(first & 0x7F, second & 0x7F)
            {
                text = shown;
            }
        }
    }
    text
}

/// An MSB-first bit writer, for synthetic SEI messages and OBUs.
#[derive(Default)]
pub struct BitWriter {
    out: Vec<u8>,
    current: u8,
    filled: u8,
}

impl BitWriter {
    pub fn bits(&mut self, value: u64, n: u32) {
        for i in (0..n).rev() {
            self.current = (self.current << 1) | ((value >> i) & 1) as u8;
            self.filled += 1;
            if self.filled == 8 {
                self.out.push(self.current);
                (self.current, self.filled) = (0, 0);
            }
        }
    }

    /// The bytes, the last padded with zeros.
    pub fn finish(mut self) -> Vec<u8> {
        if self.filled > 0 {
            self.out.push(self.current << (8 - self.filled));
        }
        self.out
    }
}

/// `rbsp` with emulation prevention applied, as a NAL unit carries it.
pub fn escape(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rbsp.len() + rbsp.len() / 64);
    for &byte in rbsp {
        if out.ends_with(&[0, 0]) && byte <= 3 {
            out.push(3);
        }
        out.push(byte);
    }
    out
}

/// A clock timestamp in the shared SEI and AV1 syntax, from `counting_type`
/// through the hours, with a nine-bit frame count.
pub fn clock_timestamp(
    w: &mut BitWriter,
    (hours, minutes, seconds, frames): (u64, u64, u64, u64),
    drop: bool,
) {
    w.bits(if drop { 4 } else { 0 }, 5); // counting_type
    w.bits(1, 1); // full_timestamp_flag
    w.bits(0, 1); // discontinuity_flag
    w.bits(u64::from(drop), 1); // cnt_dropped_flag
    w.bits(frames, 9);
    w.bits(seconds, 6);
    w.bits(minutes, 6);
    w.bits(hours, 5);
}

/// An A/53 ITU-T T.35 payload holding `triplets`, country code first.
pub fn a53(triplets: &[[u8; 3]]) -> Vec<u8> {
    let mut payload = vec![0xB5, 0x00, 0x31];
    payload.extend_from_slice(b"GA94");
    payload.extend_from_slice(&[0x03, 0x40 | triplets.len() as u8, 0xFF]);
    payload.extend(triplets.iter().flatten());
    payload
}
