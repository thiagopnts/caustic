//! The AAC parser: ADTS frames to raw access units.

use std::sync::Arc;

use bytes::{Bytes, BytesMut};
use lumen::codec::{Aac, AacConfig, AudioParams};
use lumen::frame::Frame;
use lumen::stage::{Emit, Inline, Stage};

use super::{Chunk, Clock};
use crate::aac::{AdtsHeader, is_sync};

/// Frames AAC in ADTS into raw access units, following the rules of the
/// [`framing`](crate::framing) module.
///
/// Every frame is a sync point. Frames a chunk does not stamp are placed by
/// sample count: 1024 samples at 44.1 kHz last 2089.8 ticks of 90 kHz, and
/// placement counts from the last stamped frame, so rounding never
/// accumulates. A frame split across chunks is joined; one that a
/// [`complete`](Chunk::complete) chunk leaves unfinished is dropped.
#[derive(Debug, Default)]
pub struct AdtsParser {
    /// The start of a frame that continues in the next chunk.
    partial: BytesMut,
    clock: Clock,
    /// The format of the last configuration.
    format: Option<Format>,
}

/// The header fields a configuration depends on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Format {
    object_type: u8,
    sample_rate_index: u8,
    channel_config: u8,
    samples: u32,
}

impl Format {
    fn of(header: &AdtsHeader) -> Self {
        Self {
            object_type: header.object_type,
            sample_rate_index: header.sample_rate_index,
            channel_config: header.channel_config,
            samples: header.samples,
        }
    }
}

impl AdtsParser {
    /// A parser at the start of a stream.
    pub fn new() -> Self {
        Self::default()
    }

    /// Continues the frame carried from the previous chunk into `data`.
    /// Returns how many bytes of `data` it took.
    fn resume(&mut self, data: &Bytes, out: &mut impl Emit<Frame<Aac>>) -> usize {
        let mut taken = 0;
        if self.partial.len() < AdtsHeader::MIN_LEN {
            taken = (AdtsHeader::MIN_LEN - self.partial.len()).min(data.len());
            self.partial.extend_from_slice(&data[..taken]);
            if self.partial.len() < AdtsHeader::MIN_LEN {
                return taken;
            }
        }
        let Some(header) = AdtsHeader::parse(&self.partial) else {
            // The carried bytes did not start a frame; rescan this chunk.
            self.partial.clear();
            return 0;
        };
        let wanted = header
            .frame_len
            .saturating_sub(self.partial.len())
            .min(data.len() - taken);
        self.partial.extend_from_slice(&data[taken..taken + wanted]);
        taken += wanted;
        if self.partial.len() == header.frame_len {
            let frame = self.partial.split().freeze();
            self.frame(&header, frame.slice(header.header_size..), out);
        }
        taken
    }

    fn frame(
        &mut self,
        header: &AdtsHeader,
        payload: Bytes,
        out: &mut impl Emit<Frame<Aac>>,
    ) {
        let audio = AudioParams {
            sample_rate: header.sample_rate,
            channels: header.channels,
            frame_samples: Some(header.samples),
        };
        let (timing, flags) = self
            .clock
            .stamp(i64::from(header.samples), |samples, scale| {
                audio.sample_time(samples, scale).map_or(0, |at| at.ticks())
            });
        let format = Format::of(header);
        let mut frame = Frame::<Aac>::new(timing.pts, payload)
            .key()
            .with_flags(flags);
        frame.dts = timing.dts;
        if self.format != Some(format) {
            self.format = Some(format);
            log::debug!(
                "aac: {} Hz, {} channels, {}",
                header.sample_rate,
                header.channels,
                header.codec_string()
            );
            frame.config = Some(Arc::new(AacConfig {
                audio_specific_config: Bytes::copy_from_slice(
                    &header.audio_specific_config(),
                ),
                audio,
            }));
        }
        out.emit(frame);
    }
}

impl Stage for AdtsParser {
    type In = Chunk;
    type Out = Frame<Aac>;

    #[cfg_attr(
        feature = "tracing",
        tracing::instrument(
            name = "parse",
            level = "trace",
            skip_all,
            fields(codec = <Aac as lumen::codec::Codec>::NAME, bytes = chunk.data.len())
        )
    )]
    fn push(&mut self, chunk: Chunk, out: &mut impl Emit<Frame<Aac>>) {
        let data = &chunk.data;
        let mut pos = 0;
        if !self.partial.is_empty() {
            pos = self.resume(data, out);
        }
        let mut timed = false;
        if self.partial.is_empty() {
            while pos + AdtsHeader::MIN_LEN <= data.len() {
                let Some(header) = AdtsHeader::parse(&data[pos..]) else {
                    pos += 1;
                    continue;
                };
                if !timed {
                    self.clock.chunk(&chunk); // a frame begins in this chunk
                    timed = true;
                }
                let end = pos + header.frame_len;
                if end > data.len() {
                    self.partial.extend_from_slice(&data[pos..]);
                    pos = data.len();
                    break;
                }
                self.frame(&header, data.slice(pos + header.header_size..end), out);
                pos = end;
            }
            // Too few bytes for a header: keep any that may begin one.
            if let Some(start) = (pos..data.len()).find(|&at| is_sync_prefix(&data[at..]))
            {
                if !timed {
                    self.clock.chunk(&chunk);
                }
                self.partial.extend_from_slice(&data[start..]);
            }
        }
        if chunk.complete && !self.partial.is_empty() {
            log::debug!("aac: dropping a truncated ADTS frame");
            self.partial.clear();
        }
    }

    fn flush(&mut self, _out: &mut impl Emit<Frame<Aac>>) {
        if !self.partial.is_empty() {
            log::debug!("aac: dropping a truncated ADTS frame at the end of the stream");
            self.partial.clear();
        }
    }
}

impl Inline for AdtsParser {}

/// Whether `rest`, shorter than a header, may be the start of a sync word.
fn is_sync_prefix(rest: &[u8]) -> bool {
    match rest {
        [0xFF] => true,
        _ => is_sync(rest),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aac::tests::adts;
    use lumen::frame::FrameFlags;
    use lumen::time::{Timescale, Timestamp};

    /// Five 44.1 kHz mono frames with distinct payloads.
    fn stream() -> Vec<u8> {
        (0..5u8)
            .flat_map(|i| adts(4, 1, &vec![i; 3 + usize::from(i)]))
            .collect()
    }

    fn parse(pieces: &[&[u8]]) -> Vec<Frame<Aac>> {
        let mut parser = AdtsParser::new();
        let mut frames = Vec::new();
        for piece in pieces {
            parser.push(Chunk::new(Bytes::copy_from_slice(piece)), &mut frames);
        }
        parser.flush(&mut frames);
        frames
    }

    fn summary(frames: &[Frame<Aac>]) -> Vec<(i64, Vec<u8>)> {
        frames
            .iter()
            .map(|frame| (frame.pts.ticks(), frame.payload.to_vec()))
            .collect()
    }

    #[test]
    fn frames_follow_their_sample_counts() {
        let frames = parse(&[&stream()]);
        let pts: Vec<i64> = frames.iter().map(|frame| frame.pts.ticks()).collect();
        // 1024 samples at 44.1 kHz are 2089.8 ticks: rounded from the count.
        assert_eq!(pts, [0, 2_090, 4_180, 6_269, 8_359]);
        assert!(frames.iter().all(|frame| frame.flags == FrameFlags::KEY));
        let config = frames[0].config.as_ref().unwrap();
        assert_eq!(&config.audio_specific_config[..], &[0x12, 0x08]);
        assert_eq!(config.audio.frame_samples, Some(1_024));
        assert!(frames[1..].iter().all(|frame| frame.config.is_none()));
    }

    #[test]
    fn frames_split_across_chunks_are_joined() {
        let stream = stream();
        let want = summary(&parse(&[&stream]));
        for at in 0..=stream.len() {
            let (head, tail) = stream.split_at(at);
            assert_eq!(summary(&parse(&[head, tail])), want, "split at {at}");
        }
        let bytes: Vec<&[u8]> = stream.chunks(1).collect();
        assert_eq!(summary(&parse(&bytes)), want, "one byte at a time");
    }

    #[test]
    fn chunk_timestamps_restart_the_count() {
        let stream = stream();
        let at = |ticks| Timestamp::new(ticks, Timescale::MPEG);
        let mut parser = AdtsParser::new();
        let mut frames = Vec::new();
        let (first, second) = stream.split_at(10 + 11); // two whole frames
        parser.push(
            Chunk::new(Bytes::copy_from_slice(first)).with_pts(at(90_000)),
            &mut frames,
        );
        parser.push(
            Chunk::new(Bytes::copy_from_slice(second)).with_pts(at(100_000)),
            &mut frames,
        );
        let pts: Vec<i64> = frames.iter().map(|frame| frame.pts.ticks()).collect();
        assert_eq!(pts, [90_000, 92_090, 100_000, 102_090, 104_180]);
    }

    #[test]
    fn complete_chunks_drop_unfinished_frames() {
        let stream = stream();
        let mut parser = AdtsParser::new();
        let mut frames = Vec::new();
        parser.push(
            Chunk::new(Bytes::copy_from_slice(&stream[..15])).complete(),
            &mut frames,
        );
        parser.push(
            Chunk::new(Bytes::copy_from_slice(&stream[21..])),
            &mut frames,
        );
        parser.flush(&mut frames);
        let payloads: Vec<u8> = frames.iter().map(|frame| frame.payload[0]).collect();
        assert_eq!(payloads, [0, 2, 3, 4], "the frame cut at 15 is gone");
    }

    #[test]
    fn every_frame_of_a_damaged_chunk_is_flagged() {
        let stream = stream();
        let (first, second) = stream.split_at(10 + 11); // two whole frames
        let mut parser = AdtsParser::new();
        let mut frames = Vec::new();
        let flags = FrameFlags::CORRUPT | FrameFlags::DISCONTINUITY;
        parser.push(
            Chunk::new(Bytes::copy_from_slice(first)).with_flags(flags),
            &mut frames,
        );
        parser.push(Chunk::new(Bytes::copy_from_slice(second)), &mut frames);
        let flags: Vec<FrameFlags> = frames.iter().map(|frame| frame.flags).collect();
        let key = FrameFlags::KEY;
        assert_eq!(
            flags,
            [
                key | FrameFlags::CORRUPT | FrameFlags::DISCONTINUITY,
                key | FrameFlags::CORRUPT,
                key,
                key,
                key,
            ],
            "the discontinuity marks the first frame, the damage both"
        );
    }
}
