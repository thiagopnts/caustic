//! What the tests share: the feeds an encoder sends, made from the bundled
//! clip and codec fixtures through caustic's own mux, and readings of what
//! comes out the far end.

#![allow(dead_code)]

use std::collections::VecDeque;

use caustic::codec::{Aac, Codec, H265};
use caustic::frame::Frame;
use caustic::parse::framing::{Chunk, H265Parser};
use caustic::runtime::Input;
use caustic::stage::Stage;
use caustic::time::{FrameRate, Timescale, Timestamp};
use caustic::timecode::Timecode;
use caustic::track::{TrackEvent, TrackId, TrackInfo};
use caustic::ts::Bytes;
use caustic::ts::framing::{Extract, TsDemux, TsMux};
use caustic::ts::waveguide::Paced;

pub const VIDEO: TrackId = TrackId(256);
pub const AUDIO: TrackId = TrackId(257);
/// A Spanish dub that some feeds add.
pub const DUB: TrackId = TrackId(258);
pub const CUES: TrackId = TrackId(500);

/// The clip's tracks, as [`lifecycle`] writes them.
pub const CLIP_TRACKS: [&str; 3] = ["+256 H264 -", "+257 Aac eng", "+500 Scte35 -"];
/// The English audio frame from which the dub joins, and the one before
/// which the English leaves, in [`with_pmt_changes`]. The clip carries its
/// audio in runs of eight or nine frames between runs of video: the dub
/// joins in the second run, once the first is long configured, and the
/// English leaves in the third.
pub const JOIN: usize = 12;
pub const LEAVE: usize = 21;
/// The time code labels [`drop_frame`] carries: drop-frame counting skips
/// 00:01:00;00 and ;01.
pub const LABELS: [&str; 12] = [
    "00:00:59;24",
    "00:00:59;25",
    "00:00:59;26",
    "00:00:59;27",
    "00:00:59;28",
    "00:00:59;29",
    "00:01:00;02",
    "00:01:00;03",
    "00:01:00;04",
    "00:01:00;05",
    "00:01:00;06",
    "00:01:00;07",
];

fn testdata(path: &str) -> Bytes {
    let path = format!("{}/../{path}", env!("CARGO_MANIFEST_DIR"));
    Bytes::from(std::fs::read(path).expect("read the fixture"))
}

/// The bundled clip: 16 frames of H.264, 25 of AAC in English, and an
/// SCTE-35 cue.
pub fn clip() -> Bytes {
    testdata("bdtss/testdata/bbb_clip.ts")
}

/// The clip as caustic's mux writes it, with the PCRs the clip itself
/// lacks, so it can be paced.
pub fn clip_with_pcrs() -> Bytes {
    mux(demux(clip()))
}

/// A transport stream's track events, as a receiver demuxes them, with
/// timecode.
pub fn demux(ts: Bytes) -> Vec<TrackEvent> {
    let mut demux = TsDemux::new().extract(Extract::TIMECODE);
    let mut events = Vec::new();
    demux.push(ts, &mut events);
    demux.flush(&mut events);
    events
}

/// `events` muxed, as an encoder sends them.
pub fn mux(events: impl IntoIterator<Item = TrackEvent>) -> Bytes {
    let mut mux = TsMux::new();
    let mut chunks: Vec<Bytes> = Vec::new();
    for event in events {
        mux.push(event, &mut chunks);
    }
    mux.flush(&mut chunks);
    Bytes::from(chunks.concat())
}

/// The clip with only `tracks`.
pub fn only(tracks: &[TrackId]) -> Bytes {
    mux(demux(clip()).into_iter().filter(|event| match event {
        TrackEvent::Added(info) => tracks.contains(&info.id),
        TrackEvent::Removed(id) | TrackEvent::Frame(id, _) => tracks.contains(id),
        _ => true,
    }))
}

/// The clip, with a Spanish dub its PMT declares and that never carries a
/// frame.
pub fn with_silent_dub() -> Bytes {
    let mut events = demux(clip());
    let first = events
        .iter()
        .position(|event| matches!(event, TrackEvent::Frame(..)))
        .expect("frames");
    events.insert(first, dub());
    mux(events)
}

/// The clip, with two PMT changes: a Spanish dub joins at English audio
/// frame [`JOIN`], a copy of it from there, and the English leaves before
/// its frame [`LEAVE`].
pub fn with_pmt_changes() -> Bytes {
    let mut events = Vec::new();
    let (mut audio, mut config) = (0, None);
    for event in demux(clip()) {
        if let TrackEvent::Frame(id, frame) = &event
            && *id == AUDIO
        {
            audio += 1;
            let mut copy = Aac::try_from_any(frame.clone()).expect("AAC");
            config = config.or_else(|| copy.config.clone());
            if audio == JOIN {
                events.push(dub());
                // The dub's first frame carries its configuration.
                copy.config.clone_from(&config);
            }
            if audio >= JOIN {
                events.push(TrackEvent::frame(DUB, copy));
            }
            if audio == LEAVE {
                events.push(TrackEvent::Removed(AUDIO));
            }
            if audio >= LEAVE {
                continue;
            }
        }
        events.push(event);
    }
    mux(events)
}

fn dub() -> TrackEvent {
    TrackEvent::Added(
        TrackInfo::declared::<Aac>(DUB, Timescale::MPEG).with_language("spa"),
    )
}

/// Twelve frames of H.265 at 29.97 fps, each with a time code SEI of
/// [`LABELS`], in drop-frame counting.
pub fn drop_frame() -> Bytes {
    let frames = parse_h265(&testdata("cleave/testdata/hevc_2997.h265"));
    assert_eq!(frames.len(), LABELS.len());
    let mut units = Vec::new();
    for (frame, label) in frames.iter().zip(LABELS) {
        let label = Timecode::from_label(
            label[0..2].parse().unwrap(),
            label[3..5].parse().unwrap(),
            label[6..8].parse().unwrap(),
            label[9..11].parse().unwrap(),
            caustic::timecode::Counting::new(30, true).unwrap(),
        )
        .expect("a drop-frame label")
        .label();
        let mut nals = frame.payload.units().to_vec();
        // A prefix SEI goes ahead of the access unit's first slice.
        let slice = nals
            .iter()
            .position(|nal| (nal[0] >> 1) & 0x3F < 32)
            .expect("a slice");
        nals.insert(slice, Bytes::from(time_code_sei(label)));
        units.extend(nals);
    }
    let frames = parse_h265(&annexb(&units));
    let mut events = vec![TrackEvent::Added(TrackInfo::declared::<H265>(
        VIDEO,
        Timescale::MPEG,
    ))];
    events.extend(
        frames
            .into_iter()
            .map(|frame| TrackEvent::frame(VIDEO, frame)),
    );
    mux(events)
}

fn parse_h265(stream: &Bytes) -> Vec<Frame<H265>> {
    let mut parser = H265Parser::new();
    let mut frames = Vec::new();
    parser.push(Chunk::new(stream.clone()), &mut frames);
    parser.flush(&mut frames);
    frames
}

/// NAL units as an Annex B stream.
fn annexb(nals: &[Bytes]) -> Bytes {
    let mut stream = Vec::new();
    for nal in nals {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(nal);
    }
    Bytes::from(stream)
}

/// A prefix SEI NAL unit with one H.265 `time_code` message for `label`,
/// counted drop-frame.
fn time_code_sei((hours, minutes, seconds, frames): (u8, u8, u8, u8)) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.bits(1, 2); // num_clock_ts
    w.bits(1, 1); // clock_timestamp_flag
    w.bits(0, 1); // units_field_based_flag
    w.bits(4, 5); // counting_type: drop-frame
    w.bits(1, 1); // full_timestamp_flag
    w.bits(0, 1); // discontinuity_flag
    w.bits(1, 1); // cnt_dropped_flag
    w.bits(frames.into(), 9);
    w.bits(seconds.into(), 6);
    w.bits(minutes.into(), 6);
    w.bits(hours.into(), 5);
    w.bits(0, 5); // time_offset_length
    let payload = w.finish();
    let mut message = vec![136, u8::try_from(payload.len()).unwrap()];
    message.extend_from_slice(&payload);
    message.push(0x80);
    let mut nal = vec![39 << 1, 0x01];
    // Emulation prevention.
    for byte in message {
        if nal.ends_with(&[0, 0]) && byte <= 3 {
            nal.push(3);
        }
        nal.push(byte);
    }
    nal
}

/// An MSB-first bit writer.
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    current: u8,
    filled: u8,
}

impl BitWriter {
    fn bits(&mut self, value: u64, n: u32) {
        for i in (0..n).rev() {
            self.current = (self.current << 1) | ((value >> i) & 1) as u8;
            self.filled += 1;
            if self.filled == 8 {
                self.out.push(self.current);
                (self.current, self.filled) = (0, 0);
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.filled > 0 {
            self.out.push(self.current << (8 - self.filled));
        }
        self.out
    }
}

/// A transport stream as an input of SRT-sized chunks, to pace by its
/// PCRs as an encoder sends it.
pub struct Chunks(VecDeque<Bytes>);

impl Chunks {
    pub fn of(ts: &Bytes) -> Paced<Self> {
        let chunks = (0..ts.len())
            .step_by(1316)
            .map(|at| ts.slice(at..ts.len().min(at + 1316)))
            .collect();
        Paced::new(Self(chunks))
    }
}

impl Input for Chunks {
    async fn read(&mut self) -> std::io::Result<Option<Bytes>> {
        Ok(self.0.pop_front())
    }
}

/// How many bytes of tables `ts` starts with, before its first PES.
pub fn tables(ts: &[u8]) -> usize {
    let starts_pes = |packet: &[u8]| {
        let mut at = 4;
        if packet[3] & 0x20 != 0 {
            at += 1 + usize::from(packet[4]);
        }
        packet[1] & 0x40 != 0 && packet.get(at..at + 3) == Some(&[0, 0, 1][..])
    };
    ts.chunks(188)
        .take_while(|packet| !starts_pes(packet))
        .count()
        * 188
}

/// The PIDs whose packets carry PCRs.
pub fn pcr_pids(ts: &[u8]) -> Vec<u16> {
    let mut pids: Vec<u16> = ts
        .chunks(188)
        .filter(|packet| packet[3] & 0x20 != 0 && packet[4] >= 7 && packet[5] & 0x10 != 0)
        .map(|packet| (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]))
        .collect();
    pids.dedup();
    pids
}

/// The tracks' comings and goings, in order: `+id codec language` when a
/// track joins, and `-id` when it leaves. Updates to a listed track, as
/// its configuration arrives, are not changes.
pub fn lifecycle(events: &[TrackEvent]) -> Vec<String> {
    let mut listed = Vec::new();
    let mut changes = Vec::new();
    for event in events {
        match event {
            TrackEvent::Added(info) if !listed.contains(&info.id) => {
                listed.push(info.id);
                changes.push(format!(
                    "+{} {} {}",
                    info.id,
                    info.params.name(),
                    info.language.as_deref().unwrap_or("-")
                ));
            }
            TrackEvent::Removed(id) => {
                listed.retain(|listed| listed != id);
                changes.push(format!("-{id}"));
            }
            _ => {}
        }
    }
    changes
}

/// What the events last said of track `id`.
pub fn info(events: &[TrackEvent], id: TrackId) -> Option<&TrackInfo> {
    events.iter().rev().find_map(|event| match event {
        TrackEvent::Added(info) if info.id == id => Some(info),
        _ => None,
    })
}

pub fn frames<C: Codec>(events: &[TrackEvent], track: TrackId) -> Vec<Frame<C>> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(id, frame) if *id == track => {
                C::try_from_any(frame.clone()).ok()
            }
            _ => None,
        })
        .collect()
}

/// The time code labels of the frames of track `id`.
pub fn timecodes<C: Codec>(events: &[TrackEvent], id: TrackId) -> Vec<String> {
    frames::<C>(events, id)
        .iter()
        .map(|frame| {
            frame
                .meta
                .get::<Timecode>()
                .map_or_else(|| "-".to_owned(), ToString::to_string)
        })
        .collect()
}

/// The frame rate that the configuration of the first frame to carry one
/// declares.
pub fn frame_rate<C: Codec>(frames: &[Frame<C>]) -> Option<FrameRate> {
    let config = frames.iter().find_map(|frame| frame.config.as_deref())?;
    TrackInfo::new::<C>(VIDEO, config.clone(), Timescale::MPEG)
        .video()?
        .frame_rate
}

/// `at` after `first`, in 90 kHz ticks.
pub fn delta(at: Timestamp, first: Timestamp) -> i64 {
    Timestamp::new(at.since(first), at.scale())
        .rescale(Timescale::MPEG)
        .ticks()
}

/// For frames from two sessions, half each: how long after the first
/// session's last picture the second's first is presented, in 90 kHz
/// ticks.
pub fn session_gap<C: Codec>(frames: &[Frame<C>]) -> i64 {
    let (first, second) = frames.split_at(frames.len() / 2);
    let last = first.iter().map(|frame| frame.pts).max().expect("frames");
    let next = second.iter().map(|frame| frame.pts).min().expect("frames");
    delta(next, last)
}

/// Each frame's decode time after the first frame's presentation, and its
/// presentation time after that, in 90 kHz ticks: what any shift of the
/// timeline leaves alone.
pub fn timing<C: Codec>(frames: &[Frame<C>]) -> Vec<(i64, i64)> {
    let first = frames[0].pts;
    frames
        .iter()
        .map(|frame| (delta(frame.dts(), first), delta(frame.pts, first)))
        .collect()
}

/// Each frame's NAL units or bytes, for comparing payloads.
pub fn units<C: Codec>(frames: &[Frame<C>]) -> Vec<Vec<Bytes>>
where
    C::Payload: Units,
{
    frames.iter().map(|frame| frame.payload.units()).collect()
}

/// A payload as the parts it carries.
pub trait Units {
    fn units(&self) -> Vec<Bytes>;
}

impl Units for caustic::codec::NalUnits {
    fn units(&self) -> Vec<Bytes> {
        caustic::codec::NalUnits::units(self).to_vec()
    }
}

impl Units for Bytes {
    fn units(&self) -> Vec<Bytes> {
        vec![self.clone()]
    }
}
