//! Hang broadcasts in as track events.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use lumen::codec::{
    Aac, AnyFrame, Av1, Codec, CodecParams, H264, H265, NalUnits, Opaque, Scte35,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Emit;
use lumen::time::{FrameRate, Timescale, Timestamp};
use lumen::track::{TrackEvent, TrackId, TrackTable};
use moq_mux::catalog::Stream;
use moq_mux::container::ts;
use radiant::Publisher;
use tokio::sync::{mpsc, watch};
use tokio::task::{AbortHandle, JoinSet};

use crate::Error;
use crate::rendition::{
    Incoming, Nal, Reordering, Shape, declared_depth, incoming, is_pid,
};

/// How old a group may be and still be read: what hang's tracks keep.
const MAX_AGE: Duration = Duration::from_secs(30);
/// Frames in flight from the tracks' readers to the broadcast.
const IN_FLIGHT: usize = 256;
/// The deepest reordering a decode clock allows for: the most pictures an
/// H.264 or H.265 decoded picture buffer holds.
const MAX_DEPTH: usize = 16;
/// How far before the last decode time a frame can present and still be a
/// reordered one, rather than open a new timeline: what moq-mux's TS import
/// allows for, in microseconds.
const MAX_REORDER: i64 = 2_000_000;

/// Reads the hang broadcast `broadcast` into `publisher` until it ends, or
/// a newer session takes the publisher's broadcast over.
///
/// Each catalog snapshot goes through a [`TrackTable`] that starts from the
/// tracks the broadcast already lists, as `TsDemux::continuing` does, so a
/// rendition becomes a track as soon as the catalog lists it, leaves as
/// soon as it stops, and continues in place across a reconnect. A rendition that moq-mux's `mpegts` section gives a PID takes the
/// PID as its track id, so TS PIDs survive a trip through MoQ; others take
/// ids derived from their names. Verbatim TS streams come back as `Scte35`
/// and `Opaque` tracks with their stream types and descriptors.
///
/// Frames keep the timestamps their container gives them: microseconds,
/// for the Legacy container. Video frames that open a group are keyframes;
/// every audio and data frame is a sync point. Video decode times are
/// rebuilt from the presentation times as a decoder holding the reorder
/// depth the SPS declares would decode them, or as many frames as the
/// rendition's catalog `jitter` spans when the SPS declares none: a stream
/// that keeps to its depth decodes in order, never after it presents, and
/// at its encoder's own decode times when its rate is constant. The first
/// keyframe of a track, and the first after its description changes,
/// carries its configuration, and a discontinuity the publisher marked
/// flags the next frame `DISCONTINUITY`.
pub async fn subscribe(
    broadcast: &moq_net::broadcast::Consumer,
    publisher: &mut Publisher,
) -> Result<(), Error> {
    let mut catalog = moq_mux::catalog::Consumer::<ts::Ext>::new(
        broadcast,
        moq_mux::catalog::CatalogFormat::Hang,
    )
    .await?;
    let mut table = TrackTable::with_tracks(publisher.tracks());
    let mut readers: HashMap<String, Reader> = HashMap::new();
    let mut tasks = JoinSet::new();
    let (frames_in, mut frames) = mpsc::channel(IN_FLIGHT);
    loop {
        tokio::select! {
            biased;
            () = publisher.replaced() => {
                log::info!("a newer session took {} over", publisher.name());
                tasks.abort_all();
                return Ok(());
            }
            Some((id, frame)) = frames.recv() => publisher.emit(TrackEvent::Frame(id, frame)),
            snapshot = catalog.next() => {
                let Some(snapshot) = snapshot? else {
                    break;
                };
                let mut tracks = incoming(&snapshot);
                // A rendition keeps the PID and language it was given while
                // its name is listed, through a snapshot whose `mpegts`
                // section lags.
                for track in &mut tracks {
                    if let Some(reader) = readers.get(&track.name)
                        && is_pid(reader.id)
                        && !is_pid(track.info.id)
                    {
                        track.info.id = reader.id;
                        track.info.language.clone_from(&reader.language);
                    }
                }
                readers.retain(|name, reader| {
                    let kept = tracks
                        .iter()
                        .any(|track| track.name == *name && track.info.id == reader.id);
                    if !kept {
                        reader.task.abort();
                    }
                    kept
                });
                table.apply(tracks.iter().map(|track| track.info.clone()).collect(), publisher);
                for track in tracks {
                    match readers.get(&track.name) {
                        Some(reader) => reader.describe(&track),
                        None => match start(broadcast, &track, &frames_in, &mut tasks) {
                            Ok(reader) => {
                                readers.insert(track.name, reader);
                            }
                            Err(error) => {
                                log::warn!("cannot read MoQ track {}: {error}", track.name);
                            }
                        },
                    }
                }
            }
            Some(done) = tasks.join_next(), if !tasks.is_empty() => {
                if let Ok(Err(error)) = done {
                    log::warn!("a MoQ track ended early: {error}");
                }
            }
        }
    }
    // The catalog ended, and the broadcast with it: its tracks end too, so
    // let in what their readers still read. The hub's disconnect policy
    // decides what becomes of the tracks.
    drop(frames_in);
    while let Some((id, frame)) = frames.recv().await {
        publisher.emit(TrackEvent::Frame(id, frame));
    }
    while let Some(done) = tasks.join_next().await {
        if let Ok(Err(error)) = done {
            log::warn!("a MoQ track ended early: {error}");
        }
    }
    Ok(())
}

/// A rendition being read.
struct Reader {
    id: TrackId,
    language: Option<String>,
    task: AbortHandle,
    /// The rendition's configuration, which the reader attaches to the next
    /// keyframe when it changes.
    config: watch::Sender<CodecParams>,
}

impl Reader {
    fn describe(&self, track: &Incoming) {
        self.config.send_if_modified(|config| {
            let changed = *config != track.info.params;
            if changed {
                *config = track.info.params.clone();
            }
            changed
        });
    }
}

/// Subscribes to a rendition's MoQ track and starts reading it.
fn start(
    broadcast: &moq_net::broadcast::Consumer,
    track: &Incoming,
    frames: &mpsc::Sender<(TrackId, AnyFrame)>,
    tasks: &mut JoinSet<Result<(), Error>>,
) -> Result<Reader, Error> {
    let container = moq_mux::catalog::hang::Container::new(&track.container, track.kind)?;
    let subscription = moq_net::track::Subscription::default().with_max_age(MAX_AGE);
    let consumer = broadcast.track(&track.name)?;
    let (config, configs) = watch::channel(track.info.params.clone());
    let read = Read {
        id: track.info.id,
        shape: track.shape,
        // Only video has frames that depend on others.
        every_frame_key: track.kind != moq_mux::container::Kind::Video,
        clock: track.reordering.map(DecodeClock::new),
        configs,
        frames: frames.clone(),
    };
    let task = match &track.info.params {
        CodecParams::H264(_) => {
            tasks.spawn(read.run::<H264>(consumer, subscription, container))
        }
        CodecParams::H265(_) => {
            tasks.spawn(read.run::<H265>(consumer, subscription, container))
        }
        CodecParams::Av1(_) => {
            tasks.spawn(read.run::<Av1>(consumer, subscription, container))
        }
        CodecParams::Aac(_) => {
            tasks.spawn(read.run::<Aac>(consumer, subscription, container))
        }
        CodecParams::Scte35(_) => {
            tasks.spawn(read.run::<Scte35>(consumer, subscription, container))
        }
        _ => tasks.spawn(read.run::<Opaque>(consumer, subscription, container)),
    };
    Ok(Reader {
        id: track.info.id,
        language: track.info.language.clone(),
        task,
        config,
    })
}

/// What a rendition's reader needs.
struct Read {
    id: TrackId,
    shape: Shape,
    every_frame_key: bool,
    /// Video's decode clock.
    clock: Option<DecodeClock>,
    configs: watch::Receiver<CodecParams>,
    frames: mpsc::Sender<(TrackId, AnyFrame)>,
}

impl Read {
    async fn run<C: Shaped>(
        mut self,
        consumer: moq_net::track::Consumer,
        subscription: moq_net::track::Subscription,
        container: moq_mux::catalog::hang::Container,
    ) -> Result<(), Error> {
        let subscriber = consumer.subscribe(subscription).await?;
        let mut consumer = moq_mux::container::Consumer::new(subscriber, container);
        let mut breaks = consumer.discontinuity();
        // The configuration the next keyframe carries.
        let mut pending = true;
        while let Some(frame) = consumer.read().await? {
            if self.configs.has_changed().unwrap_or(false) {
                self.configs.mark_unchanged();
                pending = true;
                if let Some(clock) = &mut self.clock
                    && let Some(depth) = declared_depth(&self.configs.borrow())
                {
                    clock.declare(depth);
                }
            }
            let mut flags = FrameFlags::NONE;
            if frame.keyframe || self.every_frame_key {
                flags |= FrameFlags::KEY;
            }
            if consumer.discontinuity() != breaks {
                breaks = consumer.discontinuity();
                flags |= FrameFlags::DISCONTINUITY;
            }
            let pts = lumen_time(frame.timestamp);
            let Some(payload) = C::payload(frame.payload, self.shape) else {
                log::debug!("dropping a malformed frame of track {}", self.id);
                continue;
            };
            let mut dts = None;
            if let Some(clock) = &mut self.clock {
                if flags.contains(FrameFlags::DISCONTINUITY) {
                    clock.restart();
                }
                if frame.keyframe
                    && let Some(depth) = C::in_band_depth(&payload)
                {
                    clock.declare(depth);
                }
                dts = Some(clock.dts(pts)).filter(|&dts| dts != pts);
            }
            let mut typed = Frame::<C>::new(pts, payload).with_flags(flags);
            typed.dts = dts;
            if frame.keyframe && pending {
                pending = false;
                typed.config = C::config(&self.configs.borrow()).cloned().map(Arc::new);
            }
            if self
                .frames
                .send((self.id, C::into_any(typed)))
                .await
                .is_err()
            {
                break;
            }
        }
        Ok(())
    }
}

/// A codec whose frames MoQ brings in.
trait Shaped: Codec {
    /// A frame's payload from its bytes on the wire; `None` when they are
    /// malformed.
    fn payload(wire: Bytes, shape: Shape) -> Option<Self::Payload>;

    /// The reorder depth an SPS in a payload declares.
    fn in_band_depth(_payload: &Self::Payload) -> Option<usize> {
        None
    }
}

impl Shaped for H264 {
    fn payload(wire: Bytes, shape: Shape) -> Option<NalUnits> {
        nal_units(wire, shape)
    }

    fn in_band_depth(payload: &NalUnits) -> Option<usize> {
        Nal::H264.in_band_depth(payload.units())
    }
}

impl Shaped for H265 {
    fn payload(wire: Bytes, shape: Shape) -> Option<NalUnits> {
        nal_units(wire, shape)
    }

    fn in_band_depth(payload: &NalUnits) -> Option<usize> {
        Nal::H265.in_band_depth(payload.units())
    }
}

macro_rules! shaped_as_bytes {
    ($($codec:ty),+) => {
        $(impl Shaped for $codec {
            fn payload(wire: Bytes, _shape: Shape) -> Option<Bytes> {
                Some(wire)
            }
        })+
    };
}

shaped_as_bytes!(Av1, Aac, Scte35, Opaque);

/// NAL units from an access unit, behind lengths or in Annex B, each a
/// slice of it.
fn nal_units(wire: Bytes, shape: Shape) -> Option<NalUnits> {
    let units = match shape {
        Shape::Nal {
            length: Some(length),
        } => {
            let mut units = Vec::new();
            let mut rest = &wire[..];
            while !rest.is_empty() {
                let (size, after) = rest.split_at_checked(length)?;
                let size = size
                    .iter()
                    .fold(0usize, |size, &byte| (size << 8) | usize::from(byte));
                let (unit, next) = after.split_at_checked(size)?;
                units.push(wire.slice_ref(unit));
                rest = next;
            }
            units
        }
        _ => cleave::annexb::nal_units(&wire)
            .map(|unit| wire.slice_ref(unit))
            .collect(),
    };
    Some(NalUnits::new(units))
}

/// A MoQ timestamp, exactly, in its own timescale when it fits ours.
fn lumen_time(at: moq_net::Timestamp) -> Timestamp {
    match u32::try_from(at.scale().as_u64())
        .ok()
        .and_then(Timescale::new)
    {
        Some(scale) => {
            Timestamp::new(i64::try_from(at.value()).unwrap_or(i64::MAX), scale)
        }
        None => Timestamp::new(
            i64::try_from(at.as_micros()).unwrap_or(i64::MAX),
            Timescale::MICROS,
        ),
    }
}

/// Decode times for a video track whose frames carry presentation times
/// only, as a decoder holding `depth` pictures for reordering decodes them.
///
/// Such a decoder presents a picture as it decodes the one `depth` places
/// after it in decode order, so each frame decodes at the earliest
/// presentation time no frame has decoded at yet, once `depth` others wait
/// with it. The first frames, before that many wait, step back from the
/// earliest by frame periods.
///
/// A frame presented before the last decode time reorders deeper than
/// declared and raises the depth; one presented far before it opens a new
/// timeline, as a discontinuity does.
#[derive(Debug)]
struct DecodeClock {
    depth: usize,
    frame_rate: Option<FrameRate>,
    /// Presentation times no frame decodes at yet, in microseconds,
    /// earliest first.
    waiting: BinaryHeap<Reverse<i64>>,
    /// The last decode time, in microseconds.
    last: Option<i64>,
}

impl DecodeClock {
    fn new(reordering: Reordering) -> Self {
        Self {
            depth: reordering.depth.unwrap_or(0).min(MAX_DEPTH),
            frame_rate: reordering.frame_rate,
            waiting: BinaryHeap::new(),
            last: None,
        }
    }

    /// Takes on the depth an SPS declares, when deeper.
    fn declare(&mut self, depth: usize) {
        self.depth = self.depth.max(depth.min(MAX_DEPTH));
    }

    /// Opens a new timeline.
    fn restart(&mut self) {
        self.waiting.clear();
        self.last = None;
    }

    fn dts(&mut self, pts: Timestamp) -> Timestamp {
        let pts = pts.rescale(Timescale::MICROS).ticks();
        if let Some(last) = self.last
            && pts <= last
        {
            if last - pts > MAX_REORDER {
                self.restart();
            } else if self.depth < MAX_DEPTH {
                self.depth += 1;
                log::debug!(
                    "video reorders deeper than declared: allowing for {} frames",
                    self.depth
                );
            }
        }
        self.waiting.push(Reverse(pts));
        let dts = if self.waiting.len() > self.depth {
            self.waiting.pop().map_or(pts, |Reverse(at)| at)
        } else {
            let Reverse(earliest) = self.waiting.peek().copied().unwrap_or(Reverse(pts));
            earliest - self.periods(self.depth + 1 - self.waiting.len())
        };
        let dts = match self.last {
            Some(last) if dts <= last => last + 1,
            _ => dts,
        };
        self.last = Some(dts);
        Timestamp::new(dts, Timescale::MICROS)
    }

    /// `n` frame periods in microseconds, or `n` microseconds at an unknown
    /// rate.
    fn periods(&self, n: usize) -> i64 {
        let n = i64::try_from(n).unwrap_or(i64::MAX);
        self.frame_rate
            .map_or(n, |rate| rate.frame_time(n, Timescale::MICROS).ticks())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn us(ticks: i64) -> Timestamp {
        Timestamp::new(ticks, Timescale::MICROS)
    }

    fn clock(depth: Option<usize>, frame_rate: Option<FrameRate>) -> DecodeClock {
        DecodeClock::new(Reordering { depth, frame_rate })
    }

    fn decode(clock: &mut DecodeClock, pts: &[i64]) -> Vec<i64> {
        pts.iter().map(|&pts| clock.dts(us(pts)).ticks()).collect()
    }

    /// A B-pyramid at 25 fps, as x264 encodes one: I P B b b P B b b, in
    /// decode order.
    const PYRAMID: [i64; 9] = [0, 4, 2, 1, 3, 8, 6, 5, 7];

    #[test]
    fn the_declared_depth_gives_the_encoders_decode_times() {
        let pts = PYRAMID.map(|n| n * 40_000);
        let mut clock = clock(Some(2), FrameRate::new(25, 1));
        assert_eq!(
            decode(&mut clock, &pts),
            [-2, -1, 0, 1, 2, 3, 4, 5, 6].map(|n| n * 40_000)
        );
    }

    #[test]
    fn at_an_unknown_rate_the_first_frames_step_back_a_microsecond() {
        let mut clock = clock(Some(2), None);
        assert_eq!(decode(&mut clock, &[0, 160_000, 80_000]), [-2, -1, 0]);
    }

    #[test]
    fn deeper_reordering_than_declared_raises_the_depth() {
        let pts: Vec<i64> = PYRAMID
            .into_iter()
            .chain(PYRAMID.map(|n| n + 8))
            .map(|n| n * 40_000)
            .collect();
        let mut clock = clock(None, FrameRate::new(25, 1));
        let dts = decode(&mut clock, &pts);
        assert!(dts.windows(2).all(|pair| pair[0] < pair[1]), "{dts:?}");
        // The first P-frame's B-frames decode late; the frames after them
        // in time.
        assert!(dts[..2].iter().zip(&pts).all(|(dts, pts)| dts <= pts));
        assert!(dts[5..].iter().zip(&pts[5..]).all(|(dts, pts)| dts <= pts));
        assert!(clock.depth >= 2);
    }

    #[test]
    fn a_frame_far_back_opens_a_new_timeline() {
        let mut clock = clock(Some(0), None);
        assert_eq!(
            decode(&mut clock, &[10_000_000, 10_040_000, 0]),
            [10_000_000, 10_040_000, 0]
        );
        clock.restart();
        assert_eq!(decode(&mut clock, &[-40_000]), [-40_000]);
    }

    #[test]
    fn nal_units_come_from_lengths_or_start_codes() {
        let wire = Bytes::from_static(&[0, 0, 0, 2, 0x67, 0x42, 0, 0, 0, 1, 0x65]);
        let units = nal_units(wire, Shape::Nal { length: Some(4) }).unwrap();
        assert_eq!(units.units(), [&[0x67, 0x42][..], &[0x65][..]]);
        let short = Bytes::from_static(&[0, 0, 0, 9, 0x67]);
        assert!(nal_units(short, Shape::Nal { length: Some(4) }).is_none());
        let annexb = Bytes::from_static(&[0, 0, 0, 1, 0x67, 0x42, 0, 0, 1, 0x65, 0x88]);
        let units = nal_units(annexb, Shape::Nal { length: None }).unwrap();
        assert_eq!(units.units(), [&[0x67, 0x42][..], &[0x65, 0x88][..]]);
    }
}
