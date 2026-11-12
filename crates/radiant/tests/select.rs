//! Typed selection out of a broadcast's catalog.

mod common;

use std::sync::Arc;

use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, Av1, Av1Config, H264, H265, NalUnits, Scte35};
use lumen::frame::Frame;
use lumen::stage::{Emit, Inline, Stage, map_codec};
use lumen::time::{FrameRate, Timescale};
use lumen::timecode::{Counting, Timecode};
use lumen::track::{TrackEvent, TrackId, TrackInfo};
use radiant::{Config, Lag, Select, Selection, TrackError, TrackReader, broadcast};

/// A broadcast with one video and two audio tracks.
fn program() -> (radiant::BroadcastWriter, radiant::BroadcastReader) {
    let (mut writer, reader) = broadcast(Config::default());
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_2)));
    (writer, reader)
}

#[tokio::test]
async fn typed_selection_destructures_the_catalog() {
    let (mut writer, reader) = program();
    writer.emit(TrackEvent::frame(VIDEO, picture(0, true)));

    type Layout = (
        TrackReader<H264>,
        Vec<TrackReader<Aac>>,
        Option<TrackReader<Scte35>>,
    );
    let (mut video, audio, cues): Layout = reader.select().unwrap();
    assert_eq!(audio.len(), 2);
    assert!(cues.is_none());
    assert_eq!(video.config(), Some(&avc(1080)));
    assert!(video.next().await.unwrap().frame.is_key());
}

#[test]
fn selection_errors_name_what_is_missing() {
    let (_writer, reader) = program();
    let missing = reader.select::<(TrackReader<H265>,)>().err();
    assert_eq!(missing, Some(TrackError::Missing { codec: "H265" }));
    assert_eq!(missing.unwrap().to_string(), "no unclaimed H265 track");

    // A failed optional group releases its partial claim on an AAC track.
    type Partial = (
        Option<(TrackReader<Aac>, TrackReader<H265>)>,
        Vec<TrackReader<Aac>>,
    );
    let (pair, audio): Partial = reader.select().unwrap();
    assert!(pair.is_none());
    assert_eq!(audio.len(), 2);

    assert_eq!(
        reader.track::<Aac>(VIDEO, Lag::Live).err(),
        Some(TrackError::CodecMismatch {
            track: VIDEO,
            expected: "Aac",
            found: "H264"
        })
    );
    assert!(reader.select::<[TrackReader<Aac>; 2]>().is_ok());
    assert!(reader.select::<[TrackReader<Aac>; 3]>().is_err());
}

/// Any video track, whatever its codec.
enum AnyVideo {
    H264(TrackReader<H264>),
    H265(TrackReader<H265>),
    Av1(TrackReader<Av1>),
}

impl AnyVideo {
    fn id(&self) -> TrackId {
        match self {
            Self::H264(track) => track.info().id,
            Self::H265(track) => track.info().id,
            Self::Av1(track) => track.info().id,
        }
    }
}

impl Select for AnyVideo {
    fn select(selection: &mut Selection<'_>) -> Result<Self, TrackError> {
        let Some(next) = selection.peek(|t| t.video().is_some()).cloned() else {
            return Err(TrackError::Missing { codec: "video" });
        };
        let this = |t: &TrackInfo| t.id == next.id;
        if next.is::<H265>() {
            selection.claim(this).map(Self::H265)
        } else if next.is::<Av1>() {
            selection.claim(this).map(Self::Av1)
        } else {
            selection.claim(this).map(Self::H264)
        }
    }
}

#[test]
fn renditions_select_by_codec_and_shape() {
    const V1: TrackId = TrackId(1);
    const V2: TrackId = TrackId(2);
    const V3: TrackId = TrackId(3);
    let (mut writer, reader) = broadcast(Config::default());
    let av1 = Av1Config {
        record: Bytes::from_static(&[0x81, 0x08, 0x0c, 0x00]),
        video: video(1080),
    };
    writer.emit(TrackEvent::Added(TrackInfo::new::<H264>(
        V1,
        avc(1080),
        Timescale::MPEG,
    )));
    writer.emit(TrackEvent::Added(TrackInfo::new::<H264>(
        V2,
        avc(720),
        Timescale::MPEG,
    )));
    writer.emit(TrackEvent::Added(TrackInfo::new::<Av1>(
        V3,
        av1,
        Timescale::MPEG,
    )));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_2)));

    // Claim the 720p rendition first, then every other video track of any
    // codec, then every audio track.
    let mut selection = reader.selection(Lag::Live);
    let small: TrackReader<H264> = selection
        .claim(|t| t.video().is_some_and(|v| v.height == 720))
        .unwrap();
    assert_eq!(small.info().id, V2);
    let (rest, audio) =
        <(Vec<AnyVideo>, Vec<TrackReader<Aac>>)>::select(&mut selection).unwrap();
    assert!(matches!(
        rest.as_slice(),
        [AnyVideo::H264(_), AnyVideo::Av1(_)]
    ));
    assert_eq!(rest.iter().map(AnyVideo::id).collect::<Vec<_>>(), [V1, V3]);
    assert_eq!(audio.len(), 2);

    // An audio-only feed selects through the same layout, video left out.
    let (mut radio_writer, radio) = broadcast(Config::default());
    radio_writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    let (picture, sound): (Option<AnyVideo>, Vec<TrackReader<Aac>>) =
        radio.select().unwrap();
    assert!(picture.is_none());
    assert_eq!(sound.len(), 1);
}

/// Lifts SEI timecode into typed frame metadata. The toy SEI here is
/// `[nal type 6, payload type 136, h, m, s, f]`.
struct ParseTimecode {
    counting: Counting,
}

impl Stage for ParseTimecode {
    type In = Frame<H264>;
    type Out = Frame<H264>;

    fn push(&mut self, mut frame: Frame<H264>, out: &mut impl Emit<Frame<H264>>) {
        let label = frame
            .payload
            .units()
            .iter()
            .find_map(|unit| match unit.as_ref() {
                [0x06, 136, h, m, s, f] => Some((*h, *m, *s, *f)),
                _ => None,
            });
        if let Some((h, m, s, f)) = label
            && let Some(timecode) = Timecode::from_label(h, m, s, f, self.counting)
        {
            frame.meta.insert(timecode);
        }
        out.emit(frame);
    }
}

impl Inline for ParseTimecode {}

#[tokio::test]
async fn readers_share_frames_with_their_metadata() {
    let counting = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    let mut parse =
        map_codec::<H264, _, _>(move |_: &TrackInfo| ParseTimecode { counting });
    let (mut writer, reader) = broadcast(Config::default());
    parse.push(TrackEvent::Added(h264_track(VIDEO)), &mut writer);
    let mut first = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut second = reader.track::<H264>(VIDEO, Lag::Live).unwrap();

    let sei = Bytes::from_static(&[0x06, 136, 0, 59, 59, 29]);
    let units = NalUnits::new(vec![sei, Bytes::from_static(IDR)]);
    let frame = Frame::<H264>::new(at(0), units).key();
    parse.push(TrackEvent::frame(VIDEO, frame), &mut writer);

    let (a, b) = (first.next().await.unwrap(), second.next().await.unwrap());
    assert!(
        Arc::ptr_eq(&a.frame, &b.frame),
        "one frame, metadata included"
    );
    let timecode = a.frame.meta.get::<Timecode>().unwrap();
    assert_eq!(timecode.to_string(), "00:59:59;29");
}
