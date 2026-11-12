//! Frame metadata: typed access, and timecode lifted from SEI.

mod common;

use bytes::Bytes;
use common::*;
use lumen::codec::{Codec, H264, NalUnits};
use lumen::frame::Frame;
use lumen::meta::{CaptionData, Meta, Metadata, OpaqueMeta, Scheme};
use lumen::stage::{Emit, Inline, Stage, map_codec};
use lumen::time::FrameRate;
use lumen::timecode::{Counting, Timecode};
use lumen::track::{TrackEvent, TrackInfo};

#[test]
fn metadata_is_typed_and_replaced_by_kind() {
    let df = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    let mut meta = Metadata::default();
    assert!(meta.is_empty());
    meta.insert(Timecode::from_frame(1, df));
    meta.insert(CaptionData {
        cc_data: Bytes::from_static(&[0xfc, 0x94, 0x2c]),
    });
    meta.insert(Timecode::from_frame(2, df));
    assert_eq!(meta.len(), 2, "a second timecode replaces the first");
    assert_eq!(meta.get::<Timecode>().map(|t| t.frame()), Some(2));

    // Opaque payloads accumulate instead.
    let unregistered = |payload: &'static [u8]| {
        Meta::Opaque(OpaqueMeta {
            scheme: Scheme::Sei { payload_type: 5 },
            payload: Bytes::from_static(payload),
        })
    };
    meta.push(unregistered(b"first"));
    meta.push(unregistered(b"second"));
    let opaque = meta.iter().filter(|m| matches!(m, Meta::Opaque(_))).count();
    assert_eq!(opaque, 2);
    assert_eq!(
        meta.get::<OpaqueMeta>().map(|m| m.payload.as_ref()),
        Some(b"first".as_slice())
    );
}

/// Lifts SEI timecode into typed frame metadata. The toy SEI here is
/// `[nal type 6, payload type 136, h, m, s, f]`; a real parser reads the
/// H.264 `pic_timing` or H.265 `time_code` syntax.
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

#[test]
fn sei_timecode_rides_with_its_frame() {
    let counting = Counting::for_rate(FrameRate::FPS_29_97).unwrap();
    let mut parse =
        map_codec::<H264, _, _>(move |_: &TrackInfo| ParseTimecode { counting });
    let mut out = Vec::new();
    parse.push(TrackEvent::Added(h264_track(VIDEO)), &mut out);

    let sei = Bytes::from_static(&[0x06, 136, 0, 59, 59, 29]);
    let units = NalUnits::new(vec![sei.clone(), Bytes::from_static(IDR)]);
    let frame = Frame::<H264>::new(at(0), units).key();
    parse.push(TrackEvent::frame(VIDEO, frame), &mut out);

    let [frame] = frames::<H264>(&out, VIDEO).try_into().unwrap();
    let timecode = frame.meta.get::<Timecode>().unwrap();
    assert_eq!(timecode.to_string(), "00:59:59;29");
    assert_eq!(timecode.offset(1).to_string(), "01:00:00;00");
    assert_eq!(frame.payload.units()[0], sei, "the bitstream keeps its SEI");
}

#[test]
fn codec_agnostic_stages_reach_metadata_through_any_frame() {
    let mut frame = H264::into_any(picture(0, &[IDR]));
    assert!(frame.meta().is_empty());
    frame.meta_mut().insert(CaptionData {
        cc_data: Bytes::from_static(&[0xfc, 0x80, 0x80]),
    });
    let typed = H264::try_from_any(frame).unwrap();
    assert!(typed.meta.get::<CaptionData>().is_some());
}
