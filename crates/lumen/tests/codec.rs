//! Codecs, frames, and their dynamic forms.

mod common;

use std::sync::Arc;

use bytes::Bytes;
use common::*;
use lumen::codec::{
    Aac, AnyFrame, Av1, Codec, H264, H265, Kind, NalUnits, Opaque, OpaqueConfig,
    OpaqueFormat, ParamsVisitor, Scte35,
};
use lumen::frame::FrameFlags;
use lumen::time::Timescale;
use lumen::track::{TrackId, TrackInfo};

#[test]
fn any_frame_round_trips_through_its_codec() {
    let erased: AnyFrame = H264::into_any(picture(0, &[IDR]));
    assert!(erased.is_key());
    assert_eq!(erased.codec(), "H264");
    let erased = Aac::try_from_any(erased).unwrap_err();
    let typed = H264::try_from_any(erased).unwrap();
    assert_eq!(typed.payload.units(), [Bytes::from_static(IDR)]);
}

#[test]
fn length_prefixed_forms_are_built_once() {
    let units = NalUnits::new(vec![
        Bytes::from_static(&[0x67, 0x64]),
        Bytes::from_static(IDR),
    ]);
    let first = units.length_prefixed().clone();
    assert_eq!(
        first.as_ref(),
        &[0, 0, 0, 2, 0x67, 0x64, 0, 0, 0, 2, 0x65, 0x88]
    );
    assert_eq!(
        units.length_prefixed().as_ptr(),
        first.as_ptr(),
        "shared, not rebuilt"
    );
    assert!(NalUnits::default().length_prefixed().is_empty());
}

#[test]
fn track_descriptions_expose_kind_and_shape() {
    let track = h264_track(VIDEO);
    assert_eq!(track.kind(), Kind::Video);
    assert_eq!(track.video().map(|v| v.height), Some(1080));
    assert_eq!(track.audio(), None);
    assert!(track.is::<H264>() && !track.is::<H265>());
    assert_eq!(
        aac_track(AUDIO_1).audio().map(|a| a.sample_rate),
        Some(48_000)
    );
    assert_eq!(
        TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG).kind(),
        Kind::Data
    );
    assert_eq!(TrackId(256).to_string(), "256");
}

#[test]
fn declared_tracks_know_their_codec_before_their_configuration() {
    let declared = TrackInfo::declared::<Av1>(VIDEO, Timescale::MPEG);
    assert!(declared.is::<Av1>());
    assert!(!declared.params.is_configured());
    assert_eq!(declared.config::<Av1>(), None);
    assert_eq!(declared.video(), None);
    assert_eq!(declared.kind(), Kind::Video);
    assert!(h264_track(VIDEO).params.is_configured());
}

#[test]
fn opaque_streams_keep_their_kind() {
    let config = OpaqueConfig {
        kind: Kind::Audio,
        format: OpaqueFormat::Ts {
            stream_type: 0x81,
            descriptors: Bytes::new(),
        },
    };
    let ac3 = TrackInfo::new::<Opaque>(AUDIO_1, config.clone(), Timescale::MPEG);
    assert_eq!(ac3.kind(), Kind::Audio);
    assert_eq!(ac3.params.name(), "Opaque");
    assert_eq!(ac3.config::<Opaque>(), Some(&config));
}

#[test]
fn params_visitors_reach_typed_configurations() {
    struct Describe;

    impl ParamsVisitor for Describe {
        type Output = (&'static str, bool);

        fn visit<C: Codec>(self, config: Option<&C::Config>) -> Self::Output {
            (C::NAME, config.is_some())
        }
    }

    assert_eq!(h264_track(VIDEO).params.visit(Describe), ("H264", true));
    let declared = TrackInfo::declared::<Aac>(AUDIO_1, Timescale::MPEG);
    assert_eq!(declared.params.visit(Describe), ("Aac", false));
}

#[test]
fn frames_carry_timing_flags_and_configuration() {
    let frame = picture(40, &[IDR])
        .with_dts(at(0))
        .with_config(Arc::new(avc(720)));
    assert!(frame.is_key());
    assert_eq!((frame.pts, frame.dts()), (at(40), at(0)));
    assert_eq!(frame.config.as_deref(), Some(&avc(720)));

    let mut any = H264::into_any(frame);
    assert_eq!((any.pts(), any.dts()), (at(40), at(0)));
    assert_eq!(any.config_params(), Some(H264::params(Some(avc(720)))));
    assert_eq!(H264::into_any(picture(0, &[SLICE])).config_params(), None);
    let (pts, _) = any.times_mut();
    *pts = at(80);
    assert_eq!(any.pts(), at(80));

    assert_eq!(picture(0, &[SLICE]).dts(), at(0), "dts defaults to pts");
    let flags = FrameFlags::KEY | FrameFlags::CORRUPT;
    assert!(
        flags.contains(FrameFlags::CORRUPT) && !flags.contains(FrameFlags::DISCONTINUITY)
    );
    assert_eq!(format!("{flags:?}"), "{KEY, CORRUPT}");
}
