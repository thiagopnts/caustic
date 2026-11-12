//! Track lifecycles: tables, configurations, reconnects, replacements, and
//! outputs that follow them.

mod common;

use std::sync::Arc;

use bytes::Bytes;
use common::*;
use lumen::codec::{
    Aac, AvcConfig, H264, Kind, Opaque, OpaqueConfig, OpaqueFormat, Scte35, VideoParams,
};
use lumen::frame::FrameFlags;
use lumen::stage::Emit;
use lumen::time::Timescale;
use lumen::track::{TrackEvent, TrackId, TrackInfo, TrackTable};
use radiant::{Config, End, Lag, TrackChange, TrackError, broadcast};

/// What a TS demuxer declares from a PMT, here with the configurations its
/// parsers have already found.
fn pmt(tracks: &[TrackId]) -> Vec<TrackInfo> {
    tracks
        .iter()
        .map(|&id| {
            if id == VIDEO {
                h264_track(id)
            } else {
                aac_track(id)
            }
        })
        .collect()
}

#[tokio::test]
async fn tracks_follow_the_pmt() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    let mut table = TrackTable::default();

    // PMT version 0: one video and one audio PID.
    table.apply(pmt(&[VIDEO, AUDIO_1]), &mut writer);
    assert_eq!(added(changes.next().await), VIDEO);
    assert_eq!(added(changes.next().await), AUDIO_1);
    let mut video = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut old_audio = reader.track::<Aac>(AUDIO_1, Lag::Live).unwrap();
    writer.emit(TrackEvent::frame(VIDEO, picture(0, true)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(0)));

    // PMT version 1 drops the old audio PID and adds three. The broadcast
    // follows at once.
    table.apply(pmt(&[VIDEO, AUDIO_2, AUDIO_3, AUDIO_4]), &mut writer);
    assert_eq!(changes.next().await, Some(TrackChange::Removed(AUDIO_1)));
    for id in [AUDIO_2, AUDIO_3, AUDIO_4] {
        assert_eq!(added(changes.next().await), id);
    }
    assert!(
        old_audio.next().await.is_some(),
        "its retained frames drain first"
    );
    assert!(old_audio.next().await.is_none());
    assert_eq!(old_audio.end(), Some(End::Removed));

    // Repeating a PMT version changes nothing.
    let version = reader.catalog().borrow().version;
    table.apply(pmt(&[VIDEO, AUDIO_2, AUDIO_3, AUDIO_4]), &mut writer);
    assert_eq!(reader.catalog().borrow().version, version);

    // Video never blinked: same generation, same reader.
    writer.emit(TrackEvent::frame(VIDEO, picture(40, false)));
    assert_eq!(video.next().await.unwrap().frame.pts, at(0));
    assert_eq!(video.next().await.unwrap().frame.pts, at(40));
    let catalog = reader.catalog().borrow().clone();
    let ids: Vec<_> = catalog.tracks.iter().map(|entry| entry.info.id).collect();
    assert_eq!(ids, [VIDEO, AUDIO_2, AUDIO_3, AUDIO_4]);
    assert_eq!(catalog.get(VIDEO).unwrap().generation, video.generation());
}

#[tokio::test]
async fn declared_tracks_take_their_configuration_in_place() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    let mut table = TrackTable::default();
    let declared = || {
        vec![
            TrackInfo::declared::<Aac>(AUDIO_1, Timescale::MPEG),
            TrackInfo::new::<Scte35>(CUES, (), Timescale::MPEG),
        ]
    };

    // The PMT declares AAC audio and SCTE-35 cues before any data arrives.
    // Both join the catalog, the audio with its configuration pending.
    table.apply(declared(), &mut writer);
    match changes.next().await {
        Some(TrackChange::Added(entry)) => {
            assert!(entry.info.is::<Aac>());
            assert_eq!(entry.info.config::<Aac>(), None, "configuration pending");
        }
        other => panic!("expected the audio track, got {other:?}"),
    }
    assert_eq!(added(changes.next().await), CUES);
    let mut listener = reader.track::<Aac>(AUDIO_1, Lag::Live).unwrap();

    // A minute of PMT repetitions and no data at all: the PMT lists both, so
    // both stay, and the repetitions leave the catalog untouched.
    let version = reader.catalog().borrow().version;
    for _ in 0..600 {
        table.apply(declared(), &mut writer);
    }
    assert_eq!(reader.catalog().borrow().version, version);
    assert_eq!(reader.catalog().borrow().tracks.len(), 2);

    // The first ADTS header configures the audio track in place.
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(0)));
    match changes.next().await {
        Some(TrackChange::Updated(entry)) => {
            assert_eq!(entry.info.config::<Aac>(), Some(&aac()));
        }
        other => panic!("expected the configuration, got {other:?}"),
    }
    assert!(
        listener.next().await.is_some(),
        "a reader that claimed it early keeps going"
    );

    // A later PMT version declares it again without a configuration, here to
    // add a language. The configuration its frames revealed stays.
    let mut tagged = declared();
    tagged[0].language = Some("por".into());
    table.apply(tagged, &mut writer);
    match changes.next().await {
        Some(TrackChange::Updated(entry)) => {
            assert_eq!(entry.info.language.as_deref(), Some("por"));
            assert_eq!(entry.info.config::<Aac>(), Some(&aac()));
        }
        other => panic!("expected the language, got {other:?}"),
    }
}

#[tokio::test]
async fn reconnects_reconcile_against_the_last_pmt() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    // The table belongs to the broadcast's ingest, not to the connection.
    let mut table = TrackTable::default();
    table.apply(pmt(&[VIDEO, AUDIO_1]), &mut writer);
    writer.emit(TrackEvent::frame(VIDEO, picture(0, true)));
    let mut video = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    assert!(video.next().await.is_some());
    assert_eq!(added(changes.next().await), VIDEO);
    assert_eq!(added(changes.next().await), AUDIO_1);

    // The connection drops, and the publisher returns with another audio
    // PID. Its first PMT is diffed against the last one.
    table.apply(pmt(&[VIDEO, AUDIO_2]), &mut writer);
    assert_eq!(changes.next().await, Some(TrackChange::Removed(AUDIO_1)));
    assert_eq!(added(changes.next().await), AUDIO_2);

    // Video continues in place, flagged so the timeline splices it.
    let resumed = picture(0, true).with_flags(FrameFlags::DISCONTINUITY);
    writer.emit(TrackEvent::frame(VIDEO, resumed));
    let next = video.next().await.unwrap();
    assert!(next.frame.flags.contains(FrameFlags::DISCONTINUITY));
    let catalog = reader.catalog().borrow().clone();
    assert_eq!(catalog.get(VIDEO).unwrap().generation, video.generation());
}

#[tokio::test]
async fn a_break_flags_the_next_frame_of_the_tracks_it_interrupted() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut table = TrackTable::default();
    table.apply(pmt(&[VIDEO, AUDIO_1, AUDIO_2]), &mut writer);
    let mut video = reader.track::<H264>(VIDEO, Lag::Sequential).unwrap();
    writer.emit(TrackEvent::frame(VIDEO, picture(0, true)));

    // The source breaks off. Its next session drops one audio PID, which a
    // later version declares again, and carries video on the other.
    writer.emit(TrackEvent::Discontinuity);
    table.apply(pmt(&[VIDEO, AUDIO_2]), &mut writer);
    let mut later = pmt(&[VIDEO, AUDIO_1]);
    later.push(h264_track(AUDIO_2));
    table.apply(later, &mut writer);
    let mut returned = reader.track::<Aac>(AUDIO_1, Lag::Sequential).unwrap();
    let mut replaced = reader.track::<H264>(AUDIO_2, Lag::Sequential).unwrap();
    for frame in [picture(40, false), picture(80, false)] {
        writer.emit(TrackEvent::frame(VIDEO, frame));
    }
    writer.emit(TrackEvent::frame(AUDIO_1, audio(40)));
    writer.emit(TrackEvent::frame(AUDIO_2, picture(40, true)));

    let mut flags = Vec::new();
    for _ in 0..3 {
        flags.push(video.next().await.unwrap().frame.flags);
    }
    assert_eq!(
        flags,
        [FrameFlags::KEY, FrameFlags::DISCONTINUITY, FrameFlags::NONE],
        "only the first frame after the break"
    );
    // New generations start after the break; they have nothing to splice.
    assert_eq!(returned.next().await.unwrap().frame.flags, FrameFlags::KEY);
    assert_eq!(replaced.next().await.unwrap().frame.flags, FrameFlags::KEY);
}

#[tokio::test]
async fn a_pid_that_returns_is_a_new_generation() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    let mut table = TrackTable::default();
    table.apply(pmt(&[VIDEO, AUDIO_1]), &mut writer);
    assert_eq!(added(changes.next().await), VIDEO);
    assert_eq!(added(changes.next().await), AUDIO_1);
    let mut first = reader.track::<Aac>(AUDIO_1, Lag::Live).unwrap();

    // Two PMT versions drop the audio PID and bring it back before the
    // output looks again.
    table.apply(pmt(&[VIDEO]), &mut writer);
    table.apply(pmt(&[VIDEO, AUDIO_1]), &mut writer);
    assert!(first.next().await.is_none());
    assert_eq!(first.end(), Some(End::Removed));

    // The output still sees both edges, and the new generation tells the
    // returning track from the one it had.
    assert_eq!(changes.next().await, Some(TrackChange::Removed(AUDIO_1)));
    match changes.next().await {
        Some(TrackChange::Added(entry)) => {
            assert_eq!(entry.info.id, AUDIO_1);
            assert_ne!(entry.generation, first.generation());
        }
        other => panic!("expected the track back, got {other:?}"),
    }
}

#[tokio::test]
async fn another_codec_on_the_same_pid_replaces_the_track() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(0)));
    let mut aac = reader.track::<Aac>(AUDIO_1, Lag::Live).unwrap();
    assert!(aac.next().await.is_some());
    assert_eq!(added(changes.next().await), AUDIO_1);
    assert_eq!(added(changes.next().await), VIDEO);

    // The PMT now declares AC-3 on the same PID: an audio stream we carry
    // without decoding.
    let config = OpaqueConfig {
        kind: Kind::Audio,
        format: OpaqueFormat::Ts {
            stream_type: 0x81,
            descriptors: Bytes::new(),
        },
    };
    writer.emit(TrackEvent::Added(TrackInfo::new::<Opaque>(
        AUDIO_1,
        config,
        Timescale::MPEG,
    )));
    assert!(aac.next().await.is_none());
    assert_eq!(aac.end(), Some(End::Replaced));
    assert_eq!(changes.next().await, Some(TrackChange::Removed(AUDIO_1)));
    match changes.next().await {
        Some(TrackChange::Added(entry)) => {
            assert!(entry.info.is::<Opaque>());
            assert_eq!(
                entry.info.kind(),
                Kind::Audio,
                "an opaque stream keeps its kind"
            );
        }
        other => panic!("expected the replacement, got {other:?}"),
    }
    let catalog = reader.catalog().borrow().clone();
    let ids: Vec<_> = catalog.tracks.iter().map(|entry| entry.info.id).collect();
    assert_eq!(ids, [AUDIO_1, VIDEO], "the replacement keeps its place");
    assert!(reader.track::<Opaque>(AUDIO_1, Lag::Live).is_ok());
}

#[test]
fn catalog_updates_are_observable_and_typed_in_place() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut catalog = reader.catalog();
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    assert!(catalog.has_changed().unwrap());
    let version = catalog.borrow_and_update().version;

    // Same id, same codec, new resolution: an in-place update of the same
    // track, which readers keep following.
    let reader_before = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let smaller = AvcConfig {
        video: VideoParams {
            width: 1280,
            height: 720,
            ..avc(1080).video
        },
        ..avc(1080)
    };
    writer.emit(TrackEvent::Added(TrackInfo::new::<H264>(
        VIDEO,
        smaller.clone(),
        Timescale::MPEG,
    )));
    let updated = catalog.borrow_and_update().clone();
    assert!(updated.version > version);
    let entry = updated.get(VIDEO).unwrap();
    assert_eq!(entry.info.config::<H264>(), Some(&smaller));
    assert_eq!(entry.generation, reader_before.generation());

    writer.emit(TrackEvent::Removed(VIDEO));
    assert!(catalog.borrow_and_update().tracks.is_empty());
}

#[tokio::test]
async fn outputs_wait_for_tracks_and_are_released_when_the_broadcast_ends() {
    // An output attached before the PMT waits for the first track.
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    assert!(now(changes.next()).is_none(), "nothing to report yet");
    let waiter = tokio::spawn(async move { changes.next().await });
    tokio::task::yield_now().await;
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    assert_eq!(added(waiter.await.unwrap()), VIDEO);

    // One attached to a broadcast that ends without tracks is released at
    // once, rather than waiting on a stream that will never produce any.
    let (writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    let waiter = tokio::spawn(async move { changes.next().await });
    tokio::task::yield_now().await;
    drop(writer);
    assert_eq!(waiter.await.unwrap(), None);

    // A broadcast that ends with tracks reports their removal first.
    let (mut writer, reader) = broadcast(Config::default());
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    let mut changes = reader.tracks();
    assert_eq!(added(changes.next().await), AUDIO_1);
    drop(writer);
    assert_eq!(changes.next().await, Some(TrackChange::Removed(AUDIO_1)));
    assert_eq!(changes.next().await, None);
}

#[test]
fn typed_handles_refuse_another_codec() {
    let (mut writer, reader) = broadcast(Config::default());
    let err = writer.create_track::<Aac>(h264_track(VIDEO)).unwrap_err();
    assert_eq!(
        err,
        TrackError::CodecMismatch {
            track: VIDEO,
            expected: "Aac",
            found: "H264"
        }
    );
    assert_eq!(err.to_string(), "track 256 is H264, not Aac");
    assert!(
        reader.catalog().borrow().tracks.is_empty(),
        "nothing was announced"
    );
    assert_eq!(
        reader.track::<H264>(VIDEO, Lag::Live).err(),
        Some(TrackError::Unknown(VIDEO))
    );
}

#[tokio::test]
async fn configurations_frames_reveal_describe_their_tracks() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut changes = reader.tracks();
    writer.emit(TrackEvent::Added(TrackInfo::declared::<H264>(
        VIDEO,
        Timescale::MPEG,
    )));
    assert_eq!(added(changes.next().await), VIDEO);

    writer.emit(TrackEvent::frame(
        VIDEO,
        picture(0, true).with_config(Arc::new(avc(720))),
    ));
    match changes.next().await {
        Some(TrackChange::Updated(entry)) => {
            assert_eq!(entry.info.config::<H264>(), Some(&avc(720)));
        }
        other => panic!("expected the configuration, got {other:?}"),
    }
    let late = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    assert_eq!(late.config(), Some(&avc(720)), "a late joiner knows it");

    // The same configuration again changes nothing.
    let version = reader.catalog().borrow().version;
    writer.emit(TrackEvent::frame(
        VIDEO,
        picture(40, true).with_config(Arc::new(avc(720))),
    ));
    assert_eq!(reader.catalog().borrow().version, version);
}
