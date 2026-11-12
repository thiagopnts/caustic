//! Interleaving a broadcast: frames in decode order across tracks, tracks
//! that change, tracks with nothing to deliver, and lossless reading that
//! holds the writer back.

mod common;

use std::time::Duration;

use bytes::Bytes;
use common::*;
use lumen::codec::{Aac, AacConfig, AudioParams, H264, Scte35};
use lumen::frame::Frame;
use lumen::stage::Emit;
use lumen::time::Timescale;
use lumen::track::{TrackEvent, TrackInfo};
use radiant::{BroadcastWriter, Config, Interleave, Lag, TrackHandle, broadcast};

/// What the interleave has now: `+id`, `-id`, and `id@ms` for frames.
fn drain(interleave: &mut Interleave) -> Vec<String> {
    let mut events = Vec::new();
    while let Some(Some(event)) = now(interleave.next()) {
        events.push(describe(&event));
    }
    events
}

fn describe(event: &TrackEvent) -> String {
    match event {
        TrackEvent::Added(info) => format!("+{}", info.id),
        TrackEvent::Removed(id) => format!("-{id}"),
        TrackEvent::Frame(id, frame) => format!("{id}@{}", frame.dts().ticks() / 90),
        other => format!("{other:?}"),
    }
}

fn cue(ms: i64) -> Frame<Scte35> {
    Frame::new(at(ms), Bytes::from_static(&[0xFC])).key()
}

#[test]
fn frames_come_out_in_decode_order() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut interleave = reader.interleave(Lag::Sequential);
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    assert_eq!(drain(&mut interleave), ["+256", "+257"]);

    // Audio arrives ahead of the video it goes with: the interleave waits
    // for the video.
    for ms in [0, 21, 42] {
        writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
    }
    assert_eq!(drain(&mut interleave), Vec::<String>::new());
    writer.emit(TrackEvent::frame(VIDEO, picture(0, true)));
    // Audio at 21 ms waits too: the next video frame may come before it.
    assert_eq!(drain(&mut interleave), ["256@0", "257@0"]);
    writer.emit(TrackEvent::frame(VIDEO, picture(33, false)));
    writer.emit(TrackEvent::frame(VIDEO, picture(66, false)));
    assert_eq!(drain(&mut interleave), ["257@21", "256@33", "257@42"]);

    // The end lets everything out, in order, each track leaving once its
    // frames are out.
    writer.emit(TrackEvent::frame(AUDIO_1, audio(63)));
    drop(writer);
    assert_eq!(drain(&mut interleave), ["257@63", "-257", "256@66", "-256"]);
    assert!(matches!(now(interleave.next()), Some(None)), "ended");
}

#[test]
fn tracks_with_nothing_to_deliver_hold_frames_back_only_so_long() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut interleave = reader
        .interleave(Lag::Live)
        .max_delay(Duration::from_millis(100));
    // The table declares video that never comes, and cues that come once.
    writer.emit(TrackEvent::Added(TrackInfo::declared::<H264>(
        VIDEO,
        Timescale::MPEG,
    )));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(TrackInfo::new::<Scte35>(
        CUES,
        (),
        Timescale::MPEG,
    )));
    for ms in (0..=80).step_by(20) {
        writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
    }
    assert_eq!(
        drain(&mut interleave),
        ["+256", "+257", "+496"],
        "within 100 ms"
    );
    writer.emit(TrackEvent::frame(AUDIO_1, audio(100)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(120)));
    // Audio is 100 ms ahead of where the video joined: the interleave goes
    // on without it, and without waiting for the cues either.
    assert_eq!(
        drain(&mut interleave),
        [
            "257@0", "257@20", "257@40", "257@60", "257@80", "257@100", "257@120"
        ]
    );
    writer.emit(TrackEvent::frame(AUDIO_1, audio(140)));
    assert_eq!(
        drain(&mut interleave),
        ["257@140"],
        "no waiting from then on"
    );
    // A cue comes out as soon as it is read.
    writer.emit(TrackEvent::frame(CUES, cue(150)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(160)));
    assert_eq!(drain(&mut interleave), ["496@150", "257@160"]);
}

#[test]
fn lossless_interleaves_wait_for_sparse_tracks_too() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut interleave = reader
        .interleave(Lag::Lossless)
        .max_delay(Duration::from_millis(100));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(TrackInfo::new::<Scte35>(
        CUES,
        (),
        Timescale::MPEG,
    )));
    for ms in [0, 20, 40] {
        writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
    }
    writer.emit(TrackEvent::frame(CUES, cue(30)));
    assert_eq!(
        drain(&mut interleave),
        ["+257", "+496", "257@0", "257@20", "496@30"]
    );
    // After the cue, audio waits until it is 100 ms past it.
    writer.emit(TrackEvent::frame(AUDIO_1, audio(120)));
    assert_eq!(drain(&mut interleave), Vec::<String>::new());
    writer.emit(TrackEvent::frame(AUDIO_1, audio(140)));
    assert_eq!(drain(&mut interleave), ["257@40", "257@120", "257@140"]);
}

#[test]
fn the_interleave_follows_track_changes() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut interleave = reader.interleave(Lag::Sequential);
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_2)));
    writer.emit(TrackEvent::frame(AUDIO_1, audio(0)));
    writer.emit(TrackEvent::frame(AUDIO_2, audio(0)));
    assert_eq!(drain(&mut interleave), ["+257", "+258", "257@0", "258@0"]);

    // 0x102 leaves and comes back as a new generation, and 0x103 joins.
    writer.emit(TrackEvent::frame(AUDIO_2, audio(20)));
    writer.emit(TrackEvent::Removed(AUDIO_2));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_2)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_3)));
    for id in [AUDIO_1, AUDIO_2, AUDIO_3] {
        writer.emit(TrackEvent::frame(id, audio(40)));
    }
    assert_eq!(
        drain(&mut interleave),
        [
            "+259", "258@20", "-258", "+258", "257@40", "258@40", "259@40"
        ]
    );

    // A configuration that comes in a frame announces the track again.
    let declared = TrackInfo::declared::<Aac>(AUDIO_4, Timescale::MPEG);
    writer.emit(TrackEvent::Added(declared));
    let mut events = Vec::new();
    while let Some(Some(event)) = now(interleave.next()) {
        events.push(event);
    }
    let mut first = audio(60);
    first.config = Some(aac().into());
    writer.emit(TrackEvent::frame(AUDIO_4, first));
    while let Some(Some(event)) = now(interleave.next()) {
        events.push(event);
    }
    let configured: Vec<bool> = events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) if info.id == AUDIO_4 => {
                Some(info.params.is_configured())
            }
            _ => None,
        })
        .collect();
    assert_eq!(configured, [false, true]);
}

/// A writer of one audio track whose groups hold one frame each.
fn small() -> (BroadcastWriter, radiant::BroadcastReader, TrackHandle<Aac>) {
    let (mut writer, reader) = broadcast(Config {
        retain_groups: 2,
        sync_group_frames: 1,
        max_group_frames: 4,
    });
    let track = writer.create_track::<Aac>(aac_track(AUDIO_1)).unwrap();
    (writer, reader, track)
}

#[test]
fn lossless_readers_hold_the_writer_back() {
    let (mut writer, reader, track) = small();
    let mut lossless = reader.track::<Aac>(AUDIO_1, Lag::Lossless).unwrap();
    assert!(now(writer.ready()).is_some(), "nothing held yet");
    for ms in 0..10 {
        writer.write(&track, audio(ms));
    }
    assert!(
        now(writer.ready()).is_none(),
        "ten groups held, two retained"
    );

    // The lossless reader gets everything, and lets go as it reads.
    for ms in 0..9 {
        let delivery = now(lossless.next()).flatten().unwrap();
        assert_eq!((delivery.frame.pts, delivery.skipped), (at(ms), 0));
    }
    assert!(now(writer.ready()).is_some(), "back within the retention");
    drop(lossless);
    for ms in 10..20 {
        writer.write(&track, audio(ms));
    }
    assert!(
        now(writer.ready()).is_some(),
        "a dropped reader holds nothing"
    );
}

#[test]
fn a_lossless_interleave_holds_tracks_from_their_first_frame() {
    let (mut writer, reader) = broadcast(Config {
        retain_groups: 1,
        sync_group_frames: 1,
        max_group_frames: 2,
    });
    // The interleave exists before the tracks do, as an output that
    // subscribed early.
    let mut interleave = reader.interleave(Lag::Lossless);
    writer.emit(TrackEvent::Added(h264_track(VIDEO)));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    for n in 0..8 {
        writer.emit(TrackEvent::frame(VIDEO, picture(n * 40, n % 4 == 0)));
        writer.emit(TrackEvent::frame(AUDIO_1, audio(n * 40)));
    }
    assert!(now(writer.ready()).is_none(), "held past the retention");
    drop(writer);
    let events = drain(&mut interleave);
    let frames: Vec<_> = events.iter().filter(|event| event.contains('@')).collect();
    assert_eq!(frames.len(), 16, "every frame: {events:?}");
    assert_eq!(&events[..4], ["+256", "+257", "256@0", "257@0"]);
}

#[test]
fn dropping_a_lossless_interleave_lets_go_of_every_track() {
    let (mut writer, reader, track) = small();
    let interleave = reader.interleave(Lag::Lossless);
    for ms in 0..10 {
        writer.write(&track, audio(ms));
    }
    assert!(now(writer.ready()).is_none());
    drop(interleave);
    assert!(now(writer.ready()).is_some());
}

#[test]
fn a_new_generation_never_holds_a_paced_source_back() {
    let (mut writer, reader) = broadcast(Config::default());
    let mut interleave = reader.interleave(Lag::Lossless);
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    writer.emit(TrackEvent::Added(TrackInfo::new::<Scte35>(
        CUES,
        (),
        Timescale::MPEG,
    )));
    for ms in (0..=500).step_by(20) {
        writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
    }
    writer.emit(TrackEvent::frame(CUES, cue(300)));
    // The PID leaves and comes back as a new generation, which waits for
    // the old one to drain, behind the cues it waits for.
    writer.emit(TrackEvent::Removed(AUDIO_1));
    writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    let mut events = drain(&mut interleave);
    // A source that waits for `ready` before each write.
    for ms in (520..=4_000).step_by(20) {
        assert!(now(writer.ready()).is_some(), "the source waits at {ms} ms");
        writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
        events.extend(drain(&mut interleave));
    }
    drop(writer);
    events.extend(drain(&mut interleave));
    let frames = events.iter().filter(|event| event.contains('@')).count();
    assert_eq!(frames, 26 + 1 + 175, "every frame");
    let generations: Vec<&String> = events.iter().filter(|e| !e.contains('@')).collect();
    assert_eq!(
        generations,
        ["+257", "+496", "-257", "+257", "-496", "-257"]
    );
    let changed = events.iter().position(|e| e == "-257").unwrap();
    assert_eq!(
        events[changed - 1],
        "257@500",
        "the old generation drains first"
    );
}

#[test]
fn a_new_configuration_comes_out_with_the_frame_that_carries_it() {
    for lag in [Lag::Live, Lag::Lossless] {
        let (mut writer, reader) = broadcast(Config::default());
        let mut interleave = reader.interleave(lag);
        writer.emit(TrackEvent::Added(aac_track(AUDIO_1)));
        for ms in (0..=100).step_by(20) {
            writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
        }
        let mut events = Vec::new();
        while let Some(Some(event)) = now(interleave.next()) {
            events.push(event);
        }
        for ms in (120..=200).step_by(20) {
            writer.emit(TrackEvent::frame(AUDIO_1, audio(ms)));
        }
        let mono = AacConfig {
            audio_specific_config: Bytes::from_static(&[0x11, 0x88]),
            audio: AudioParams {
                channels: 1,
                ..aac().audio
            },
        };
        let mut switch = audio(220);
        switch.config = Some(mono.clone().into());
        writer.emit(TrackEvent::frame(AUDIO_1, switch));
        while let Some(Some(event)) = now(interleave.next()) {
            events.push(event);
        }
        let described: Vec<String> = events
            .iter()
            .map(|event| match event {
                TrackEvent::Added(info) => {
                    format!("+{}", info.config::<Aac>().unwrap().audio.channels)
                }
                other => describe(other),
            })
            .collect();
        assert_eq!(
            described[described.len() - 3..],
            ["257@200", "+1", "257@220"],
            "{lag:?}: {described:?}"
        );
        assert_eq!(described.iter().filter(|e| e.starts_with('+')).count(), 2);
    }
}
