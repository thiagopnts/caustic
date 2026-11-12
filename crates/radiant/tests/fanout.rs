//! Fan-out: shared frames, whole groups, lag policies, and bounded retention.

mod common;

use std::sync::Arc;

use common::*;
use lumen::codec::{Aac, H264};
use lumen::time::Timestamp;
use radiant::{Config, Delivery, End, Lag, TrackReader, broadcast};

/// Everything `reader` can take without waiting.
fn drain<C: lumen::codec::Codec>(reader: &mut TrackReader<C>) -> Vec<Delivery<C>> {
    std::iter::from_fn(|| now(reader.next()).flatten()).collect()
}

#[test]
fn every_reader_shares_every_frame() {
    let (mut writer, reader) = broadcast(Config::default());
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    let mut first = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut second = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    writer.write(&video, picture(0, true));
    let a = now(first.next()).flatten().unwrap();
    let b = now(second.next()).flatten().unwrap();
    assert!(Arc::ptr_eq(&a.frame, &b.frame), "one frame, shared");
}

#[test]
fn late_joiners_replay_the_current_group_from_its_keyframe() {
    let (mut writer, reader) = broadcast(Config::default());
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    for frame in gop(0, 2).into_iter().chain(gop(120, 1)) {
        writer.write(&video, frame);
    }
    let mut late = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let replay: Vec<(u64, u64, Timestamp)> = drain(&mut late)
        .into_iter()
        .map(|d| (d.group, d.index, d.frame.pts))
        .collect();
    assert_eq!(
        replay,
        [(1, 0, at(120)), (1, 1, at(160))],
        "exactly the current GOP, keyframe first"
    );
}

#[test]
fn frames_before_the_first_sync_point_are_dropped() {
    let (mut writer, reader) = broadcast(Config::default());
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    let mut early = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    writer.write(&video, picture(0, false));
    writer.write(&video, picture(40, false));
    assert!(now(early.next()).is_none(), "nothing decodable yet");
    writer.write(&video, picture(80, true));
    let first = now(early.next()).flatten().unwrap();
    assert_eq!((first.group, first.index, first.frame.pts), (0, 0, at(80)));
}

#[test]
fn oversized_groups_are_never_handed_out_truncated() {
    let config = Config {
        max_group_frames: 4,
        ..Config::default()
    };
    let (mut writer, reader) = broadcast(config);
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    writer.write(&video, picture(0, true));
    let mut keeping_up = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut stalled = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    assert_eq!(now(keeping_up.next()).flatten().unwrap().index, 0);
    assert_eq!(now(stalled.next()).flatten().unwrap().index, 0);

    // The GOP runs past the cap, so its oldest frames are dropped. A reader
    // at the edge misses nothing.
    for i in 1..=6 {
        writer.write(&video, picture(i * 40, false));
        let delivery = now(keeping_up.next()).flatten().unwrap();
        assert_eq!(delivery.index, i as u64);
    }

    // A reader the drop left behind, and a late joiner, both wait for the
    // next keyframe rather than take the group's tail.
    let mut late = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    assert!(now(stalled.next()).is_none());
    assert!(now(late.next()).is_none());

    writer.write(&video, picture(280, true));
    let resumed = now(stalled.next()).flatten().unwrap();
    assert_eq!((resumed.group, resumed.index, resumed.skipped), (1, 0, 1));
    let joined = now(late.next()).flatten().unwrap();
    assert_eq!((joined.group, joined.index, joined.skipped), (1, 0, 0));
}

/// Checks that `deliveries` hold whole groups: a group starts at index 0 and
/// continues without a gap, and a skip always lands on a group start.
fn assert_whole_groups<C: lumen::codec::Codec>(deliveries: &[Delivery<C>]) {
    let mut previous: Option<(u64, u64)> = None;
    for delivery in deliveries {
        match previous {
            Some((group, index)) if group == delivery.group && delivery.skipped == 0 => {
                assert_eq!(delivery.index, index + 1, "a hole in group {group}");
            }
            _ => assert_eq!(delivery.index, 0, "group {} joined mid-way", delivery.group),
        }
        previous = Some((delivery.group, delivery.index));
    }
}

#[test]
fn readers_take_whole_groups_or_skip_them() {
    let config = Config {
        retain_groups: 3,
        ..Config::default()
    };
    let (mut writer, reader) = broadcast(config);
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    let mut live = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut sequential = reader.track::<H264>(VIDEO, Lag::Sequential).unwrap();
    let (mut live_seen, mut sequential_seen) = (Vec::new(), Vec::new());

    // GOPs of uneven length, read in uneven bursts that fall behind.
    let mut ms = 0;
    for deltas in [3, 1, 5, 2, 4, 1, 6, 3, 0, 2] {
        for frame in gop(ms, deltas) {
            writer.write(&video, frame);
        }
        ms += 40 * (deltas + 1);
        live_seen.extend(now(live.next()).flatten());
        for _ in 0..2 {
            sequential_seen.extend(now(sequential.next()).flatten());
        }
    }
    live_seen.extend(drain(&mut live));
    sequential_seen.extend(drain(&mut sequential));

    assert_whole_groups(&live_seen);
    assert_whole_groups(&sequential_seen);
    assert!(
        live_seen.iter().any(|d| d.skipped > 0),
        "the live reader skipped"
    );
    assert!(
        sequential_seen.iter().any(|d| d.skipped > 0),
        "the sequential reader lost expired groups"
    );
    assert_eq!(live_seen.last().unwrap().frame.pts, at(ms - 40));
}

#[test]
fn live_readers_jump_while_sequential_readers_drain() {
    let (mut writer, reader) = broadcast(Config::default());
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    writer.write(&video, picture(0, true));
    let mut live = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let mut recorder = reader.track::<H264>(VIDEO, Lag::Sequential).unwrap();
    assert_eq!(now(live.next()).flatten().unwrap().frame.pts, at(0));
    assert_eq!(now(recorder.next()).flatten().unwrap().frame.pts, at(0));

    // Three more GOPs arrive while both readers are busy.
    for start in [120, 240, 360] {
        for frame in gop(start, 2) {
            writer.write(&video, frame);
        }
    }
    let jump = now(live.next()).flatten().unwrap();
    assert_eq!(jump.frame.pts, at(360), "straight to the newest keyframe");
    assert!(jump.frame.is_key());
    assert_eq!(jump.skipped, 3);

    let drained = drain(&mut recorder);
    assert_eq!(drained.len(), 9);
    assert!(drained.iter().all(|d| d.skipped == 0));
    assert_eq!(drained.first().unwrap().frame.pts, at(120));
    assert_eq!(drained.last().unwrap().frame.pts, at(440));
}

#[test]
fn sequential_readers_report_expired_groups() {
    let config = Config {
        retain_groups: 2,
        ..Config::default()
    };
    let (mut writer, reader) = broadcast(config);
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    writer.write(&video, picture(0, true));
    let mut recorder = reader.track::<H264>(VIDEO, Lag::Sequential).unwrap();
    now(recorder.next()).flatten().unwrap();
    for start in [120, 240, 360, 480] {
        for frame in gop(start, 1) {
            writer.write(&video, frame);
        }
    }
    let resumed = now(recorder.next()).flatten().unwrap();
    assert_eq!(resumed.frame.pts, at(360), "the oldest retained group");
    assert_eq!(resumed.skipped, 3);
}

#[test]
fn audio_groups_bound_how_far_back_late_joiners_start() {
    let config = Config {
        sync_group_frames: 4,
        ..Config::default()
    };
    let (mut writer, reader) = broadcast(config);
    let track = writer.create_track::<Aac>(aac_track(AUDIO_1)).unwrap();
    for i in 0..10 {
        writer.write(&track, audio(i * 21));
    }
    // Groups of four: [0..4) [4..8) [8..10). A late joiner starts at frame 8.
    let mut late = reader.track::<Aac>(AUDIO_1, Lag::Live).unwrap();
    let first = now(late.next()).flatten().unwrap();
    assert_eq!(
        (first.group, first.index, first.frame.pts),
        (2, 0, at(8 * 21))
    );
    assert_eq!(drain(&mut late).len(), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readers_wake_on_writes_and_end_on_close() {
    let (mut writer, reader) = broadcast(Config::default());
    let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
    let mut subscriber = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
    let consumer = tokio::spawn(async move {
        let mut count = 0;
        while subscriber.next().await.is_some() {
            count += 1;
        }
        (count, subscriber.end())
    });
    tokio::task::yield_now().await;
    for frame in gop(0, 3) {
        writer.write(&video, frame);
        tokio::task::yield_now().await;
    }
    drop(writer);
    let (count, end) = consumer.await.unwrap();
    assert!((1..=4).contains(&count), "delivered {count}");
    assert_eq!(end, Some(End::Closed));
}

#[test]
fn a_reader_subscribed_before_the_first_frame_reads_from_it() {
    let (mut writer, reader) = broadcast(Config::default());
    let audio = writer.create_track::<Aac>(aac_track(AUDIO_1)).unwrap();
    let mut early: TrackReader<Aac> = reader.track(AUDIO_1, Lag::Sequential).unwrap();
    // Two groups' worth arrive before the reader first looks.
    for n in 0..30 {
        writer.write(&audio, common::audio(n * 21));
    }
    let mut late: TrackReader<Aac> = reader.track(AUDIO_1, Lag::Sequential).unwrap();
    let count = |reader: &mut TrackReader<Aac>| {
        let mut count = 0;
        while let Some(Some(_)) = now(reader.next()) {
            count += 1;
        }
        count
    };
    assert_eq!(count(&mut early), 30, "from the first frame");
    assert_eq!(count(&mut late), 6, "from the newest group");
}
