//! The hub: publish and disconnect policies, takeovers that keep readers
//! connected and the timeline going, explicit ends, and watching broadcasts
//! come and go.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use common::*;
use lumen::codec::{H264, Scte35};
use lumen::frame::FrameFlags;
use lumen::stage::Emit;
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::TrackEvent;
use radiant::{
    Disconnect, End, Hub, HubConfig, HubEvent, Lag, Publish, PublishError, TrackReader,
};

fn hub(publish: Publish, disconnect: Disconnect) -> Hub {
    Hub::new(HubConfig {
        publish,
        disconnect,
        ..HubConfig::default()
    })
}

/// Announces video and writes a GOP from `start_ms` on.
fn stream_video(publisher: &mut impl Emit<TrackEvent>, start_ms: i64) {
    publisher.emit(TrackEvent::Added(h264_track(VIDEO)));
    for frame in gop(start_ms, 2) {
        publisher.emit(TrackEvent::frame(VIDEO, frame));
    }
}

/// The frames a reader has now, as `(dts in ticks, flags)`.
fn drain(reader: &mut TrackReader<H264>) -> Vec<(i64, FrameFlags)> {
    let mut frames = Vec::new();
    while let Some(Some(delivery)) = now(reader.next()) {
        frames.push((delivery.frame.dts().ticks(), delivery.frame.flags));
    }
    frames
}

#[test]
fn a_publisher_names_its_broadcast() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let mut publisher = hub.publish("live/cam1").unwrap();
    assert_eq!(publisher.name(), "live/cam1");
    assert!(!publisher.resumed());
    stream_video(&mut publisher, 10_000);

    let reader = hub.get("live/cam1").expect("listed");
    let mut video: TrackReader<H264> = reader.select_with(Lag::Sequential).unwrap();
    // The broadcast's rebaser starts the timeline at 1 s.
    let frames = drain(&mut video);
    assert_eq!(frames[0], (90_000, FrameFlags::KEY));
    assert_eq!(hub.names(), ["live/cam1"]);
    assert!(hub.get("live/cam2").is_none());
}

#[test]
fn reject_refuses_a_second_publisher_until_the_first_leaves() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let mut first = hub.publish("live/cam1").unwrap();
    stream_video(&mut first, 0);
    assert_eq!(
        hub.publish("live/cam1").unwrap_err(),
        PublishError::Taken("live/cam1".into())
    );
    let mut video: TrackReader<H264> = hub.get("live/cam1").unwrap().select().unwrap();
    drop(first);

    // Under Disconnect::End the broadcast ended with its session.
    drain(&mut video);
    assert!(matches!(now(video.next()), Some(None)), "ended");
    assert_eq!(video.end(), Some(End::Closed));
    assert!(hub.get("live/cam1").is_none());
    let second = hub.publish("live/cam1").unwrap();
    assert!(!second.resumed(), "a new broadcast, not a takeover");
}

#[test]
fn replace_hands_the_broadcast_to_the_newest_publisher() {
    let hub = hub(Publish::Replace, Disconnect::End);
    let mut first = hub.publish("live/cam1").unwrap();
    stream_video(&mut first, 0);
    let mut video: TrackReader<H264> = hub
        .get("live/cam1")
        .unwrap()
        .select_with(Lag::Sequential)
        .unwrap();
    assert_eq!(drain(&mut video).len(), 3);

    let mut second = hub.publish("live/cam1").unwrap();
    assert!(second.resumed());
    assert!(!first.is_current());
    assert_eq!(
        now(first.replaced()),
        Some(()),
        "the old session learns at once"
    );
    // The old session's writes are ignored, and its departure ends nothing.
    first.emit(TrackEvent::frame(VIDEO, picture(200, false)));
    drop(first);
    assert!(hub.get("live/cam1").is_some());

    // The new session's clock restarted; the timeline goes on, flagged.
    for frame in gop(0, 1) {
        second.emit(TrackEvent::frame(VIDEO, frame));
    }
    let frames = drain(&mut video);
    assert_eq!(frames.len(), 2);
    assert!(
        frames[0].0 > 90_000 + 80 * 90,
        "after the old session's frames"
    );
    assert_eq!(frames[0].1, FrameFlags::KEY | FrameFlags::DISCONTINUITY);
    assert_eq!(frames[1].1, FrameFlags::NONE);
}

#[test]
fn keep_holds_the_broadcast_for_the_next_session() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let mut first = hub.publish("live/cam1").unwrap();
    stream_video(&mut first, 50_000);
    first.emit(TrackEvent::Added(aac_track(AUDIO_1)));
    let mut video: TrackReader<H264> = hub
        .get("live/cam1")
        .unwrap()
        .select_with(Lag::Sequential)
        .unwrap();
    let before = drain(&mut video);
    drop(first);

    // The reader stays connected while the broadcast waits.
    assert!(now(video.next()).is_none(), "waiting, not ended");
    let mut second = hub.publish("live/cam1").unwrap();
    assert!(second.resumed());
    let declared: Vec<_> = second.tracks().iter().map(|track| track.id).collect();
    assert_eq!(
        declared,
        [VIDEO, AUDIO_1],
        "for the new session to reconcile"
    );

    // A reconnecting encoder restarts its clock at zero.
    for frame in gop(0, 1) {
        second.emit(TrackEvent::frame(VIDEO, frame));
    }
    let after = drain(&mut video);
    assert_eq!(after.len(), 2);
    assert!(
        after[0].0 > before.last().unwrap().0,
        "the timeline goes on"
    );
    assert!(after[0].1.contains(FrameFlags::DISCONTINUITY));
}

#[test]
fn ending_a_kept_broadcast_is_explicit() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let mut publisher = hub.publish("live/cam1").unwrap();
    stream_video(&mut publisher, 0);
    let mut video: TrackReader<H264> = hub.get("live/cam1").unwrap().select().unwrap();
    drop(publisher);
    assert!(hub.get("live/cam1").is_some(), "kept");

    assert!(hub.end("live/cam1"));
    assert!(!hub.end("live/cam1"));
    drain(&mut video);
    assert!(matches!(now(video.next()), Some(None)), "ended");
    assert_eq!(video.end(), Some(End::Closed));
}

#[test]
fn ending_a_broadcast_with_a_publisher_ends_its_session() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let mut publisher = hub.publish("live/cam1").unwrap();
    assert!(hub.end("live/cam1"));
    assert!(!publisher.is_current());
    assert_eq!(now(publisher.replaced()), Some(()));
    stream_video(&mut publisher, 0); // ignored
    drop(publisher);
    assert!(hub.names().is_empty());
}

#[test]
fn watchers_see_broadcasts_start_and_end() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let early = hub.publish("live/a").unwrap();
    let mut events = hub.watch();
    let name = |event: Option<HubEvent>| match event {
        Some(HubEvent::Started { name, .. }) => format!("+{name}"),
        Some(HubEvent::Ended(name)) => format!("-{name}"),
        other => panic!("expected an event, got {other:?}"),
    };
    assert_eq!(
        name(now(events.next()).flatten()),
        "+live/a",
        "the snapshot"
    );
    assert!(now(events.next()).is_none());

    let later = hub.publish("live/b").unwrap();
    assert_eq!(name(now(events.next()).flatten()), "+live/b");
    drop(early);
    // live/b ends and starts again before the watcher looks.
    drop(later);
    let again = hub.publish("live/b").unwrap();
    let seen: Vec<String> = (0..3).map(|_| name(now(events.next()).flatten())).collect();
    assert_eq!(seen, ["-live/a", "-live/b", "+live/b"]);

    hub.close();
    assert_eq!(name(now(events.next()).flatten()), "-live/b");
    assert!(matches!(now(events.next()), Some(None)), "closed");
    drop(again);
}

#[test]
fn a_closed_hub_ends_everything_and_refuses_publishers() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let mut publisher = hub.publish("live/cam1").unwrap();
    stream_video(&mut publisher, 0);
    let mut video: TrackReader<H264> = hub.get("live/cam1").unwrap().select().unwrap();
    hub.close();
    assert_eq!(hub.publish("live/cam2").unwrap_err(), PublishError::Closed);
    drain(&mut video);
    assert!(matches!(now(video.next()), Some(None)), "ended");
    assert!(!publisher.is_current());
}

#[test]
fn each_broadcast_gets_a_timeline_of_its_own() {
    let built = Arc::new(AtomicUsize::new(0));
    let count = built.clone();
    let hub = Hub::with_timeline(HubConfig::default(), move || {
        count.fetch_add(1, Ordering::Relaxed);
        Rebase::new(RebaseConfig::default()).retime::<Scte35>(|_, _| {})
    });
    let a = hub.publish("live/a").unwrap();
    let b = hub.publish("live/b").unwrap();
    assert_eq!(built.load(Ordering::Relaxed), 2);
    drop((a, b));
}

#[test]
fn publishers_race_safely_across_threads() {
    let hub = hub(Publish::Replace, Disconnect::Keep);
    let threads: Vec<_> = (0..8)
        .map(|n| {
            let hub = hub.clone();
            std::thread::spawn(move || {
                for i in 0..50 {
                    let mut publisher = hub.publish("live/race").unwrap();
                    publisher.emit(TrackEvent::Added(h264_track(VIDEO)));
                    publisher.emit(TrackEvent::frame(VIDEO, picture(i * 40 + n, true)));
                }
            })
        })
        .collect();
    for thread in threads {
        thread.join().unwrap();
    }
    assert_eq!(hub.names(), ["live/race"], "one broadcast, kept");
}

#[test]
fn a_subscriber_opens_a_broadcast_before_its_publisher() {
    let hub = hub(Publish::Reject, Disconnect::End);
    let reader = hub.subscribe("files/job").expect("the hub is open");
    assert_eq!(hub.names(), ["files/job"], "listed while it waits");
    let mut interleave = reader.interleave(Lag::Lossless);

    let mut publisher = hub.publish("files/job").unwrap();
    assert!(
        !publisher.resumed(),
        "the first publisher continues nothing"
    );
    stream_video(&mut publisher, 10_000);
    assert!(
        hub.subscribe("files/job").is_some_and(|again| again
            .catalog()
            .borrow()
            .tracks
            .len()
            == 1),
        "the same broadcast"
    );
    drop(publisher);
    assert!(hub.get("files/job").is_none(), "it ended with its session");

    // The interleave held the broadcast from its first frame, which no
    // discontinuity marks.
    let mut flags = Vec::new();
    while let Some(Some(event)) = now(interleave.next()) {
        if let TrackEvent::Frame(_, frame) = event {
            flags.push(frame.flags());
        }
    }
    assert_eq!(flags, [FrameFlags::KEY, FrameFlags::NONE, FrameFlags::NONE]);

    hub.close();
    assert!(hub.subscribe("files/job").is_none());
}

#[test]
fn a_waiting_broadcast_is_taken_over_like_a_new_one_under_reject() {
    let hub = hub(Publish::Reject, Disconnect::Keep);
    let _reader = hub.subscribe("live/cam1").unwrap();
    let first = hub.publish("live/cam1").unwrap();
    assert!(matches!(
        hub.publish("live/cam1"),
        Err(PublishError::Taken(name)) if name == "live/cam1"
    ));
    drop(first);
    let again = hub.publish("live/cam1").unwrap();
    assert!(again.resumed(), "a later session takes it back");
}
