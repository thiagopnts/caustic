//! Track tables turn a source's declarations into track events.

mod common;

use common::*;
use lumen::codec::Aac;
use lumen::time::Timescale;
use lumen::track::{TrackEvent, TrackId, TrackInfo, TrackTable};

/// Each event as `+id` for an announcement or `-id` for a removal.
fn changes(events: &[TrackEvent]) -> Vec<(char, TrackId)> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => Some(('+', info.id)),
            TrackEvent::Removed(id) => Some(('-', *id)),
            _ => None,
        })
        .collect()
}

#[test]
fn table_versions_become_track_events() {
    let mut table = TrackTable::default();
    let mut out = Vec::new();
    table.apply(vec![h264_track(VIDEO), aac_track(AUDIO_1)], &mut out);
    assert_eq!(changes(&out), [('+', VIDEO), ('+', AUDIO_1)]);

    // A repetition, as PMTs repeat every 100 ms, produces nothing.
    out.clear();
    table.apply(vec![h264_track(VIDEO), aac_track(AUDIO_1)], &mut out);
    assert!(out.is_empty());

    // A new version drops one PID and adds two; removals come first.
    table.apply(
        vec![h264_track(VIDEO), aac_track(AUDIO_2), aac_track(AUDIO_3)],
        &mut out,
    );
    assert_eq!(
        changes(&out),
        [('-', AUDIO_1), ('+', AUDIO_2), ('+', AUDIO_3)]
    );
    assert_eq!(table.tracks().len(), 3);
}

#[test]
fn changed_declarations_are_announced_again() {
    let mut table = TrackTable::default();
    let mut out = Vec::new();
    table.apply(
        vec![TrackInfo::declared::<Aac>(AUDIO_1, Timescale::MPEG)],
        &mut out,
    );
    out.clear();

    let tagged =
        TrackInfo::declared::<Aac>(AUDIO_1, Timescale::MPEG).with_language("por");
    table.apply(vec![tagged], &mut out);
    let [TrackEvent::Added(info)] = out.as_slice() else {
        panic!("expected one announcement, got {out:?}");
    };
    assert_eq!(info.language.as_deref(), Some("por"));
    assert!(
        !info.params.is_configured(),
        "the table only knows the declaration"
    );
}

#[test]
fn a_reconnect_is_reconciled_like_a_version_change() {
    // The table outlives the connection.
    let mut table = TrackTable::default();
    let mut out = Vec::new();
    table.apply(vec![h264_track(VIDEO), aac_track(AUDIO_1)], &mut out);
    out.clear();

    // The publisher returns with another audio PID; video carries on.
    table.apply(vec![h264_track(VIDEO), aac_track(AUDIO_2)], &mut out);
    assert_eq!(changes(&out), [('-', AUDIO_1), ('+', AUDIO_2)]);

    // A publisher that returns with nothing removes everything.
    out.clear();
    table.apply(Vec::new(), &mut out);
    assert_eq!(changes(&out), [('-', VIDEO), ('-', AUDIO_2)]);
    assert!(table.tracks().is_empty());
}
