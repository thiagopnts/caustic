//! The TS demux stage: tracks that follow the PMT, codec fixtures carried
//! through TS, opaque streams, cues, timestamps, flags, reconnects, program
//! selection, and rebasing.

#![cfg(feature = "lumen")]

mod common;

use bdtss::Bytes;
use bdtss::framing::{Extract, TsDemux};
use cleave::framing::{AdtsParser, Av1Parser, Chunk, H264Parser, H265Parser};
use common::*;
use lumen::codec::{Aac, Av1, Codec, H264, H265, Kind, Opaque, OpaqueFormat, Scte35};
use lumen::frame::{Frame, FrameFlags};
use lumen::meta::CaptionData;
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

fn run(mut demux: TsDemux, chunks: impl IntoIterator<Item = Bytes>) -> Vec<TrackEvent> {
    let mut events = Vec::new();
    for chunk in chunks {
        demux.push(chunk, &mut events);
    }
    demux.flush(&mut events);
    events
}

fn ticks(ticks: i64) -> Timestamp {
    Timestamp::new(ticks, Timescale::MPEG)
}

fn frames<C: Codec>(events: &[TrackEvent], track: u32) -> Vec<Frame<C>> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(id, frame) if id.0 == track => {
                C::try_from_any(frame.clone()).ok()
            }
            _ => None,
        })
        .collect()
}

/// The table events, in order: `+id codec` and `-id`.
fn changes(events: &[TrackEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => {
                Some(format!("+{} {}", info.id, info.params.name()))
            }
            TrackEvent::Removed(id) => Some(format!("-{id}")),
            _ => None,
        })
        .collect()
}

fn added(events: &[TrackEvent]) -> Vec<&TrackInfo> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Added(info) => Some(info),
            _ => None,
        })
        .collect()
}

/// Every event in a comparable form.
fn summary(events: &[TrackEvent]) -> Vec<String> {
    events
        .iter()
        .map(|event| match event {
            TrackEvent::Frame(id, frame) => format!(
                "{id} {} {} {:?}",
                frame.pts().ticks(),
                frame.dts().ticks(),
                frame.flags()
            ),
            other => format!("{other:?}"),
        })
        .collect()
}

/// The ADTS frames of the AAC fixture, whole.
fn adts_frames() -> Vec<Bytes> {
    let raw = fixture("aac_44100.adts");
    cleave::aac::adts_frames(&raw)
        .map(|frame| raw.slice(frame.frame_range))
        .collect()
}

#[test]
fn the_clip_becomes_its_programs_tracks_and_frames() {
    let events = run(TsDemux::new(), [fixture("bbb_clip.ts")]);
    assert_eq!(changes(&events), ["+256 H264", "+257 Aac", "+500 Scte35"]);
    let tracks = added(&events);
    assert!(
        !tracks[0].params.is_configured(),
        "declared before configured"
    );
    assert_eq!(tracks[1].language.as_deref(), Some("eng"));

    let video = frames::<H264>(&events, 256);
    assert_eq!(video.len(), 16);
    assert_eq!(
        (video[0].pts, video[0].dts()),
        (ticks(133_500), ticks(126_000))
    );
    assert_eq!(
        (video[1].pts, video[1].dts()),
        (ticks(148_500), ticks(129_750))
    );
    let config = video[0]
        .config
        .as_ref()
        .expect("configured on the keyframe");
    assert_eq!((config.video.width, config.video.height), (1920, 1080));
    assert!(video.windows(2).all(|pair| pair[0].dts() < pair[1].dts()));

    let audio = frames::<Aac>(&events, 257);
    assert_eq!(audio.len(), 25);
    assert!(audio.iter().all(Frame::is_key));

    // The clip's cue came before any timestamp, and took the first.
    let cues = frames::<Scte35>(&events, 500);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].pts, ticks(126_000));
    let cue = beacon::SpliceInfoSection::decode(&cues[0].payload).unwrap();
    assert_eq!(cue.splice_time(), Some(900_000));
}

#[test]
fn any_chunking_yields_the_same_events() {
    let clip = fixture("bbb_clip.ts");
    let want = summary(&run(TsDemux::new(), [clip.clone()]));
    for size in [1, 7, 188, 1316] {
        let got = summary(&run(TsDemux::new(), chunks(&clip, size)));
        assert_eq!(got, want, "{size}-byte chunks");
    }
}

#[test]
fn pmt_versions_become_track_changes() {
    // Video on 0x100 and audio on 0x101; version 1 drops 0x101 and adds
    // 0x102, 0x103, and 0x104.
    let adts = adts_frames();
    let first = [es(0x1B, 0x100), es(0x0F, 0x101)];
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(0x1000, 1, &first);
    ts.pes(0x101, AUDIO_ID, (Some(0), None), &adts[0])
        .pmt(0x1000, 1, &first) // a repetition changes nothing
        .pes(0x101, AUDIO_ID, (Some(2_090), None), &adts[1]);
    let second = [
        es(0x1B, 0x100),
        es(0x0F, 0x102),
        es(0x0F, 0x103),
        es(0x81, 0x104),
    ];
    ts.section(0x1000, &pmt_section(1, 0x100, 1, &second)).pes(
        0x102,
        AUDIO_ID,
        (Some(4_180), None),
        &adts[2],
    );
    let events = run(TsDemux::new(), [ts.bytes()]);

    assert_eq!(
        changes(&events),
        [
            "+256 H264",
            "+257 Aac",
            "-257",
            "+258 Aac",
            "+259 Aac",
            "+260 Opaque"
        ],
        "the video track never blinks"
    );
    let removed = events
        .iter()
        .position(|event| matches!(event, TrackEvent::Removed(_)))
        .unwrap();
    let audio_frames = events[..removed]
        .iter()
        .filter(|event| matches!(event, TrackEvent::Frame(TrackId(0x101), _)))
        .count();
    assert_eq!(audio_frames, 2, "the old audio's frames come first");
    assert_eq!(frames::<Aac>(&events, 0x102).len(), 1);
}

#[test]
fn a_codec_change_finishes_the_old_stream_first() {
    let h264 = parse(H264Parser::new(), fixture("h264_5994.h264"));
    let h265 = parse(H265Parser::new(), fixture("hevc_2997.h265"));
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(0x1000, 1, &[es(0x1B, 0x100)]);
    for frame in &h264[..3] {
        ts.pes(
            0x100,
            VIDEO_ID,
            times(frame),
            &annexb(frame.payload.units()),
        );
    }
    ts.section(0x1000, &pmt_section(1, 0x100, 1, &[es(0x24, 0x100)]));
    for frame in &h265[..2] {
        ts.pes(
            0x100,
            VIDEO_ID,
            times(frame),
            &annexb(frame.payload.units()),
        );
    }
    let events = run(TsDemux::new(), [ts.bytes()]);
    assert_eq!(changes(&events), ["+256 H264", "+256 H265"]);
    let replaced = events
        .iter()
        .rposition(|event| matches!(event, TrackEvent::Added(_)))
        .unwrap();
    assert_eq!(
        frames::<H264>(&events[..replaced], 0x100).len(),
        3,
        "the last H.264 frame, held for a boundary, comes before the replacement"
    );
    assert_eq!(frames::<H265>(&events, 0x100).len(), 2);
}

#[test]
fn opaque_streams_keep_their_stream_type_and_descriptors() {
    let ac3 = [&language(b"spa")[..], &[0x6A, 0x01, 0x00]].concat();
    let teletext = [0x56, 0x05, b'p', b'o', b'r', 0x09, 0x00];
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(
        0x1000,
        1,
        &[
            es(0x1B, 0x100),
            Es {
                stream_type: 0x81,
                pid: 0x110,
                descriptors: &ac3,
            },
            Es {
                stream_type: 0x06,
                pid: 0x111,
                descriptors: &teletext,
            },
            es(0x15, 0x112),
        ],
    );
    ts.pes(
        0x110,
        PRIVATE_ID,
        (Some(900_000), Some(897_000)),
        &[0x0B, 0x77, 1, 2],
    )
    .pes(
        0x111,
        PRIVATE_ID,
        (Some(903_000), None),
        &[0x10, 0x02, 0x2C],
    )
    .pes(0x112, PRIVATE_ID, (None, None), b"KLV");
    let events = run(TsDemux::new(), [ts.bytes()]);

    let tracks = added(&events);
    let opaque = |track: &TrackInfo| {
        let config = track.config::<Opaque>().expect("configured from the PMT");
        let OpaqueFormat::Ts {
            stream_type,
            descriptors,
        } = &config.format
        else {
            panic!("a TS format");
        };
        (config.kind, *stream_type, descriptors.clone())
    };
    assert_eq!(
        opaque(tracks[1]),
        (Kind::Audio, 0x81, Bytes::from(ac3.clone()))
    );
    assert_eq!(tracks[1].language.as_deref(), Some("spa"));
    assert_eq!(
        opaque(tracks[2]),
        (Kind::Text, 0x06, Bytes::from(teletext.to_vec()))
    );
    assert_eq!(opaque(tracks[3]).0, Kind::Data);

    let audio = frames::<Opaque>(&events, 0x110);
    assert_eq!(
        (audio[0].pts, audio[0].dts()),
        (ticks(900_000), ticks(897_000))
    );
    assert_eq!(&audio[0].payload[..], [0x0B, 0x77, 1, 2], "verbatim");
    assert!(audio[0].is_key());
    // A PES without timestamps takes the program clock: the latest decode
    // time, the teletext's.
    let klv = frames::<Opaque>(&events, 0x112);
    assert_eq!(klv[0].pts, ticks(903_000));
}

/// `parser` over `data` in one chunk.
fn parse<C: Codec, P: Stage<In = Chunk, Out = Frame<C>>>(
    mut parser: P,
    data: Bytes,
) -> Vec<Frame<C>> {
    let mut frames = Vec::new();
    parser.push(Chunk::new(data), &mut frames);
    parser.flush(&mut frames);
    frames
}

/// A frame's timestamps, for its PES header.
fn times<C: Codec>(frame: &Frame<C>) -> (Option<u64>, Option<u64>) {
    (
        Some(frame.pts.ticks() as u64),
        frame.dts.map(|dts| dts.ticks() as u64),
    )
}

/// What two frames must agree on after TS carriage.
fn same<C: Codec>(
    direct: &[Frame<C>],
    carried: &[Frame<C>],
    payload: impl Fn(&Frame<C>) -> Vec<u8>,
) {
    assert_eq!(carried.len(), direct.len());
    for (n, (want, got)) in direct.iter().zip(carried).enumerate() {
        assert_eq!(
            (got.pts, got.dts()),
            (want.pts, want.dts()),
            "frame {n} times"
        );
        assert_eq!(got.flags, want.flags, "frame {n} flags");
        assert_eq!(payload(got), payload(want), "frame {n} payload");
        assert_eq!(got.config, want.config, "frame {n} config");
        assert_eq!(
            got.meta.is_empty(),
            want.meta.is_empty(),
            "frame {n} metadata"
        );
    }
}

#[test]
fn codec_fixtures_survive_ts_carriage() {
    let pat = (1, 0x1000);
    let units = |frame: &Frame<H264>| frame.payload.units().concat();

    // H.264 and H.265: one access unit per PES.
    let h264 = parse(H264Parser::new(), fixture("h264_5994.h264"));
    let mut ts = Ts::new();
    ts.pat(&[pat]).pmt(0x1000, 1, &[es(0x1B, 0x100)]);
    for frame in &h264 {
        ts.pes(
            0x100,
            VIDEO_ID,
            times(frame),
            &annexb(frame.payload.units()),
        );
    }
    same(
        &h264,
        &frames::<H264>(&run(TsDemux::new(), [ts.bytes()]), 0x100),
        units,
    );

    let h265 = parse(H265Parser::new(), fixture("hevc_2997.h265"));
    let mut ts = Ts::new();
    ts.pat(&[pat]).pmt(0x1000, 1, &[es(0x24, 0x100)]);
    for frame in &h265 {
        ts.pes(
            0x100,
            VIDEO_ID,
            times(frame),
            &annexb(frame.payload.units()),
        );
    }
    let carried = frames::<H265>(&run(TsDemux::new(), [ts.bytes()]), 0x100);
    same(&h265, &carried, |frame| frame.payload.units().concat());

    // AV1 in AOM's start code format, registered as AV01, one temporal unit
    // per PES and no temporal delimiters.
    let av1 = parse(Av1Parser::new(), fixture("av1_25.obu"));
    let descriptors = [
        &registration(b"AV01")[..],
        &[0x80, 4, 0x81, 0x00, 0x0C, 0x00],
    ]
    .concat();
    let mut ts = Ts::new();
    ts.pat(&[pat]).pmt(
        0x1000,
        1,
        &[Es {
            stream_type: 0x06,
            pid: 0x100,
            descriptors: &descriptors,
        }],
    );
    for frame in &av1 {
        let carried = cleave::av1::to_start_codes(&frame.payload);
        ts.pes(0x100, PRIVATE_ID, times(frame), &carried);
    }
    let events = run(TsDemux::new(), [ts.bytes()]);
    assert_eq!(changes(&events), ["+256 Av1"]);
    same(&av1, &frames::<Av1>(&events, 0x100), |frame| {
        frame.payload.to_vec()
    });

    // AAC: one ADTS frame per PES.
    let aac = parse(AdtsParser::new(), fixture("aac_44100.adts"));
    let mut ts = Ts::new();
    ts.pat(&[pat]).pmt(0x1000, 1, &[es(0x0F, 0x101)]);
    for (frame, adts) in aac.iter().zip(adts_frames()) {
        ts.pes(0x101, AUDIO_ID, times(frame), &adts);
    }
    let carried = frames::<Aac>(&run(TsDemux::new(), [ts.bytes()]), 0x101);
    same(&aac, &carried, |frame| frame.payload.to_vec());
}

#[test]
fn captions_are_extracted_on_request() {
    let extract = Extract::CAPTIONS;
    let direct = parse(
        H264Parser::new().extract(extract),
        fixture("h264_608_painton.h264"),
    );
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(0x1000, 1, &[es(0x1B, 0x100)]);
    for frame in &direct {
        ts.pes(
            0x100,
            VIDEO_ID,
            times(frame),
            &annexb(frame.payload.units()),
        );
    }
    let carried =
        frames::<H264>(&run(TsDemux::new().extract(extract), [ts.bytes()]), 0x100);
    let captions = |frames: &[Frame<H264>]| {
        frames
            .iter()
            .map(|frame| frame.meta.get::<CaptionData>().map(|cc| cc.cc_data.clone()))
            .collect::<Vec<_>>()
    };
    assert!(captions(&direct).iter().any(Option::is_some));
    assert_eq!(captions(&carried), captions(&direct));
    let plain = frames::<H264>(&run(TsDemux::new(), [ts.bytes()]), 0x100);
    assert!(
        plain.iter().all(|frame| frame.meta.is_empty()),
        "only on request"
    );
}

#[test]
fn cues_take_the_program_clock() {
    let cue = |pts_time| {
        beacon::SpliceInfoSection {
            command: beacon::SpliceCommand::TimeSignal(beacon::SpliceTime::at(pts_time)),
            ..Default::default()
        }
        .encode()
        .unwrap()
    };
    let mut damaged = cue(3);
    *damaged.last_mut().unwrap() ^= 1;
    let adts = adts_frames();
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)])
        .pmt(0x1000, 1, &[es(0x0F, 0x101), es(0x86, 0x1F0)])
        .section(0x1F0, &cue(1)) // before any timestamp
        .pes(0x101, AUDIO_ID, (Some(900_000), None), &adts[0])
        .section(0x1F0, &cue(2))
        .section(0x1F0, &damaged)
        .pes(0x101, AUDIO_ID, (Some(902_090), None), &adts[1])
        .section(0x1F0, &cue(4));
    let events = run(TsDemux::new(), [ts.bytes()]);

    let cues = frames::<Scte35>(&events, 0x1F0);
    let stamped: Vec<_> = cues
        .iter()
        .map(|cue| {
            let section = beacon::SpliceInfoSection::decode(&cue.payload).unwrap();
            (
                cue.pts.ticks(),
                section.splice_time().unwrap(),
                cue.is_key(),
            )
        })
        .collect();
    assert_eq!(
        stamped,
        [(900_000, 1, true), (900_000, 2, true), (902_090, 4, true)],
        "the damaged cue is dropped"
    );
    // The waiting cue comes out before the frame that started the clock.
    let first_cue = events
        .iter()
        .position(|event| matches!(event, TrackEvent::Frame(TrackId(0x1F0), _)));
    let first_audio = events
        .iter()
        .position(|event| matches!(event, TrackEvent::Frame(TrackId(0x101), _)));
    assert!(first_cue < first_audio);
}

#[test]
fn timestamps_unwrap_past_the_33_bit_wrap() {
    let adts = adts_frames();
    let wrap = 1u64 << 33;
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(0x1000, 1, &[es(0x0F, 0x101)]);
    for (n, pts) in [wrap - 4_000, wrap - 1_910, 180, 2_270]
        .into_iter()
        .enumerate()
    {
        ts.pes(0x101, AUDIO_ID, (Some(pts), None), &adts[n]);
    }
    let events = run(TsDemux::new(), [ts.bytes()]);
    let pts: Vec<i64> = frames::<Aac>(&events, 0x101)
        .iter()
        .map(|frame| frame.pts.ticks())
        .collect();
    let wrap = wrap as i64;
    assert_eq!(pts, [wrap - 4_000, wrap - 1_910, wrap + 180, wrap + 2_270]);
}

#[test]
fn discontinuities_and_losses_flag_frames() {
    let adts = adts_frames();
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(0x1000, 1, &[es(0x0F, 0x101)]);
    ts.pes(0x101, AUDIO_ID, (Some(900_000), None), &adts[0])
        .pes_with(0x101, AUDIO_ID, (Some(90_000), None), &adts[1], true);
    let start = ts.packets().len();
    let many: Vec<u8> = adts[2..8].concat();
    ts.pes(0x101, AUDIO_ID, (Some(92_090), None), &many);
    ts.pes(0x101, AUDIO_ID, (Some(110_000), None), &adts[8]);
    ts.packets_mut().remove(start + 2); // inside the six-frame PES
    let events = run(TsDemux::new(), [ts.bytes()]);

    let audio = frames::<Aac>(&events, 0x101);
    let key = FrameFlags::KEY;
    assert_eq!(audio[0].flags, key);
    assert_eq!(audio[1].flags, key | FrameFlags::DISCONTINUITY);
    // Every frame that begins in the damaged PES may be damaged.
    let (damaged, after): (Vec<_>, Vec<_>) = audio[2..]
        .iter()
        .partition(|frame| frame.pts < ticks(110_000));
    assert!(damaged.len() >= 2);
    assert!(
        damaged
            .iter()
            .all(|frame| frame.flags == key | FrameFlags::CORRUPT)
    );
    assert_eq!(after.len(), 1);
    assert_eq!(after[0].flags, key, "the next PES is clean");
}

#[test]
fn a_reconnect_keeps_the_tracks_and_flags_their_next_frames() {
    let adts = adts_frames();
    let session = |pid: u16, pts: u64, cut: bool| {
        let mut ts = Ts::new();
        ts.pat(&[(1, 0x1000)])
            .pmt(0x1000, 1, &[es(0x0F, pid)])
            .pes(pid, AUDIO_ID, (Some(pts), None), &adts[0])
            .pes(
                pid,
                AUDIO_ID,
                (Some(pts + 2_090), None),
                &adts[1..4].concat(),
            );
        let bytes = ts.bytes();
        // A session that drops in the middle of a PES.
        if cut {
            bytes.slice(..bytes.len() - 100)
        } else {
            bytes
        }
    };
    let run_sessions = |stage: &mut dyn FnMut(Bytes, bool)| {
        stage(session(0x101, 900_000, true), false);
        stage(session(0x101, 0, false), true);
        stage(session(0x102, 0, false), true);
    };

    let mut demux = TsDemux::new();
    let mut events = Vec::new();
    run_sessions(&mut |bytes, reconnect| {
        if reconnect {
            demux.reconnect();
        }
        demux.push(bytes, &mut events);
    });
    demux.flush(&mut events);
    assert_eq!(
        changes(&events),
        ["+257 Aac", "-257", "+258 Aac"],
        "the same PMT after a reconnect changes nothing"
    );
    let breaks = events
        .iter()
        .filter(|event| matches!(event, TrackEvent::Discontinuity))
        .count();
    assert_eq!(breaks, 2);
    let flags: Vec<FrameFlags> = frames::<Aac>(&events, 0x101)
        .iter()
        .map(|frame| frame.flags)
        .collect();
    let flagged = flags
        .iter()
        .filter(|flags| flags.contains(FrameFlags::DISCONTINUITY))
        .count();
    assert_eq!(flagged, 1, "the first frame after the reconnect");
    assert!(
        flags
            .iter()
            .all(|flags| !flags.contains(FrameFlags::CORRUPT))
    );

    // Rebased, the timeline goes on across both sessions, though the last
    // one's only track is new.
    let mut demux = TsDemux::new();
    let mut rebase = Rebase::new(RebaseConfig::default());
    let mut rebased = Vec::new();
    run_sessions(&mut |bytes, reconnect| {
        if reconnect {
            demux.reconnect();
        }
        demux.push(bytes, &mut |event| rebase.push(event, &mut rebased));
    });
    demux.flush(&mut |event| rebase.push(event, &mut rebased));
    let times: Vec<i64> = rebased
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(_, frame) => Some(frame.dts().ticks()),
            _ => None,
        })
        .collect();
    assert_eq!(times.len(), 9);
    assert!(times[0] >= 0);
    assert!(
        times.windows(2).all(|pair| pair[0] < pair[1]),
        "the timeline only moves forward: {times:?}"
    );
}

#[test]
fn the_first_program_is_followed_unless_one_is_named() {
    let adts = adts_frames();
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000), (2, 0x1100)])
        .pmt(0x1000, 1, &[es(0x0F, 0x101)])
        .pmt(0x1100, 2, &[es(0x0F, 0x201)])
        .pes(0x101, AUDIO_ID, (Some(0), None), &adts[0])
        .pes(0x201, AUDIO_ID, (Some(0), None), &adts[1])
        .pat(&[(1, 0x1000)]);
    let first = run(TsDemux::new(), [ts.bytes()]);
    assert_eq!(changes(&first), ["+257 Aac"]);
    assert!(frames::<Aac>(&first, 0x201).is_empty());

    let second = run(TsDemux::new().program(2), [ts.bytes()]);
    assert_eq!(
        changes(&second),
        ["+513 Aac", "-513"],
        "program 2 leaves with the last PAT"
    );
    assert_eq!(frames::<Aac>(&second, 0x201).len(), 1);
}

#[test]
fn rebasing_moves_the_clips_cue_with_its_timeline() {
    let rebase =
        Rebase::new(RebaseConfig::default()).retime::<Scte35>(beacon::framing::retime);
    let mut chain = TsDemux::new().then(rebase);
    let mut events = Vec::new();
    chain.push(fixture("bbb_clip.ts"), &mut events);
    chain.flush(&mut events);

    // The first decode time, 126000, lands at 1 s; so does the cue that
    // took it, and its splice moves the same 36000 ticks earlier.
    let cue = &frames::<Scte35>(&events, 500)[0];
    assert_eq!(cue.pts, ticks(90_000));
    let section = beacon::SpliceInfoSection::decode(&cue.payload).unwrap();
    assert_eq!(
        beacon::framing::splice_time(&section, cue.pts),
        Some(ticks(900_000 - 36_000))
    );
    let video = frames::<H264>(&events, 256);
    assert_eq!(video[0].dts(), ticks(90_000));
}

#[test]
fn a_continuing_demux_reconciles_its_first_pmt_against_the_old_tracks() {
    // An earlier session declared video and two audio tracks; the new one's
    // PMT drops the second audio and adds a third.
    let earlier = run(
        TsDemux::new(),
        [{
            let mut ts = Ts::new();
            ts.pat(&[(1, 0x1000)]).pmt(
                0x1000,
                1,
                &[es(0x1B, 0x100), es(0x0F, 0x101), es(0x0F, 0x102)],
            );
            ts.bytes()
        }],
    );
    let tracks: Vec<TrackInfo> = added(&earlier).into_iter().cloned().collect();

    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(
        0x1000,
        1,
        &[es(0x1B, 0x100), es(0x0F, 0x101), es(0x0F, 0x103)],
    );
    let events = run(TsDemux::new().continuing(tracks), [ts.bytes()]);
    assert_eq!(
        changes(&events),
        ["-258", "+259 Aac"],
        "the others continue"
    );
}
