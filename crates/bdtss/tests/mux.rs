//! The TS mux stage: a remux that keeps every frame, codec fixtures carried
//! through the mux and back, PMT versions that follow track changes, the
//! PCR, PIDs, and timestamps past the 33-bit wrap.

#![cfg(feature = "lumen")]

mod common;

use bdtss::framing::{TsDemux, TsMux};
use bdtss::{Bytes, DataKind, Pmt, PushDemuxer, StreamType};
use cleave::framing::{AdtsParser, Av1Parser, Chunk, H264Parser, H265Parser};
use common::*;
use lumen::codec::{
    Aac, Av1, Codec, H264, H265, Kind, Opaque, OpaqueConfig, OpaqueFormat, Scte35,
};
use lumen::frame::{Frame, FrameFlags};
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

const VIDEO: TrackId = TrackId(0x100);
const AUDIO: TrackId = TrackId(0x101);

/// `events` through a fresh mux, checking each chunk is whole packets.
fn mux(events: impl IntoIterator<Item = TrackEvent>) -> Bytes {
    let mut mux = TsMux::new();
    let mut chunks: Vec<Bytes> = Vec::new();
    for event in events {
        mux.push(event, &mut chunks);
    }
    mux.flush(&mut chunks);
    assert!(chunks.iter().all(|chunk| chunk.len() % PACKET == 0));
    Bytes::from(chunks.concat())
}

fn demux(ts: Bytes) -> Vec<TrackEvent> {
    let mut demux = TsDemux::new();
    let mut events = Vec::new();
    demux.push(ts, &mut events);
    demux.flush(&mut events);
    events
}

fn frames<C: Codec>(events: &[TrackEvent], track: TrackId) -> Vec<Frame<C>> {
    events
        .iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(id, frame) if *id == track => {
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

/// Every PMT in the stream, repetitions included.
fn pmts(ts: &Bytes) -> Vec<Pmt> {
    let mut pmts = Vec::new();
    let mut demuxer = PushDemuxer::new();
    demuxer.push(ts.clone(), |unit| {
        if let DataKind::Pmt(pmt) = unit.kind {
            pmts.push(pmt);
        }
    });
    pmts
}

/// Each distinct PMT version, in order.
fn versions(ts: &Bytes) -> Vec<Pmt> {
    let mut versions: Vec<Pmt> = Vec::new();
    for pmt in pmts(ts) {
        if versions
            .last()
            .is_none_or(|last| last.version != pmt.version)
        {
            versions.push(pmt);
        }
    }
    versions
}

/// The PCRs of the stream, as `(pid, base, discontinuity)`.
fn pcrs(ts: &Bytes) -> Vec<(u16, u64, bool)> {
    ts.chunks(PACKET)
        .filter(|packet| packet[3] & 0x20 != 0 && packet[4] > 0 && packet[5] & 0x10 != 0)
        .map(|packet| {
            let pid = (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]);
            let base = (u64::from(packet[6]) << 25)
                | (u64::from(packet[7]) << 17)
                | (u64::from(packet[8]) << 9)
                | (u64::from(packet[9]) << 1)
                | u64::from(packet[10] >> 7);
            (pid, base, packet[5] & 0x80 != 0)
        })
        .collect()
}

fn parse<C: Codec, P: Stage<In = Chunk, Out = Frame<C>>>(
    mut parser: P,
    data: Bytes,
) -> Vec<Frame<C>> {
    let mut frames = Vec::new();
    parser.push(Chunk::new(data), &mut frames);
    parser.flush(&mut frames);
    frames
}

/// A declared track's announcement, then its frames.
fn track<C: Codec>(id: TrackId, frames: &[Frame<C>]) -> Vec<TrackEvent> {
    let mut events = vec![TrackEvent::Added(TrackInfo::declared::<C>(
        id,
        Timescale::MPEG,
    ))];
    events.extend(
        frames
            .iter()
            .map(|frame| TrackEvent::frame(id, frame.clone())),
    );
    events
}

/// What two runs of frames must agree on after the mux and the demux.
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
    }
}

/// An access unit's NAL units but its delimiters, which the mux adds.
fn units<C: Codec<Payload = lumen::codec::NalUnits>>(
    delimiter: impl Fn(u8) -> bool,
) -> impl Fn(&Frame<C>) -> Vec<u8> {
    move |frame| {
        frame
            .payload
            .units()
            .iter()
            .filter(|unit| !delimiter(unit[0]))
            .flat_map(|unit| unit.iter().copied())
            .collect()
    }
}

fn ticks(ticks: i64) -> Timestamp {
    Timestamp::new(ticks, Timescale::MPEG)
}

fn aac_frames() -> Vec<Frame<Aac>> {
    parse(AdtsParser::new(), fixture("aac_44100.adts"))
}

#[test]
fn the_clip_remuxes_frame_for_frame() {
    let source = demux(fixture("bbb_clip.ts"));
    let remuxed = mux(source.clone());
    let events = demux(remuxed.clone());

    assert_eq!(changes(&events), ["+256 H264", "+257 Aac", "+500 Scte35"]);
    assert_eq!(added(&events)[1].language.as_deref(), Some("eng"));
    let h264 = units::<H264>(|header| cleave::h264::nal_type(header) == 9);
    same(
        &frames::<H264>(&source, VIDEO),
        &frames::<H264>(&events, VIDEO),
        h264,
    );
    same(
        &frames::<Aac>(&source, AUDIO),
        &frames::<Aac>(&events, AUDIO),
        |frame| frame.payload.to_vec(),
    );
    let cues = frames::<Scte35>(&events, TrackId(500));
    assert_eq!(cues.len(), 1);
    assert_eq!(
        cues[0].payload,
        frames::<Scte35>(&source, TrackId(500))[0].payload
    );
    assert!(
        events.iter().all(|event| !matches!(
            event,
            TrackEvent::Frame(_, frame) if frame.flags().contains(FrameFlags::CORRUPT)
        )),
        "the continuity counters never skip"
    );

    // The source's PMT, plus SCTE 35's registration.
    let pmt = &versions(&remuxed)[0];
    assert_eq!((pmt.program_number, pmt.pcr_pid, pmt.version), (1, 256, 0));
    assert_eq!(&pmt.program_info[..], &registration(b"CUEI")[..]);
    let streams: Vec<_> = pmt
        .elementary_streams
        .iter()
        .map(|es| (es.stream_type, es.pid, es.descriptors.to_vec()))
        .collect();
    assert_eq!(
        streams,
        [
            (StreamType::H264, 256, vec![]),
            (StreamType::AdtsAac, 257, language(b"eng")),
            (StreamType::Scte35, 500, vec![]),
        ]
    );
    assert_eq!(versions(&remuxed).len(), 1, "nothing changed");

    // The PCR rides on the video, leads its decode time, and never goes
    // back.
    let pcrs = pcrs(&remuxed);
    assert!(pcrs.len() > 1);
    assert!(pcrs.iter().all(|&(pid, _, jump)| pid == 256 && !jump));
    assert!(pcrs.windows(2).all(|pair| pair[1].1 >= pair[0].1 + 3_600));
    assert_eq!(pcrs[0].1, 126_000 - 63_000, "700 ms before the first frame");
}

#[test]
fn codec_fixtures_survive_the_mux() {
    let h264 = parse(H264Parser::new(), fixture("h264_5994.h264"));
    let events = demux(mux(track(VIDEO, &h264)));
    let delimiter = |header| cleave::h264::nal_type(header) == cleave::h264::NAL_AUD;
    same(
        &h264,
        &frames::<H264>(&events, VIDEO),
        units::<H264>(delimiter),
    );

    let h265 = parse(H265Parser::new(), fixture("hevc_2997.h265"));
    let events = demux(mux(track(VIDEO, &h265)));
    let delimiter = |header| cleave::h265::nal_type(header) == cleave::h265::NAL_AUD;
    same(
        &h265,
        &frames::<H265>(&events, VIDEO),
        units::<H265>(delimiter),
    );

    let av1 = parse(Av1Parser::new(), fixture("av1_25.obu"));
    let ts = mux(track(VIDEO, &av1));
    let events = demux(ts.clone());
    assert_eq!(changes(&events), ["+256 Av1"]);
    same(&av1, &frames::<Av1>(&events, VIDEO), |frame| {
        frame.payload.to_vec()
    });
    // The first frame's configuration adds AOM's descriptor to the
    // registration, in the tables that go out before it.
    let versions = versions(&ts);
    assert_eq!(versions.len(), 1);
    let descriptors = &versions[0].elementary_streams[0].descriptors;
    assert_eq!(&descriptors[..6], &registration(b"AV01")[..]);
    assert_eq!(&descriptors[6..8], &[0x80, 4]);

    let aac = aac_frames();
    let events = demux(mux(track(AUDIO, &aac)));
    same(&aac, &frames::<Aac>(&events, AUDIO), |frame| {
        frame.payload.to_vec()
    });
}

/// Video and AAC tracks, and their frames interleaved by decode time.
fn program(audio: &[TrackId]) -> Vec<TrackEvent> {
    let video = parse(H264Parser::new(), fixture("h264_5994.h264"));
    let aac = aac_frames();
    let mut events = vec![TrackEvent::Added(TrackInfo::declared::<H264>(
        VIDEO,
        Timescale::MPEG,
    ))];
    for &id in audio {
        events.push(TrackEvent::Added(TrackInfo::declared::<Aac>(
            id,
            Timescale::MPEG,
        )));
    }
    let mut frames: Vec<(Timestamp, TrackEvent)> = video
        .iter()
        .map(|frame| (frame.dts(), TrackEvent::frame(VIDEO, frame.clone())))
        .collect();
    for &id in audio {
        frames.extend(
            aac.iter()
                .map(|frame| (frame.dts(), TrackEvent::frame(id, frame.clone()))),
        );
    }
    frames.sort_by_key(|(dts, _)| *dts);
    events.extend(frames.into_iter().map(|(_, event)| event));
    events
}

/// `events` with their frames moved by `ticks`, as a later run.
fn later(events: Vec<TrackEvent>, by: i64) -> Vec<TrackEvent> {
    events
        .into_iter()
        .filter_map(|event| match event {
            TrackEvent::Frame(id, mut frame) => {
                let (pts, dts) = frame.times_mut();
                *pts = pts.add_ticks(by);
                *dts = dts.map(|dts| dts.add_ticks(by));
                Some(TrackEvent::Frame(id, frame))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn track_changes_become_pmt_versions() {
    // The lifecycle example: 0x101 leaves, and 0x102 to 0x104 join.
    let mut events = program(&[AUDIO]);
    let after = [TrackId(0x102), TrackId(0x103), TrackId(0x104)];
    events.push(TrackEvent::Removed(AUDIO));
    events.extend(
        program(&after)
            .into_iter()
            .filter(|e| matches!(e, TrackEvent::Added(info) if info.id != VIDEO)),
    );
    events.extend(later(program(&after), 10 * 90_000));
    let ts = mux(events);

    let demuxed = demux(ts.clone());
    assert_eq!(
        changes(&demuxed),
        [
            "+256 H264",
            "+257 Aac",
            "-257",
            "+258 Aac",
            "+259 Aac",
            "+260 Aac"
        ]
    );
    let video = frames::<H264>(&demuxed, VIDEO);
    assert_eq!(
        video.len(),
        2 * parse(H264Parser::new(), fixture("h264_5994.h264")).len()
    );
    let versions = versions(&ts);
    assert_eq!(
        versions.iter().map(|pmt| pmt.version).collect::<Vec<_>>(),
        [0, 1]
    );
    let pids: Vec<u16> = versions[1]
        .elementary_streams
        .iter()
        .map(|es| es.pid)
        .collect();
    assert_eq!(pids, [0x100, 0x102, 0x103, 0x104]);
}

#[test]
fn the_pcr_moves_when_its_track_leaves() {
    let mut events = program(&[AUDIO]);
    events.push(TrackEvent::Removed(VIDEO));
    events.extend(
        later(program(&[AUDIO]), 10 * 90_000)
            .into_iter()
            .filter(|event| matches!(event, TrackEvent::Frame(id, _) if *id == AUDIO)),
    );
    let ts = mux(events);
    let versions = versions(&ts);
    assert_eq!(
        versions.iter().map(|pmt| pmt.pcr_pid).collect::<Vec<_>>(),
        [0x100, 0x101]
    );
    let pcrs = pcrs(&ts);
    let moved = pcrs.iter().position(|&(pid, ..)| pid == 0x101).unwrap();
    assert!(pcrs[..moved].iter().all(|&(pid, ..)| pid == 0x100));
    assert!(pcrs[moved..].iter().all(|&(pid, ..)| pid == 0x101));
    assert!(
        pcrs.windows(2).all(|pair| pair[1].1 > pair[0].1),
        "one time base"
    );
}

#[test]
fn declared_tracks_are_listed_before_their_frames() {
    // The PMT declares video that never comes: it is listed, and carries the
    // PCR in packets of its own.
    let mut events = vec![TrackEvent::Added(TrackInfo::declared::<H264>(
        VIDEO,
        Timescale::MPEG,
    ))];
    events.extend(track(AUDIO, &aac_frames()));
    let ts = mux(events);

    let demuxed = demux(ts.clone());
    assert_eq!(changes(&demuxed), ["+256 H264", "+257 Aac"]);
    assert_eq!(frames::<Aac>(&demuxed, AUDIO).len(), aac_frames().len());
    let pcrs = pcrs(&ts);
    assert!(pcrs.iter().all(|&(pid, ..)| pid == 0x100));
    // The audio starts at 0, below the PCR's delay: the PCR runs closer
    // behind it, and from the first frame on.
    assert!(pcrs.len() >= 10, "{pcrs:?}");
    assert!(
        pcrs.windows(2)
            .all(|pair| (3_600..9_000).contains(&(pair[1].1 - pair[0].1)))
    );
}

#[test]
fn late_frames_never_take_the_pcr_back() {
    let video = parse(H264Parser::new(), fixture("h264_5994.h264"));
    // Audio arrives 1.5 s behind the video it goes with, as an interleave
    // lets it out once it stops waiting for it.
    let aac = aac_frames();
    let late = 135_000;
    let mut audio = aac.iter().cycle();
    let mut arrivals = Vec::new();
    for (n, frame) in video.iter().enumerate() {
        arrivals.push(TrackEvent::frame(VIDEO, frame.clone()));
        if n % 2 == 0 {
            let mut frame = audio.next().unwrap().clone();
            frame.pts = video[n].dts().add_ticks(-late);
            frame.dts = None;
            arrivals.push(TrackEvent::frame(AUDIO, frame));
        }
    }
    let mut events = vec![
        TrackEvent::Added(TrackInfo::declared::<H264>(VIDEO, Timescale::MPEG)),
        TrackEvent::Added(TrackInfo::declared::<Aac>(AUDIO, Timescale::MPEG)),
    ];
    events.extend(later(arrivals, 200_000));
    let ts = mux(events);
    let pcrs = pcrs(&ts);
    assert!(pcrs.len() > 2, "{pcrs:?}");
    assert!(pcrs.iter().all(|&(_, _, jump)| !jump), "{pcrs:?}");
    assert!(
        pcrs.windows(2).all(|pair| pair[1].1 > pair[0].1),
        "{pcrs:?}"
    );
    // The tables repeat on the media clock, which late frames do not take
    // back either.
    let tables = ts
        .chunks(PACKET)
        .filter(|packet| packet[1] & 0x1F == 0 && packet[2] == 0)
        .count();
    let span = video.last().unwrap().dts().since(video[0].dts());
    assert!(tables as i64 <= span / 9_000 + 2, "{tables} PATs");
    let demuxed = demux(ts);
    assert_eq!(
        frames::<Aac>(&demuxed, AUDIO).len(),
        video.len().div_ceil(2)
    );
}

fn opaque(
    id: TrackId,
    stream_type: u8,
    descriptors: &'static [u8],
    kind: Kind,
) -> TrackInfo {
    let config = OpaqueConfig {
        kind,
        format: OpaqueFormat::Ts {
            stream_type,
            descriptors: Bytes::from_static(descriptors),
        },
    };
    TrackInfo::new::<Opaque>(id, config, Timescale::MPEG)
}

fn opaque_frame(at: i64, payload: &'static [u8]) -> Frame<Opaque> {
    Frame::<Opaque>::new(ticks(at), Bytes::from_static(payload)).key()
}

#[test]
fn tracks_whose_ids_are_not_pids_take_free_ones() {
    const AC3: &[u8] = &[
        0x05, 0x04, b'A', b'C', b'-', b'3', 0x0A, 0x04, b'p', b'o', b'r', 0,
    ];
    let ids = [TrackId(0x1000), TrackId(70_000), TrackId(5), TrackId(0x200)];
    let mut events: Vec<TrackEvent> = ids
        .iter()
        .map(|&id| TrackEvent::Added(opaque(id, 0x81, AC3, Kind::Audio)))
        .collect();
    for (n, &id) in ids.iter().enumerate() {
        events.push(TrackEvent::frame(
            id,
            opaque_frame(90_000 + n as i64, &[0x0B, 0x77, 1, 2]),
        ));
    }
    // A track that leaves and comes back takes its PID back.
    events.push(TrackEvent::Removed(ids[1]));
    events.push(TrackEvent::frame(
        ids[0],
        opaque_frame(100_000, &[0x0B, 0x77]),
    ));
    events.push(TrackEvent::Added(opaque(ids[1], 0x81, AC3, Kind::Audio)));
    events.push(TrackEvent::frame(
        ids[1],
        opaque_frame(110_000, &[0x0B, 0x77]),
    ));
    let ts = mux(events);

    let versions = versions(&ts);
    let pids = |pmt: &Pmt| {
        pmt.elementary_streams
            .iter()
            .map(|es| es.pid)
            .collect::<Vec<_>>()
    };
    assert_eq!(pids(&versions[0]), [0x100, 0x101, 0x102, 0x200]);
    assert_eq!(pids(&versions[1]), [0x100, 0x102, 0x200]);
    assert_eq!(pids(&versions[2]), [0x100, 0x102, 0x200, 0x101]);
    // Streams carried verbatim keep their stream type and descriptors.
    let es = &versions[0].elementary_streams[0];
    assert_eq!(
        (es.stream_type, &es.descriptors[..]),
        (StreamType::Ac3, AC3)
    );

    let demuxed = demux(ts);
    let frames = frames::<Opaque>(&demuxed, TrackId(0x101));
    assert_eq!(frames.len(), 2);
    assert_eq!(&frames[0].payload[..], [0x0B, 0x77, 1, 2]);
    assert_eq!(added(&demuxed)[0].kind(), Kind::Audio);
}

#[test]
fn timestamps_wrap_at_33_bits_and_unwrap_again() {
    let wrap = 1i64 << 33;
    let aac: Vec<Frame<Aac>> = aac_frames()
        .into_iter()
        .map(|mut frame| {
            frame.pts = frame.pts.add_ticks(wrap - 20_000);
            frame.dts = frame.dts.map(|dts| dts.add_ticks(wrap - 20_000));
            frame
        })
        .collect();
    let demuxed = demux(mux(track(AUDIO, &aac)));
    let carried = frames::<Aac>(&demuxed, AUDIO);
    assert_eq!(carried.len(), aac.len());
    assert!(
        carried
            .iter()
            .zip(&aac)
            .all(|(got, want)| got.pts == want.pts)
    );
    assert!(carried.last().unwrap().pts.ticks() > wrap, "past the wrap");
}

#[test]
fn a_new_time_base_is_marked_on_the_pcr() {
    let aac = aac_frames();
    // A run of frames from `at`, one AAC frame apart.
    let run = |frames: &[Frame<Aac>], at: i64| -> Vec<TrackEvent> {
        frames
            .iter()
            .enumerate()
            .map(|(n, frame)| {
                let pts = ticks(at + n as i64 * 2_090);
                TrackEvent::frame(
                    AUDIO,
                    Frame {
                        pts,
                        dts: None,
                        ..frame.clone()
                    },
                )
            })
            .collect()
    };
    let mut events = vec![TrackEvent::Added(TrackInfo::declared::<Aac>(
        AUDIO,
        Timescale::MPEG,
    ))];
    events.extend(run(&aac[..8], 100 * 90_000));
    // The source breaks off, and its clock restarts 90 s back.
    events.push(TrackEvent::Discontinuity);
    events.extend(run(&aac[8..16], 10 * 90_000));
    // Then it leaps a minute ahead without saying so.
    events.extend(run(&aac[16..], 70 * 90_000));
    let ts = mux(events);
    let pcrs = pcrs(&ts);
    let jumps: Vec<usize> = pcrs
        .iter()
        .enumerate()
        .filter(|(_, (_, _, jump))| *jump)
        .map(|(n, _)| n)
        .collect();
    assert_eq!(jumps.len(), 2, "the break, then the leap: {pcrs:?}");
    assert!(pcrs[jumps[0]].1 < pcrs[jumps[0] - 1].1);
    assert!(pcrs[jumps[1]].1 > pcrs[jumps[1] - 1].1 + 50 * 90_000);
    assert_eq!(frames::<Aac>(&demux(ts), AUDIO).len(), aac.len());
}

/// `frames` as a source that carries its parameter sets out of band
/// delivers them: without them in-band, and without configurations.
fn out_of_band<C: Codec<Payload = lumen::codec::NalUnits>>(
    frames: &[Frame<C>],
    parameter_set: impl Fn(u8) -> bool,
) -> Vec<Frame<C>> {
    frames
        .iter()
        .map(|frame| {
            let units = frame
                .payload
                .units()
                .iter()
                .filter(|unit| !parameter_set(unit[0]))
                .cloned()
                .collect();
            Frame {
                payload: lumen::codec::NalUnits::new(units),
                config: None,
                ..frame.clone()
            }
        })
        .collect()
}

#[test]
fn parameter_sets_carried_out_of_band_go_before_keyframes() {
    use cleave::{h264, h265};
    let avc = |header| matches!(h264::nal_type(header), h264::NAL_SPS | h264::NAL_PPS);
    let h264 = parse(H264Parser::new(), fixture("h264_5994.h264"));
    let config = h264[0].config.as_deref().unwrap().clone();
    let bare = out_of_band(&h264, avc);
    let mut events = vec![TrackEvent::Added(TrackInfo::new::<H264>(
        VIDEO,
        config.clone(),
        Timescale::MPEG,
    ))];
    events.extend(
        bare.iter()
            .map(|frame| TrackEvent::frame(VIDEO, frame.clone())),
    );
    let carried = frames::<H264>(&demux(mux(events)), VIDEO);
    // The stream decodes as if the parameter sets were in-band all along.
    assert_eq!(carried.len(), h264.len());
    assert_eq!(carried[0].config.as_deref(), Some(&config));
    for (got, want) in carried.iter().zip(&h264) {
        assert_eq!(
            (got.pts, got.dts(), got.flags),
            (want.pts, want.dts(), want.flags)
        );
        let has_sps = got
            .payload
            .units()
            .iter()
            .any(|unit| h264::nal_type(unit[0]) == h264::NAL_SPS);
        assert_eq!(
            has_sps,
            got.is_key(),
            "parameter sets before each keyframe only"
        );
    }

    let hevc = |header| {
        matches!(
            h265::nal_type(header),
            h265::NAL_VPS | h265::NAL_SPS | h265::NAL_PPS
        )
    };
    let h265 = parse(H265Parser::new(), fixture("hevc_2997.h265"));
    let config = h265[0].config.as_deref().unwrap().clone();
    let mut events = vec![TrackEvent::Added(TrackInfo::new::<H265>(
        VIDEO,
        config.clone(),
        Timescale::MPEG,
    ))];
    events.extend(
        out_of_band(&h265, hevc)
            .into_iter()
            .map(|frame| TrackEvent::frame(VIDEO, frame)),
    );
    let carried = frames::<H265>(&demux(mux(events)), VIDEO);
    assert_eq!(carried.len(), h265.len());
    assert_eq!(carried[0].config.as_deref(), Some(&config));
    let without =
        units::<H265>(|header| hevc(header) || h265::nal_type(header) == h265::NAL_AUD);
    same(
        &out_of_band(&h265, hevc),
        &out_of_band(&carried, hevc),
        without,
    );
}
