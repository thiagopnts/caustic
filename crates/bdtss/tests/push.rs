//! The push demuxer: any chunking, zero-copy slices, resynchronization,
//! losses, discontinuities, private sections, and resets.

mod common;

use bdtss::{Bytes, DataKind, DemuxerData, PacketSize, PushDemuxer};
use common::*;

/// Every unit of `chunks`, pushed in order, then flushed.
fn demux_with(
    mut demuxer: PushDemuxer,
    chunks: impl IntoIterator<Item = Bytes>,
) -> Vec<DemuxerData> {
    let mut units = Vec::new();
    for chunk in chunks {
        demuxer.push(chunk, |unit| units.push(unit));
    }
    demuxer.flush(|unit| units.push(unit));
    units
}

fn demux(chunks: impl IntoIterator<Item = Bytes>) -> Vec<DemuxerData> {
    demux_with(PushDemuxer::new(), chunks)
}

/// A stream with a PAT, a PMT declaring video, audio, and cues, and some of
/// each.
fn program() -> Ts {
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]).pmt(
        0x1000,
        1,
        &[es(0x1B, 0x100), es(0x0F, 0x101), es(0x86, 0x1F0)],
    );
    for n in 0..4u64 {
        let video: Vec<u8> = (0..700).map(|i| (i * 7 + n as usize) as u8).collect();
        ts.pes(0x100, VIDEO_ID, (Some(3_600 * n), None), &video);
        ts.pes(0x101, AUDIO_ID, (Some(1_920 * n), None), &[0xAA; 90]);
    }
    let cue = [0xFC, 0x30, 0x02, 0xAB, 0xCD];
    ts.section(0x1F0, &cue);
    ts
}

#[test]
fn any_chunking_yields_the_same_units() {
    let clip = fixture("bbb_clip.ts");
    let want = demux([clip.clone()]);
    assert!(
        want.iter().any(|unit| unit.section().is_some()),
        "the clip's cue"
    );
    for size in [1, 7, 187, 188, 189, 1316, 4096] {
        assert_eq!(demux(chunks(&clip, size)), want, "{size}-byte chunks");
    }
    let stream = program().bytes();
    let want = demux([stream.clone()]);
    for size in [1, 100, 188, 376] {
        assert_eq!(demux(chunks(&stream, size)), want, "{size}-byte chunks");
    }
}

#[test]
fn single_packet_units_are_slices_of_the_input() {
    let mut ts = Ts::new();
    ts.pes(0x100, AUDIO_ID, (Some(90_000), None), &[1, 2, 3, 4]);
    let stream = ts.bytes();
    let units = demux([stream.clone()]);
    let pes = units[0].pes().expect("a PES");
    let input = stream.as_ptr_range();
    assert!(input.contains(&pes.data.as_ptr()), "no copy");
    assert_eq!(&pes.data[..], [1, 2, 3, 4]);
}

#[test]
fn garbage_between_packets_is_skipped() {
    let ts = program();
    let want = demux([ts.bytes()]);
    let mut noisy = Vec::new();
    for (i, packet) in ts.packets().iter().enumerate() {
        noisy.extend_from_slice(packet);
        // Bursts of every length up to more than a packet, with sync bytes
        // that lead nowhere, between runs of clean packets.
        if i % 3 == 0 {
            let burst = i * 37 % 300;
            noisy.extend((0..burst).map(|n| if n % 50 == 3 { 0x47 } else { n as u8 }));
        }
    }
    let noisy = Bytes::from(noisy);
    assert_eq!(demux([noisy.clone()]), want);
    for size in [1, 64, 188, 1000] {
        assert_eq!(demux(chunks(&noisy, size)), want, "{size}-byte chunks");
    }
}

#[test]
fn a_truncated_packet_costs_only_its_pes() {
    let ts = program();
    let mut damaged = Vec::new();
    for (i, packet) in ts.packets().iter().enumerate() {
        // The PMT survives; the first video PES loses bytes of its second
        // packet.
        damaged.extend_from_slice(if i == 3 { &packet[..100] } else { packet });
    }
    let units = demux([Bytes::from(damaged)]);
    let video: Vec<_> = units
        .iter()
        .filter(|unit| unit.pid == 0x100)
        .filter_map(DemuxerData::pes)
        .collect();
    assert_eq!(video.len(), 4);
    assert!(video[0].corrupt);
    assert!(video[1..].iter().all(|pes| !pes.corrupt));
}

#[test]
fn other_framings_work_in_any_chunking() {
    let ts = program();
    let want = demux([ts.bytes()]);
    let m2ts: Vec<u8> = ts
        .packets()
        .iter()
        .flat_map(|packet| [&[0x40, 0x00, 0x12, 0x34][..], packet].concat())
        .collect();
    let dvb: Vec<u8> = ts
        .packets()
        .iter()
        .flat_map(|packet| [&packet[..], &[0x47; 16]].concat())
        .collect();
    for (framing, stream) in [(PacketSize::M2ts, m2ts), (PacketSize::Dvb, dvb)] {
        let stream = Bytes::from(stream);
        for size in [1, 192, 500, stream.len()] {
            let demuxer = PushDemuxer::with_packet_size(framing);
            assert_eq!(
                demux_with(demuxer, chunks(&stream, size)),
                want,
                "{framing:?}"
            );
        }
    }
}

#[test]
fn lost_packets_mark_their_pes_corrupt() {
    let mut ts = Ts::new();
    let data: Vec<u8> = (0..600u32).map(|i| i as u8).collect();
    ts.pes(0x100, AUDIO_ID, (Some(0), None), &data)
        .pes(0x100, AUDIO_ID, (Some(1_920), None), &[7; 10])
        .pes(0x100, AUDIO_ID, (Some(3_840), None), &[8; 10]);
    ts.packets_mut().remove(1); // the PES's second packet
    let units = demux([ts.bytes()]);
    let pes: Vec<_> = units.iter().filter_map(DemuxerData::pes).collect();
    assert_eq!(pes.len(), 3);
    assert!(pes[0].corrupt);
    assert!(
        pes[0].data.len() < data.len(),
        "what arrived, without the gap"
    );
    assert!(!pes[1].corrupt && !pes[2].corrupt);
}

#[test]
fn transport_errors_drop_the_packet_and_mark_its_pes() {
    let mut ts = Ts::new();
    ts.pes(0x100, AUDIO_ID, (Some(0), None), &[1; 400]).pes(
        0x100,
        AUDIO_ID,
        (Some(1_920), None),
        &[2; 10],
    );
    ts.packets_mut()[1][1] |= 0x80; // transport_error_indicator
    let units = demux([ts.bytes()]);
    let pes: Vec<_> = units.iter().filter_map(DemuxerData::pes).collect();
    assert!(pes[0].corrupt);
    assert!(!pes[1].corrupt);
}

#[test]
fn the_discontinuity_indicator_marks_its_pes() {
    let mut ts = Ts::new();
    ts.pes(0x100, VIDEO_ID, (Some(900_000), None), &[1; 300])
        .pes_with(0x100, VIDEO_ID, (Some(90_000), None), &[2; 300], true)
        .pes(0x100, VIDEO_ID, (Some(93_600), None), &[3; 300]);
    let units = demux([ts.bytes()]);
    let flags: Vec<_> = units
        .iter()
        .filter_map(DemuxerData::pes)
        .map(|pes| (pes.discontinuity, pes.corrupt))
        .collect();
    assert_eq!(flags, [(false, false), (true, false), (false, false)]);
}

#[test]
fn declared_section_pids_carry_private_sections() {
    let cue = beacon::SpliceInfoSection::default().encode().unwrap();
    let long_cue = beacon::SpliceInfoSection {
        descriptors: vec![beacon::SpliceDescriptor::Unknown {
            tag: 0x01,
            data: vec![0x5A; 250],
        }],
        ..Default::default()
    }
    .encode()
    .unwrap();
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)])
        .pmt(0x1000, 1, &[es(0x1B, 0x100), es(0x86, 0x1F0)])
        .section(0x1F0, &cue)
        .section(0x1F0, &long_cue);
    // Two cues in one packet.
    let mut payload = [&[0][..], &cue, &cue].concat();
    payload.resize(184, 0xFF);
    ts.packet(0x1F0, true, false, &payload);
    // A PID no PMT declares does not carry sections.
    ts.section(0x1F1, &cue);

    let units = demux([ts.bytes()]);
    let sections: Vec<&Bytes> = units.iter().filter_map(DemuxerData::section).collect();
    assert_eq!(sections, [&cue[..], &long_cue[..], &cue[..], &cue[..]]);
    assert!(units.iter().all(|unit| unit.pid != 0x1F1));
}

#[test]
fn a_section_ending_in_the_next_unit_start_is_finished_by_its_pointer() {
    // A PMT whose last bytes come in the packet that starts the next
    // version: that packet's pointer field points past them.
    let first = pmt_section(1, 0x100, 0, &[es(0x1B, 0x100), es(0x0F, 0x101)]);
    let second = pmt_section(1, 0x100, 1, &[es(0x1B, 0x100)]);
    let (head, tail) = first.split_at(20);
    let mut ts = Ts::new();
    ts.pat(&[(1, 0x1000)]);
    ts.packet(0x1000, true, false, &[&[0][..], head].concat());
    let mut payload = [&[tail.len() as u8][..], tail, &second].concat();
    payload.resize(184, 0xFF);
    ts.packet(0x1000, true, false, &payload);

    let versions: Vec<u8> = demux([ts.bytes()])
        .iter()
        .filter_map(DemuxerData::pmt)
        .map(|pmt| pmt.version)
        .collect();
    assert_eq!(versions, [0, 1]);
}

#[test]
fn reset_forgets_partial_packets_and_open_units() {
    let mut ts = Ts::new();
    ts.pes(0x100, AUDIO_ID, (Some(0), None), &[1; 400]);
    let first = ts.bytes();
    let mut demuxer = PushDemuxer::new();
    let mut units = Vec::new();
    // Half a PES, and half a packet.
    demuxer.push(first.slice(..188 + 94), |unit| units.push(unit));
    demuxer.reset();

    let mut ts = Ts::new();
    ts.pes(0x100, AUDIO_ID, (Some(90_000), None), &[2; 10]).pes(
        0x100,
        AUDIO_ID,
        (Some(91_920), None),
        &[3; 10],
    );
    demuxer.push(ts.bytes(), |unit| units.push(unit));
    demuxer.flush(|unit| units.push(unit));
    let pes: Vec<_> = units.iter().filter_map(DemuxerData::pes).collect();
    assert_eq!(pes.len(), 2);
    assert!(
        pes.iter().all(|pes| !pes.corrupt),
        "counters restart cleanly"
    );
    assert_eq!(pes[0].pts.unwrap().ticks(), 90_000);
}

#[test]
fn null_packets_and_unknown_payloads_yield_nothing() {
    let mut ts = Ts::new();
    for _ in 0..3 {
        ts.packet(0x1FFF, false, false, &[0xFF; 184]);
    }
    ts.packet(0x300, true, false, &[0x11; 184]);
    assert!(demux([ts.bytes()]).is_empty());
    assert!(matches!(
        demux([program().bytes()]).first().map(|unit| &unit.kind),
        Some(DataKind::Pat(_))
    ));
}
