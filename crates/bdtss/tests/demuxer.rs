//! End-to-end demuxer tests.
//!
//! These build synthetic transport streams from scratch — PAT → PMT → PES with
//! PTS/DTS — and drive them through [`Demuxer`], asserting the parsed units.
//! The builders use an independent bit-by-bit MPEG-2 CRC so a correct PAT/PMT
//! is an independent oracle for the crate's table-driven CRC.

use bdtss::{DataKind, Demuxer, PacketSize, ParseOutcome, StreamType};

// ---------------------------------------------------------------------------
// Builders
// ---------------------------------------------------------------------------

/// Independent (table-free) MPEG-2 CRC-32, poly 0x04C11DB7, init 0xFFFFFFFF.
fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= (b as u32) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

const PACKET: usize = 188;
const SYNC: u8 = 0x47;

/// A payload-only TS packet, zero-padded to 188 bytes.
fn ts_packet(pid: u16, cc: u8, pusi: bool, payload: &[u8]) -> Vec<u8> {
    let mut buf = vec![0u8; PACKET];
    buf[0] = SYNC;
    buf[1] = (pid >> 8) as u8 & 0x1F;
    buf[2] = pid as u8;
    buf[3] = 0x10 | (cc & 0x0F);
    if pusi {
        buf[1] |= 0x40;
    }
    assert!(
        payload.len() <= PACKET - 4,
        "payload too big for one packet"
    );
    buf[4..4 + payload.len()].copy_from_slice(payload);
    buf
}

fn pat_section(ts_id: u16, programs: &[(u16, u16)]) -> Vec<u8> {
    let section_length = 5 + programs.len() * 4 + 4;
    let mut data = vec![0u8; 3 + section_length];
    data[0] = 0x00; // table_id PAT
    data[1] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
    data[2] = section_length as u8;
    data[3] = (ts_id >> 8) as u8;
    data[4] = ts_id as u8;
    data[5] = 0xC1;
    let mut off = 8;
    for &(num, pid) in programs {
        data[off] = (num >> 8) as u8;
        data[off + 1] = num as u8;
        data[off + 2] = 0xE0 | ((pid >> 8) as u8 & 0x1F);
        data[off + 3] = pid as u8;
        off += 4;
    }
    let crc = crc32(&data[..off]);
    data[off..off + 4].copy_from_slice(&crc.to_be_bytes());
    data
}

fn pmt_section(program_num: u16, pcr_pid: u16, streams: &[(u8, u16)]) -> Vec<u8> {
    let section_length = 9 + streams.len() * 5 + 4;
    let mut data = vec![0u8; 3 + section_length];
    data[0] = 0x02; // table_id PMT
    data[1] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
    data[2] = section_length as u8;
    data[3] = (program_num >> 8) as u8;
    data[4] = program_num as u8;
    data[5] = 0xC1;
    data[8] = 0xE0 | ((pcr_pid >> 8) as u8 & 0x1F);
    data[9] = pcr_pid as u8;
    data[10] = 0xF0;
    data[11] = 0x00;
    let mut off = 12;
    for &(stream_type, pid) in streams {
        data[off] = stream_type;
        data[off + 1] = 0xE0 | ((pid >> 8) as u8 & 0x1F);
        data[off + 2] = pid as u8;
        data[off + 3] = 0xF0;
        data[off + 4] = 0x00;
        off += 5;
    }
    let crc = crc32(&data[..off]);
    data[off..off + 4].copy_from_slice(&crc.to_be_bytes());
    data
}

/// Wraps a PSI section with a zero pointer field for embedding in a TS packet.
fn psi_payload(section: &[u8]) -> Vec<u8> {
    let mut v = vec![0u8; 1 + section.len()];
    v[1..].copy_from_slice(section);
    v
}

fn encode_ts(marker: u8, value: i64) -> [u8; 5] {
    [
        marker << 4 | ((value >> 29) & 0x0E) as u8 | 0x01,
        (value >> 22) as u8,
        ((value >> 14) & 0xFE) as u8 | 0x01,
        (value >> 7) as u8,
        ((value << 1) & 0xFE) as u8 | 0x01,
    ]
}

fn pes_payload(stream_id: u8, pts: i64, has_pts: bool, data: &[u8]) -> Vec<u8> {
    let mut opt = Vec::new();
    let flags = if has_pts {
        opt.extend_from_slice(&encode_ts(0x02, pts));
        0b10u8
    } else {
        0
    };
    let total = 3 + opt.len() + data.len();
    let packet_length = if stream_id == 0xE0 { 0 } else { total };
    let mut buf = Vec::new();
    buf.extend_from_slice(&[0x00, 0x00, 0x01, stream_id]);
    buf.extend_from_slice(&[(packet_length >> 8) as u8, packet_length as u8]);
    buf.push(0x80);
    buf.push(flags << 6);
    buf.push(opt.len() as u8);
    buf.extend_from_slice(&opt);
    buf.extend_from_slice(data);
    buf
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[test]
fn synthetic_stream() {
    let mut stream = Vec::new();
    stream.extend(ts_packet(
        0x0000,
        0,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    stream.extend(ts_packet(
        0x1000,
        0,
        true,
        &psi_payload(&pmt_section(1, 0x100, &[(0x1B, 0x100), (0x0F, 0x101)])),
    ));
    let video = [0x00, 0x00, 0x00, 0x01, 0x65];
    let audio = [0xFF, 0xF1, 0x50, 0x40];
    stream.extend(ts_packet(
        0x100,
        0,
        true,
        &pes_payload(0xE0, 90000, true, &video),
    ));
    stream.extend(ts_packet(
        0x101,
        0,
        true,
        &pes_payload(0xC0, 90000, true, &audio),
    ));
    stream.extend(ts_packet(
        0x100,
        1,
        true,
        &pes_payload(0xE0, 93754, true, &video),
    ));
    stream.extend(ts_packet(
        0x101,
        1,
        true,
        &pes_payload(0xC0, 97680, true, &audio),
    ));

    let (mut got_pat, mut got_pmt) = (false, false);
    let mut video_pts = Vec::new();
    let mut audio_pts = Vec::new();

    for unit in Demuxer::new(stream.as_slice()) {
        let unit = unit.unwrap();
        match &unit.kind {
            DataKind::Pat(pat) => {
                got_pat = true;
                assert_eq!(pat.programs.len(), 1);
                assert_eq!(pat.programs[0].pmt_pid, 0x1000);
            }
            DataKind::Pmt(pmt) => {
                got_pmt = true;
                assert_eq!(pmt.elementary_streams.len(), 2);
                assert_eq!(pmt.pcr_pid, 0x100);
                assert_eq!(pmt.elementary_streams[0].stream_type, StreamType::H264);
                assert_eq!(pmt.elementary_streams[1].stream_type, StreamType::AdtsAac);
            }
            DataKind::Pes(pes) => {
                if let Some(pts) = pes.pts {
                    match unit.pid {
                        0x100 => video_pts.push(pts.ticks()),
                        0x101 => audio_pts.push(pts.ticks()),
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    assert!(got_pat, "expected a PAT");
    assert!(got_pmt, "expected a PMT");
    // Both PES per PID are emitted: the first by the second PUSI, the second at
    // the end-of-stream drain (gap G15).
    assert_eq!(video_pts, vec![90000, 93754]);
    assert_eq!(audio_pts, vec![90000, 97680]);
}

/// The same stream wrapped in M2TS (192) and DVB-FEC (204) framing must parse
/// identically.
#[test]
fn alternative_packet_sizes() {
    fn build_188() -> Vec<Vec<u8>> {
        vec![
            ts_packet(
                0x0000,
                0,
                true,
                &psi_payload(&pat_section(1, &[(1, 0x1000)])),
            ),
            ts_packet(
                0x1000,
                0,
                true,
                &psi_payload(&pmt_section(1, 0x100, &[(0x1B, 0x100)])),
            ),
            ts_packet(0x100, 0, true, &pes_payload(0xE0, 90000, true, &[0xAA; 8])),
            ts_packet(0x100, 1, true, &pes_payload(0xE0, 93754, true, &[0xAA; 8])),
        ]
    }

    let count_units = |stream: Vec<u8>, size: PacketSize| {
        Demuxer::with_packet_size(stream.as_slice(), size)
            .map(Result::unwrap)
            .fold((0, 0), |(pmt, pes), u| match u.kind {
                DataKind::Pmt(_) => (pmt + 1, pes),
                DataKind::Pes(_) => (pmt, pes + 1),
                _ => (pmt, pes),
            })
    };

    // 188
    let flat: Vec<u8> = build_188().concat();
    assert_eq!(count_units(flat, PacketSize::Ts), (1, 2));

    // 192: 4-byte TP_extra_header prefix on each packet.
    let mut m2ts = Vec::new();
    for p in build_188() {
        m2ts.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
        m2ts.extend_from_slice(&p);
    }
    assert_eq!(count_units(m2ts, PacketSize::M2ts), (1, 2));

    // 204: 16-byte FEC trailer on each packet.
    let mut dvb = Vec::new();
    for p in build_188() {
        dvb.extend_from_slice(&p);
        dvb.extend_from_slice(&[0u8; 16]);
    }
    assert_eq!(count_units(dvb, PacketSize::Dvb), (1, 2));
}

#[test]
fn packets_parser_intercepts_pid() {
    let mut stream = Vec::new();
    stream.extend(ts_packet(
        0x0000,
        0,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    stream.extend(ts_packet(
        0x1000,
        0,
        true,
        &psi_payload(&pmt_section(1, 0x100, &[(0x1B, 0x100)])),
    ));
    stream.extend(ts_packet(500, 0, true, &[0xFC, 0x30, 0x11]));
    stream.extend(ts_packet(500, 1, true, &[0xFC, 0x30, 0x11])); // triggers flush

    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let saw_500 = Arc::new(AtomicBool::new(false));
    let saw_pat = Arc::new(AtomicBool::new(false));
    let (s500, spat) = (saw_500.clone(), saw_pat.clone());

    let demuxer = Demuxer::new(stream.as_slice()).with_parser(move |packets| {
        match packets[0].header.pid {
            500 => {
                s500.store(true, Ordering::Relaxed);
                ParseOutcome::Skip(Vec::new()) // intercept, emit nothing
            }
            0 => {
                spat.store(true, Ordering::Relaxed); // gap G22: parser sees PSI PIDs too
                ParseOutcome::Continue
            }
            _ => ParseOutcome::Continue,
        }
    });

    let units: Vec<_> = demuxer.map(Result::unwrap).collect();
    assert!(
        saw_500.load(Ordering::Relaxed),
        "parser was invoked for PID 500"
    );
    assert!(
        saw_pat.load(Ordering::Relaxed),
        "parser was invoked for the PAT PID"
    );
    // PID 500 produced no DemuxerData (intercepted); PAT/PMT still parsed.
    assert!(units.iter().any(|u| matches!(u.kind, DataKind::Pat(_))));
    assert!(units.iter().any(|u| matches!(u.kind, DataKind::Pmt(_))));
}

#[test]
fn parser_continue_keeps_standard_parsing() {
    // Gap G21: returning Continue (even after inspecting) runs standard parsing.
    let mut stream = Vec::new();
    stream.extend(ts_packet(
        0x0000,
        0,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    stream.extend(ts_packet(
        0x0000,
        1,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    let demuxer = Demuxer::new(stream.as_slice()).with_parser(|_| ParseOutcome::Continue);
    let pats = demuxer
        .map(Result::unwrap)
        .filter(|u| matches!(u.kind, DataKind::Pat(_)))
        .count();
    // Each single-packet PAT completes on its own add (PSI-completeness path).
    assert_eq!(pats, 2, "Continue did not suppress standard parsing");
}

#[test]
fn empty_stream_is_immediately_done() {
    let mut demuxer = Demuxer::new([].as_slice());
    assert!(demuxer.next().is_none());
}

#[test]
fn corrupt_packet_is_skipped() {
    let pat = psi_payload(&pat_section(1, &[(1, 0x1000)]));
    let mut stream = Vec::new();
    stream.extend(ts_packet(0x0000, 0, true, &pat));
    stream.extend(vec![0u8; PACKET]); // bad sync byte
    stream.extend(ts_packet(0x0000, 1, true, &pat));

    let pats = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter(|u| matches!(u.kind, DataKind::Pat(_)))
        .count();
    assert!(pats >= 1, "a PAT parses despite the corrupt packet");
}

#[test]
fn truncated_trailing_packet_drains_cleanly() {
    // Gap G28: a stream whose length isn't a multiple of 188 must end cleanly.
    let mut stream = Vec::new();
    stream.extend(ts_packet(
        0x0000,
        0,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    stream.extend(ts_packet(
        0x0000,
        1,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));
    stream.extend_from_slice(&[0x47, 0x40, 0x00]); // 3 trailing bytes (partial)

    let results: Vec<_> = Demuxer::new(stream.as_slice()).collect();
    assert!(
        results.iter().all(Result::is_ok),
        "no error, just a clean end"
    );
    let pats = results
        .into_iter()
        .flatten()
        .filter(|u| u.pat().is_some())
        .count();
    assert_eq!(pats, 2, "both PATs parsed; the 3 trailing bytes dropped");
}

#[test]
fn multiple_sections_in_one_payload() {
    // Gap G2: two PAT sections concatenated in one packet payload → two units.
    let mut payload = vec![0x00]; // pointer field
    payload.extend(pat_section(1, &[(1, 0x1000)]));
    payload.extend(pat_section(2, &[(2, 0x2000)]));
    let stream = ts_packet(0x0000, 0, true, &payload);

    let pats: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter_map(|u| u.pat().cloned())
        .collect();
    assert_eq!(pats.len(), 2);
    assert_eq!(pats[0].transport_stream_id, 1);
    assert_eq!(pats[1].transport_stream_id, 2);
}

#[test]
fn pat_then_pmt_discovered_only_at_eof() {
    // Gap G23: PAT and PMT each arrive as a single packet with no following
    // PUSI, so both flush only during the end-of-stream drain. The PID-sorted
    // drain must process the PAT (PID 0) first so the PMT PID is recognized.
    let mut stream = Vec::new();
    stream.extend(ts_packet(
        0x1000,
        0,
        true,
        &psi_payload(&pmt_section(1, 0x100, &[(0x1B, 0x100)])),
    ));
    stream.extend(ts_packet(
        0x0000,
        0,
        true,
        &psi_payload(&pat_section(1, &[(1, 0x1000)])),
    ));

    let units: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .collect();
    assert!(
        units.iter().any(|u| u.pat().is_some()),
        "PAT emitted at drain"
    );
    assert!(
        units.iter().any(|u| u.pmt().is_some()),
        "PMT recognized as PSI because the PAT registered its PID first"
    );
}

#[test]
fn unknown_pid_without_pes_start_code_yields_nothing() {
    // Gap G27: a non-PSI PID whose payload isn't a PES start code is dropped.
    let mut stream = Vec::new();
    stream.extend(ts_packet(0x300, 0, true, &[0x11, 0x22, 0x33]));
    stream.extend(ts_packet(0x300, 1, true, &[0x44, 0x55, 0x66]));
    let units: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .collect();
    assert!(units.is_empty());
}

#[test]
fn pes_bounded_packet_length_clamps_data() {
    // Gap G3: an audio PES with a non-zero packet_length smaller than the
    // buffered payload clamps Data to the declared length.
    let payload = pes_payload(0xC0, 90000, true, &[1, 2, 3, 4, 5]);
    // payload_length for 0xC0 == 3 + 5(pts opt) + 5(data) = 13, so data is the
    // trailing 5 bytes. Append junk after; it must be excluded.
    let mut padded = payload.clone();
    padded.extend_from_slice(&[0xEE; 20]);
    let mut stream = ts_packet(0x100, 0, true, &padded);
    // A second PUSI on the same PID flushes the first.
    stream.extend(ts_packet(0x100, 1, true, &payload));

    // PID 0x100 isn't in any PMT, so it's parsed as PES (payload starts 000001).
    let pes: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter_map(|u| u.pes().cloned())
        .collect();
    assert_eq!(pes[0].data.len(), 5, "clamped to declared packet_length");
    assert_eq!(&pes[0].data[..], &[1, 2, 3, 4, 5]);
}

#[test]
fn no_optional_header_stream_ids() {
    // Gap G5: every headerless stream id takes the no-optional-header path.
    for sid in [0xBCu8, 0xBE, 0xBF, 0xF0, 0xF1, 0xF2, 0xF8, 0xFF] {
        // 000001, stream_id, length=4, then 4 payload bytes.
        let payload = [0x00, 0x00, 0x01, sid, 0x00, 0x04, 0xAA, 0xBB, 0xCC, 0xDD];
        let mut stream = ts_packet(0x100, 0, true, &payload);
        stream.extend(ts_packet(0x100, 1, true, &payload)); // flush trigger

        let pes = Demuxer::new(stream.as_slice())
            .map(Result::unwrap)
            .find_map(|u| u.pes().cloned())
            .unwrap_or_else(|| panic!("no PES for stream id {sid:#x}"));
        assert_eq!(pes.stream_id, sid);
        assert_eq!(pes.pts, None, "headerless stream {sid:#x} has no PTS");
        assert_eq!(&pes.data[..], &[0xAA, 0xBB, 0xCC, 0xDD]);
    }
}

#[test]
fn pes_split_across_packets_reassembles() {
    // A PES whose data spans multiple TS packets is reassembled in order. A
    // bounded stream id (0xC0) carries an explicit packet_length, so the data
    // is clamped exactly — an unbounded video PES (0xE0) would, correctly,
    // include the final packet's stuffing.
    let data: Vec<u8> = (0..400u32).map(|i| i as u8).collect();
    let pes = pes_payload(0xC0, 144000, true, &data);
    let (first, rest) = pes.split_at(184);
    let (second, third) = rest.split_at(184);

    let mut stream = Vec::new();
    stream.extend(ts_packet(0x100, 0, true, first));
    stream.extend(ts_packet(0x100, 1, false, second));
    stream.extend(ts_packet(0x100, 2, false, third));
    // Next PUSI flushes the assembled PES.
    stream.extend(ts_packet(
        0x100,
        3,
        true,
        &pes_payload(0xC0, 147000, true, &[0]),
    ));

    let first_pes = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .find_map(|u| u.pes().cloned())
        .unwrap();
    assert_eq!(first_pes.pts.unwrap().ticks(), 144000);
    assert_eq!(&first_pes.data[..], &data[..]);
}

#[test]
fn psi_section_spanning_two_packets() {
    // Gap (review): a PAT large enough to exceed one TS packet must be
    // reassembled across packets, CRC-verified over the join, and parsed —
    // exercised end-to-end through the Demuxer, not just the is_psi_complete bool.
    let programs: Vec<(u16, u16)> = (1..=45).map(|i| (i, 0x100 + i)).collect();
    let payload = psi_payload(&pat_section(7, &programs));
    assert!(
        payload.len() > 184,
        "must span two packets, got {}",
        payload.len()
    );

    let (first, rest) = payload.split_at(184);
    let mut stream = Vec::new();
    stream.extend(ts_packet(0x0000, 0, true, first));
    stream.extend(ts_packet(0x0000, 1, false, rest)); // continuation, no PUSI

    let pats: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter_map(|u| u.pat().cloned())
        .collect();
    assert_eq!(
        pats.len(),
        1,
        "the split PAT reassembles into exactly one unit"
    );
    assert_eq!(pats[0].transport_stream_id, 7);
    assert_eq!(pats[0].programs.len(), 45, "all programs survive the join");
}

#[test]
fn psi_with_nonzero_pointer_field() {
    // Gap (review): pointer_field != 0 with filler bytes before the section.
    let section = pat_section(1, &[(1, 0x1000)]);
    let mut payload = vec![0x03, 0xFF, 0xFF, 0xFF]; // pointer_field = 3, then filler
    payload.extend(&section);
    let stream = ts_packet(0x0000, 0, true, &payload);

    let pats: Vec<_> = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter_map(|u| u.pat().cloned())
        .collect();
    assert_eq!(pats.len(), 1);
    assert_eq!(pats[0].programs[0].pmt_pid, 0x1000);
}

#[test]
fn psi_with_trailing_stuffing() {
    // Gap (review): a valid section followed by 0xFF stuffing yields exactly one
    // unit; the stuffing is ignored.
    let mut payload = vec![0x00]; // pointer field
    payload.extend(pat_section(1, &[(1, 0x1000)]));
    payload.extend([0xFF, 0xFF, 0xFF, 0xFF]);
    let stream = ts_packet(0x0000, 0, true, &payload);

    let pats = Demuxer::new(stream.as_slice())
        .map(Result::unwrap)
        .filter(|u| u.pat().is_some())
        .count();
    assert_eq!(pats, 1);
}

#[test]
fn psi_pointer_field_out_of_range_yields_nothing() {
    // Gap (review): a pointer_field past the payload end is dropped cleanly at
    // the EOF drain (no completeness flush, no panic, no output).
    let mut payload = vec![0xFF]; // pointer_field = 255, far past the payload
    payload.extend([0xAA; 20]);
    let stream = ts_packet(0x0000, 0, true, &payload);

    let results: Vec<_> = Demuxer::new(stream.as_slice()).collect();
    assert!(results.iter().all(Result::is_ok));
    assert_eq!(
        results
            .into_iter()
            .flatten()
            .filter(|u| u.pat().is_some())
            .count(),
        0
    );
}

#[test]
fn partial_psi_section_at_eof_is_dropped() {
    // Gap (review): a section whose declared length exceeds the bytes present,
    // with no continuation packet, is flushed at EOF and silently dropped.
    // section_length = 0x20 (32) but only a few bytes follow.
    let payload = vec![0x00, 0x00, 0xB0, 0x20, 0x01, 0x02];
    let stream = ts_packet(0x0000, 0, true, &payload);

    let results: Vec<_> = Demuxer::new(stream.as_slice()).collect();
    assert!(results.iter().all(Result::is_ok), "clean finish, no error");
    assert_eq!(
        results
            .into_iter()
            .flatten()
            .filter(|u| u.pat().is_some())
            .count(),
        0
    );
}

#[test]
fn arbitrary_bytes_never_panic() {
    // Fuzz-lite (gap G17): drive the demuxer and low-level parsers with
    // deterministic pseudo-random bytes; nothing may panic.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as u8
    };
    for _ in 0..256 {
        let len = 188 * (1 + (next() as usize % 6));
        let blob: Vec<u8> = (0..len).map(|_| next()).collect();
        let _ = Demuxer::new(blob.as_slice())
            .take(10_000)
            .filter_map(Result::ok)
            .count();
        let _ = bdtss::parse_packet(&blob[..PACKET.min(blob.len())]);
        let _ = bdtss::parse_pes(bdtss::Bytes::copy_from_slice(&blob));
        let _ = bdtss::parse_pat_section(bdtss::Bytes::copy_from_slice(&blob));
        let _ = bdtss::parse_pmt_section(bdtss::Bytes::copy_from_slice(&blob));
    }
}
