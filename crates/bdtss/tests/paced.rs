//! Transport streams released at the pace of their PCRs, on Tokio's paused
//! clock: each piece comes when its PCR falls due, to the millisecond the
//! timer keeps.

#![cfg(feature = "waveguide")]

use std::collections::VecDeque;
use std::io;
use std::time::Duration;

use bdtss::framing::{TsDemux, TsMux};
use bdtss::waveguide::Paced;
use bdtss::{Bytes, BytesMut, PacketSize, Packetizer, Pcr};
use lumen::stage::Stage;
use tokio::time::Instant;
use waveguide::Input;

/// A millisecond of the 27 MHz clock.
const MS: u64 = 27_000;
/// The PCR's range.
const WRAP: u64 = (1 << 33) * 300;

/// An input that gives its data in chunks.
struct Chunks(VecDeque<Bytes>);

impl Chunks {
    fn of(data: &Bytes, size: usize) -> Self {
        Self(
            (0..data.len())
                .step_by(size)
                .map(|at| data.slice(at..(at + size).min(data.len())))
                .collect(),
        )
    }
}

impl Input for Chunks {
    async fn read(&mut self) -> io::Result<Option<Bytes>> {
        Ok(self.0.pop_front())
    }
}

/// What `paced` releases, each piece with when it came.
async fn play<I: Input>(mut paced: Paced<I>) -> Vec<(Duration, Bytes)> {
    let start = Instant::now();
    let mut pieces = Vec::new();
    while let Some(piece) = paced.read().await.unwrap() {
        pieces.push((start.elapsed(), piece));
    }
    pieces
}

fn ms(ms: u64) -> Duration {
    Duration::from_millis(ms)
}

/// `ticks` of the 27 MHz clock.
fn ticks(ticks: u64) -> Duration {
    Duration::from_nanos(ticks * 1_000 / 27)
}

/// The PID and PCR of a 188-byte packet that carries one.
fn pcr_of(packet: &[u8]) -> Option<(u16, u64)> {
    if packet[0] != 0x47
        || packet[3] & 0x20 == 0
        || packet[4] < 7
        || packet[5] & 0x10 == 0
    {
        return None;
    }
    let pid = (u16::from(packet[1] & 0x1F) << 8) | u16::from(packet[2]);
    let b = &packet[6..12];
    let base = (u64::from(b[0]) << 25)
        | (u64::from(b[1]) << 17)
        | (u64::from(b[2]) << 9)
        | (u64::from(b[3]) << 1)
        | u64::from(b[4] >> 7);
    let extension = (u64::from(b[4] & 0x01) << 8) | u64::from(b[5]);
    Some((pid, base * 300 + extension))
}

/// When each piece that starts with a PCR came, and its PCR.
fn pcr_times(pieces: &[(Duration, Bytes)], sync: usize) -> Vec<(u64, Duration)> {
    pieces
        .iter()
        .filter_map(|(at, piece)| {
            let packet = piece.get(sync..sync + 188)?;
            pcr_of(packet).map(|(_, pcr)| (pcr, *at))
        })
        .collect()
}

/// A stream of PCR packets, each followed by three null packets.
fn stream(pcrs: &[(u16, u64, bool)]) -> Bytes {
    let mut packetizer = Packetizer::new();
    let mut out = BytesMut::new();
    for &(pid, pcr, discontinuity) in pcrs {
        packetizer.pcr(pid, Pcr(pcr), discontinuity, &mut out);
        for _ in 0..3 {
            let mut null = [0xFF; 188];
            null[..4].copy_from_slice(&[0x47, 0x1F, 0xFF, 0x10]);
            out.extend_from_slice(&null);
        }
    }
    out.freeze()
}

/// PCRs on PID 256 at each of `times`, in milliseconds.
fn every(times: impl IntoIterator<Item = u64>) -> Vec<(u16, u64, bool)> {
    times.into_iter().map(|at| (256, at * MS, false)).collect()
}

/// The bundled clip as caustic's mux writes it: the clip itself carries no
/// PCRs, and the mux puts them on its video PID.
fn clip() -> Bytes {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/bbb_clip.ts");
    let raw = Bytes::from(std::fs::read(path).expect("read the clip"));
    let mut events = Vec::new();
    let mut demux = TsDemux::new();
    demux.push(raw, &mut events);
    demux.flush(&mut events);
    let mut mux = TsMux::new();
    let mut chunks: Vec<Bytes> = Vec::new();
    for event in events {
        mux.push(event, &mut chunks);
    }
    mux.flush(&mut chunks);
    Bytes::from(chunks.concat())
}

#[tokio::test(start_paused = true)]
async fn the_clip_plays_out_at_the_pace_of_its_pcrs() {
    let clip = clip();
    let pieces = play(Paced::new(Chunks::of(&clip, 7 * 188))).await;
    let played: Vec<u8> = pieces
        .iter()
        .flat_map(|(_, piece)| piece.to_vec())
        .collect();
    assert_eq!(played, clip, "the bytes go through untouched");

    let times = pcr_times(&pieces, 0);
    assert!(times.len() > 10, "the clip carries PCRs throughout");
    let first = times[0].0;
    for (pcr, at) in times {
        let due = ticks(pcr - first);
        assert!(
            at >= due && at <= due + ms(1),
            "PCR {pcr} came at {at:?}, due at {due:?}"
        );
    }
}

#[tokio::test(start_paused = true)]
async fn any_chunking_paces_the_same() {
    let clip = clip();
    let packets: Vec<(usize, u64)> = clip
        .chunks(188)
        .enumerate()
        .filter_map(|(n, packet)| pcr_of(packet).map(|(_, pcr)| (n * 188, pcr)))
        .collect();
    let (first, last) = (packets[0].1, packets[packets.len() - 1].1);
    for size in [1, 100, 188, 1316, 64 << 10] {
        let pieces = play(Paced::new(Chunks::of(&clip, size))).await;
        let played: Vec<u8> = pieces
            .iter()
            .flat_map(|(_, piece)| piece.to_vec())
            .collect();
        assert_eq!(played, clip, "chunks of {size}");
        // When each byte came.
        let mut came = Vec::with_capacity(clip.len());
        for (at, piece) in &pieces {
            came.extend(std::iter::repeat_n(*at, piece.len()));
        }
        // No PCR's packet is whole before its PCR falls due.
        for &(start, pcr) in &packets {
            let due = ticks(pcr - first);
            assert!(came[start + 187] >= due, "chunks of {size}: PCR {pcr}");
        }
        let end = came[came.len() - 1];
        let due = ticks(last - first);
        assert!(end >= due && end <= due + ms(1), "chunks of {size}");
    }
}

#[tokio::test(start_paused = true)]
async fn m2ts_packets_pace_alike() {
    let ts = stream(&every([0, 40, 80, 120]));
    let mut m2ts = BytesMut::new();
    for packet in ts.chunks(188) {
        m2ts.extend_from_slice(&[0; 4]);
        m2ts.extend_from_slice(packet);
    }
    let m2ts = m2ts.freeze();
    let paced = Paced::new(Chunks::of(&m2ts, 1000)).packet_size(PacketSize::M2ts);
    let pieces = play(paced).await;
    let times: Vec<Duration> = pcr_times(&pieces, 4)
        .into_iter()
        .map(|(_, at)| at)
        .collect();
    assert_eq!(times, [ms(0), ms(40), ms(80), ms(120)]);
    assert_eq!(pieces.last().unwrap().0, ms(120));
}

#[tokio::test(start_paused = true)]
async fn discontinuities_start_a_new_timeline_where_the_last_left_off() {
    let hour = 3_600_000 * MS;
    let jumps = [
        // Flagged.
        vec![
            (256, 0, false),
            (256, 40 * MS, false),
            (256, 80 * MS, false),
            (256, hour, true),
            (256, hour + 40 * MS, false),
        ],
        // A leap forward, unflagged.
        vec![
            (256, hour, false),
            (256, hour + 40 * MS, false),
            (256, hour + 80 * MS, false),
            (256, 2 * hour, false),
            (256, 2 * hour + 40 * MS, false),
        ],
        // A step back.
        vec![
            (256, hour, false),
            (256, hour + 40 * MS, false),
            (256, hour + 80 * MS, false),
            (256, 0, false),
            (256, 40 * MS, false),
        ],
    ];
    for pcrs in jumps {
        let ts = stream(&pcrs);
        let pieces = play(Paced::new(Chunks::of(&ts, 4 * 188))).await;
        let times: Vec<Duration> = pcr_times(&pieces, 0)
            .into_iter()
            .map(|(_, at)| at)
            .collect();
        assert_eq!(times, [ms(0), ms(40), ms(80), ms(80), ms(120)]);
    }
}

#[tokio::test(start_paused = true)]
async fn the_pcr_wraps_at_33_bits() {
    let ts = stream(&[
        (256, WRAP - 80 * MS, false),
        (256, WRAP - 40 * MS, false),
        (256, 0, false),
        (256, 40 * MS, false),
    ]);
    let pieces = play(Paced::new(Chunks::of(&ts, 4 * 188))).await;
    let times: Vec<Duration> = pcr_times(&pieces, 0)
        .into_iter()
        .map(|(_, at)| at)
        .collect();
    assert_eq!(times, [ms(0), ms(40), ms(80), ms(120)]);
}

#[tokio::test(start_paused = true)]
async fn a_stream_behind_its_clock_catches_up_within_a_second_and_no_further() {
    let ts = stream(&every((0..10).map(|n| n * 40)));
    for (pause, want) in [
        // Half a second behind: what fell due meanwhile goes at once.
        (500, [0, 40, 80, 120, 620, 620, 620, 620, 620, 620]),
        // Three seconds behind: the clock is taken up from there.
        (
            3_000,
            [0, 40, 80, 120, 3_120, 3_160, 3_200, 3_240, 3_280, 3_320],
        ),
    ] {
        let mut paced = Paced::new(Chunks::of(&ts, 4 * 188));
        let start = Instant::now();
        let mut times = Vec::new();
        while let Some(_piece) = paced.read().await.unwrap() {
            times.push(start.elapsed());
            if times.len() == 4 {
                tokio::time::sleep(ms(pause)).await;
            }
        }
        assert_eq!(times, want.map(ms), "{pause} ms behind");
    }
}

#[tokio::test(start_paused = true)]
async fn streams_without_pcrs_go_as_fast_as_they_are_read() {
    let mut ts = BytesMut::new();
    for _ in 0..100 {
        let mut null = [0xFF; 188];
        null[..4].copy_from_slice(&[0x47, 0x1F, 0xFF, 0x10]);
        ts.extend_from_slice(&null);
    }
    let ts = ts.freeze();
    let pieces = play(Paced::new(Chunks::of(&ts, 1316))).await;
    assert_eq!(pieces.len(), ts.len().div_ceil(1316));
    assert!(pieces.iter().all(|(at, _)| at.is_zero()));
}

#[tokio::test(start_paused = true)]
async fn the_pace_follows_another_pid_once_its_own_stops() {
    // PID 256 carries PCRs for 200 ms, then PID 257 carries the same clock.
    let mut pcrs = every((0..=5).map(|n| n * 40));
    pcrs.extend((6..=20).map(|n| (257, n * 40 * MS, false)));
    let ts = stream(&pcrs);
    let pieces = play(Paced::new(Chunks::of(&ts, 4 * 188))).await;
    let times: Vec<(u64, Duration)> = pcr_times(&pieces, 0)
        .into_iter()
        .map(|(pcr, at)| (pcr / MS, at))
        .collect();
    // PID 257's first nine PCRs go at once, after 256's last; its tenth
    // takes the pace over, on the same clock.
    let mut want: Vec<(u64, Duration)> = (0..=5).map(|n| (n * 40, ms(n * 40))).collect();
    want.extend((6..=14).map(|n| (n * 40, ms(200))));
    want.extend((15..=20).map(|n| (n * 40, ms(n * 40))));
    assert_eq!(times, want);
}
