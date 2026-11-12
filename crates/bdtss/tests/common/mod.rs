//! A small transport stream writer for building test streams, and fixtures.

#![allow(dead_code)]

use std::collections::HashMap;

use bdtss::Bytes;

pub const PACKET: usize = 188;
pub const VIDEO_ID: u8 = 0xE0;
pub const AUDIO_ID: u8 = 0xC0;
pub const PRIVATE_ID: u8 = 0xBD;

/// A fixture from `testdata/`, or from cleave's.
pub fn fixture(name: &str) -> Bytes {
    let local = format!("{}/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
    let cleave = format!("{}/../cleave/testdata/{name}", env!("CARGO_MANIFEST_DIR"));
    let data = std::fs::read(&local)
        .or_else(|_| std::fs::read(&cleave))
        .expect("read fixture");
    Bytes::from(data)
}

/// The MPEG-2 CRC-32, bit by bit.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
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

/// An elementary stream entry of a PMT.
#[derive(Clone, Copy)]
pub struct Es<'a> {
    pub stream_type: u8,
    pub pid: u16,
    pub descriptors: &'a [u8],
}

pub const fn es(stream_type: u8, pid: u16) -> Es<'static> {
    Es {
        stream_type,
        pid,
        descriptors: &[],
    }
}

/// A PSI section with the long syntax: header, `body`, and CRC.
fn long_section(table_id: u8, id: u16, version: u8, body: &[u8]) -> Vec<u8> {
    let section_length = 5 + body.len() + 4;
    let mut section = vec![
        table_id,
        0xB0 | (section_length >> 8) as u8,
        section_length as u8,
        (id >> 8) as u8,
        id as u8,
        0xC1 | (version << 1),
        0,
        0,
    ];
    section.extend_from_slice(body);
    let crc = crc32(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    section
}

pub fn pat_section(programs: &[(u16, u16)]) -> Vec<u8> {
    let mut body = Vec::new();
    for &(number, pmt_pid) in programs {
        body.extend_from_slice(&number.to_be_bytes());
        body.extend_from_slice(&(0xE000 | pmt_pid).to_be_bytes());
    }
    long_section(0x00, 1, 0, &body)
}

pub fn pmt_section(program: u16, pcr_pid: u16, version: u8, streams: &[Es]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&(0xE000 | pcr_pid).to_be_bytes());
    body.extend_from_slice(&[0xF0, 0x00]); // no program descriptors
    for stream in streams {
        body.push(stream.stream_type);
        body.extend_from_slice(&(0xE000 | stream.pid).to_be_bytes());
        body.extend_from_slice(&(0xF000 | stream.descriptors.len() as u16).to_be_bytes());
        body.extend_from_slice(stream.descriptors);
    }
    long_section(0x02, program, version, &body)
}

/// A registration descriptor.
pub fn registration(format: &[u8; 4]) -> Vec<u8> {
    [&[0x05, 4][..], format].concat()
}

/// An `ISO_639_language_descriptor` for one language.
pub fn language(code: &[u8; 3]) -> Vec<u8> {
    [&[0x0A, 4][..], code, &[0]].concat()
}

/// A 33-bit timestamp with its marker bits.
fn timestamp(prefix: u8, value: u64) -> [u8; 5] {
    [
        (prefix << 4) | (((value >> 29) & 0x0E) as u8) | 1,
        (value >> 22) as u8,
        (((value >> 14) & 0xFE) as u8) | 1,
        (value >> 7) as u8,
        (((value << 1) & 0xFE) as u8) | 1,
    ]
}

/// A PES packet. Video's length is left unbounded, as muxers do.
pub fn pes_packet(
    stream_id: u8,
    pts: Option<u64>,
    dts: Option<u64>,
    data: &[u8],
) -> Vec<u8> {
    let (flags, header) = match (pts, dts) {
        (Some(pts), Some(dts)) => (0xC0, [timestamp(3, pts), timestamp(1, dts)].concat()),
        (Some(pts), None) => (0x80, timestamp(2, pts).to_vec()),
        _ => (0x00, Vec::new()),
    };
    let mut pes = vec![0, 0, 1, stream_id, 0, 0, 0x80, flags, header.len() as u8];
    pes.extend_from_slice(&header);
    pes.extend_from_slice(data);
    let length = pes.len() - 6;
    if !(0xE0..=0xEF).contains(&stream_id) && length <= 0xFFFF {
        pes[4..6].copy_from_slice(&(length as u16).to_be_bytes());
    }
    pes
}

/// A transport stream under construction, with a continuity counter per
/// PID.
#[derive(Default)]
pub struct Ts {
    packets: Vec<[u8; PACKET]>,
    counters: HashMap<u16, u8>,
}

impl Ts {
    pub fn new() -> Self {
        Self::default()
    }

    /// One packet. A payload shorter than the packet is padded with
    /// adaptation field stuffing; `discontinuity` sets that flag.
    pub fn packet(&mut self, pid: u16, start: bool, discontinuity: bool, payload: &[u8]) {
        assert!(pid <= 0x1FFF, "PIDs are 13 bits");
        assert!(payload.len() <= if discontinuity { 182 } else { 184 });
        let counter = self.counters.entry(pid).or_insert(0);
        let cc = *counter;
        *counter = (cc + 1) & 0x0F;
        let mut packet = [0xFF; PACKET];
        packet[0] = 0x47;
        packet[1] = (u8::from(start) << 6) | (pid >> 8) as u8;
        packet[2] = pid as u8;
        if payload.len() == 184 {
            packet[3] = 0x10 | cc;
        } else {
            let adaptation = 183 - payload.len();
            packet[3] = 0x30 | cc;
            packet[4] = adaptation as u8;
            if adaptation > 0 {
                packet[5] = if discontinuity { 0x80 } else { 0x00 };
            }
        }
        packet[PACKET - payload.len()..].copy_from_slice(payload);
        self.packets.push(packet);
    }

    /// A section, after a zero pointer field, padded with stuffing bytes.
    pub fn section(&mut self, pid: u16, section: &[u8]) -> &mut Self {
        let payload = [&[0][..], section].concat();
        for (i, chunk) in payload.chunks(184).enumerate() {
            let mut padded = [0xFF; 184];
            padded[..chunk.len()].copy_from_slice(chunk);
            self.packet(pid, i == 0, false, &padded);
        }
        self
    }

    pub fn pat(&mut self, programs: &[(u16, u16)]) -> &mut Self {
        self.section(0, &pat_section(programs))
    }

    pub fn pmt(&mut self, pid: u16, program: u16, streams: &[Es]) -> &mut Self {
        self.section(pid, &pmt_section(program, streams[0].pid, 0, streams))
    }

    /// A PES packet split into packets.
    pub fn pes(
        &mut self,
        pid: u16,
        stream_id: u8,
        times: (Option<u64>, Option<u64>),
        data: &[u8],
    ) -> &mut Self {
        self.pes_with(pid, stream_id, times, data, false)
    }

    /// A PES packet whose first packet sets `discontinuity_indicator` when
    /// `discontinuity` is.
    pub fn pes_with(
        &mut self,
        pid: u16,
        stream_id: u8,
        (pts, dts): (Option<u64>, Option<u64>),
        data: &[u8],
        discontinuity: bool,
    ) -> &mut Self {
        let pes = pes_packet(stream_id, pts, dts, data);
        let first = pes.len().min(if discontinuity { 182 } else { 184 });
        self.packet(pid, true, discontinuity, &pes[..first]);
        for chunk in pes[first..].chunks(184) {
            self.packet(pid, false, false, chunk);
        }
        self
    }

    pub fn packets(&self) -> &[[u8; PACKET]] {
        &self.packets
    }

    pub fn packets_mut(&mut self) -> &mut Vec<[u8; PACKET]> {
        &mut self.packets
    }

    pub fn bytes(&self) -> Bytes {
        Bytes::from(self.packets.concat())
    }
}

/// NAL units as an Annex B stream.
pub fn annexb<N: AsRef<[u8]>>(units: &[N]) -> Vec<u8> {
    let mut stream = Vec::new();
    for unit in units {
        stream.extend_from_slice(&[0, 0, 0, 1]);
        stream.extend_from_slice(unit.as_ref());
    }
    stream
}

/// `data` cut into chunks of `size`, each a slice of it.
pub fn chunks(data: &Bytes, size: usize) -> impl Iterator<Item = Bytes> + '_ {
    (0..data.len())
        .step_by(size)
        .map(move |start| data.slice(start..(start + size).min(data.len())))
}
