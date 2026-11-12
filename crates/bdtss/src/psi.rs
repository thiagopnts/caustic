//! Program Specific Information: the Program Association Table (PAT) and
//! Program Map Table (PMT).

use bytes::Bytes;

use crate::{ParseError, crc};

/// PID carrying the Program Association Table (always 0).
pub const PID_PAT: u16 = 0x0000;

pub(crate) const TABLE_ID_PAT: u8 = 0x00;
pub(crate) const TABLE_ID_PMT: u8 = 0x02;

/// The longest `section_length` a PAT or PMT may declare.
const MAX_SECTION_LENGTH: usize = 1021;

/// The `stream_type` of an elementary stream in a PMT (ISO/IEC 13818-1
/// Table 2-34, plus common ATSC/private registrations).
///
/// Unknown values are preserved as [`StreamType::Other`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum StreamType {
    /// MPEG-1 video (0x01).
    Mpeg1Video,
    /// MPEG-2 video (0x02).
    Mpeg2Video,
    /// MPEG-1 audio (0x03).
    Mpeg1Audio,
    /// MPEG-2 audio (0x04).
    Mpeg2Audio,
    /// PES-carried private data (0x06) — DVB subtitles and teletext ride here,
    /// identified by the elementary-stream descriptors.
    PesPrivateData,
    /// AAC audio in ADTS (0x0F).
    AdtsAac,
    /// AAC audio in LATM (0x11).
    LatmAac,
    /// H.264 / AVC video (0x1B).
    H264,
    /// H.265 / HEVC video (0x24).
    Hevc,
    /// AC-3 audio, ATSC registration (0x81).
    Ac3,
    /// SCTE-35 splice information (0x86).
    Scte35,
    /// E-AC-3 audio, ATSC registration (0x87).
    Eac3,
    /// Any other / unrecognized stream type.
    Other(u8),
}

impl StreamType {
    /// The raw `stream_type` byte.
    pub const fn raw(self) -> u8 {
        match self {
            Self::Mpeg1Video => 0x01,
            Self::Mpeg2Video => 0x02,
            Self::Mpeg1Audio => 0x03,
            Self::Mpeg2Audio => 0x04,
            Self::PesPrivateData => 0x06,
            Self::AdtsAac => 0x0F,
            Self::LatmAac => 0x11,
            Self::H264 => 0x1B,
            Self::Hevc => 0x24,
            Self::Ac3 => 0x81,
            Self::Scte35 => 0x86,
            Self::Eac3 => 0x87,
            Self::Other(v) => v,
        }
    }
}

impl From<u8> for StreamType {
    fn from(v: u8) -> Self {
        match v {
            0x01 => Self::Mpeg1Video,
            0x02 => Self::Mpeg2Video,
            0x03 => Self::Mpeg1Audio,
            0x04 => Self::Mpeg2Audio,
            0x06 => Self::PesPrivateData,
            0x0F => Self::AdtsAac,
            0x11 => Self::LatmAac,
            0x1B => Self::H264,
            0x24 => Self::Hevc,
            0x81 => Self::Ac3,
            0x86 => Self::Scte35,
            0x87 => Self::Eac3,
            other => Self::Other(other),
        }
    }
}

impl From<StreamType> for u8 {
    fn from(s: StreamType) -> u8 {
        s.raw()
    }
}

/// A parsed Program Association Table: which PID carries each program's PMT.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pat {
    /// `transport_stream_id` identifying this transport stream.
    pub transport_stream_id: u16,
    /// Table `version_number` (5 bits).
    pub version: u8,
    /// `current_next_indicator`: whether this table is currently applicable.
    pub current_next_indicator: bool,
    /// The program → PMT-PID mappings (the network PID, program 0, is omitted).
    pub programs: Vec<PatProgram>,
}

/// One PAT entry mapping a program number to the PID carrying its PMT.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PatProgram {
    /// The program number.
    pub program_number: u16,
    /// The PID on which this program's PMT is carried.
    pub pmt_pid: u16,
}

/// A parsed Program Map Table: the elementary streams of one program.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Pmt {
    /// The program number this table describes.
    pub program_number: u16,
    /// PID carrying the Program Clock Reference for this program.
    pub pcr_pid: u16,
    /// Table `version_number` (5 bits).
    pub version: u8,
    /// `current_next_indicator`: whether this table is currently applicable.
    pub current_next_indicator: bool,
    /// Raw program-level descriptor bytes (`tag, length, data…` triplets).
    pub program_info: Bytes,
    /// The elementary streams of this program.
    pub elementary_streams: Vec<ElementaryStream>,
}

/// One elementary stream entry in a PMT.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ElementaryStream {
    /// The stream type (codec / payload).
    pub stream_type: StreamType,
    /// The PID carrying this elementary stream.
    pub pid: u16,
    /// Raw elementary-stream descriptor bytes (`tag, length, data…` triplets).
    /// DVB subtitle (0x59), teletext (0x56), language (0x0A) and registration
    /// descriptors live here.
    pub descriptors: Bytes,
}

impl Pat {
    /// The table as one PSI section, CRC included, as
    /// [`parse_pat_section`] reads it; `None` when it does not fit in one.
    pub fn to_section(&self) -> Option<Vec<u8>> {
        let mut body = Vec::with_capacity(4 * self.programs.len());
        for program in &self.programs {
            body.extend_from_slice(&program.program_number.to_be_bytes());
            body.extend_from_slice(&pid_field(0xE000, program.pmt_pid));
        }
        long_section(
            TABLE_ID_PAT,
            self.transport_stream_id,
            (self.version, self.current_next_indicator),
            &body,
        )
    }
}

impl Pmt {
    /// The table as one PSI section, CRC included, as
    /// [`parse_pmt_section`] reads it; `None` when it does not fit in one.
    pub fn to_section(&self) -> Option<Vec<u8>> {
        let mut body = Vec::with_capacity(
            4 + self.program_info.len()
                + self
                    .elementary_streams
                    .iter()
                    .map(|es| 5 + es.descriptors.len())
                    .sum::<usize>(),
        );
        body.extend_from_slice(&pid_field(0xE000, self.pcr_pid));
        body.extend_from_slice(&length_field(self.program_info.len())?);
        body.extend_from_slice(&self.program_info);
        for es in &self.elementary_streams {
            body.push(es.stream_type.raw());
            body.extend_from_slice(&pid_field(0xE000, es.pid));
            body.extend_from_slice(&length_field(es.descriptors.len())?);
            body.extend_from_slice(&es.descriptors);
        }
        long_section(
            TABLE_ID_PMT,
            self.program_number,
            (self.version, self.current_next_indicator),
            &body,
        )
    }
}

/// A section with the long syntax: its header, `body`, and the CRC.
fn long_section(
    table_id: u8,
    id: u16,
    (version, current): (u8, bool),
    body: &[u8],
) -> Option<Vec<u8>> {
    let section_length = 5 + body.len() + 4;
    if section_length > MAX_SECTION_LENGTH {
        return None;
    }
    let mut section = Vec::with_capacity(3 + section_length);
    section.push(table_id);
    // section_syntax_indicator, '0', and two reserved bits.
    section.extend_from_slice(&(0xB000 | section_length as u16).to_be_bytes());
    section.extend_from_slice(&id.to_be_bytes());
    section.push(0xC0 | ((version & 0x1F) << 1) | u8::from(current));
    section.extend_from_slice(&[0, 0]); // section_number, last_section_number
    section.extend_from_slice(body);
    let crc = crc::compute(&section);
    section.extend_from_slice(&crc.to_be_bytes());
    Some(section)
}

/// A 13-bit PID under `reserved` bits.
fn pid_field(reserved: u16, pid: u16) -> [u8; 2] {
    (reserved | (pid & 0x1FFF)).to_be_bytes()
}

/// A 10-bit descriptor loop length under reserved bits; `None` past 1023.
fn length_field(length: usize) -> Option<[u8; 2]> {
    (length < 1 << 10).then(|| (0xF000 | length as u16).to_be_bytes())
}

/// Parses a complete PAT section (table_id `0x00`), including CRC verification.
///
/// `data` is one section: from `table_id` through the trailing CRC-32.
/// Never panics.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = data.len()))
)]
pub fn parse_pat_section(data: Bytes) -> Result<Pat, ParseError> {
    if !crc::is_valid(&data) {
        return Err(ParseError::CrcMismatch { table: "PAT" });
    }
    if data.len() < 12 {
        return Err(ParseError::SectionTooShort { table: "PAT" });
    }

    let section_length = (usize::from(data[1] & 0x0F) << 8) | usize::from(data[2]);
    let transport_stream_id = (u16::from(data[3]) << 8) | u16::from(data[4]);
    let version = (data[5] >> 1) & 0x1F;
    let current_next_indicator = data[5] & 0x01 != 0;

    // Entries run from byte 8 up to 4 bytes before the section end (the CRC),
    // clamped to the buffer. `saturating_sub` guards a malformed short length.
    let entry_end = (3 + section_length).saturating_sub(4).min(data.len() - 4);

    let mut programs = Vec::new();
    let mut i = 8;
    while i + 4 <= entry_end {
        let program_number = (u16::from(data[i]) << 8) | u16::from(data[i + 1]);
        let pmt_pid = (u16::from(data[i + 2] & 0x1F) << 8) | u16::from(data[i + 3]);
        // program_number 0 is the network PID (NIT), not a program.
        if program_number != 0 {
            programs.push(PatProgram {
                program_number,
                pmt_pid,
            });
        }
        i += 4;
    }

    Ok(Pat {
        transport_stream_id,
        version,
        current_next_indicator,
        programs,
    })
}

/// Parses a complete PMT section (table_id `0x02`), including CRC verification.
///
/// `data` is one section: from `table_id` through the trailing CRC-32.
/// Never panics.
#[cfg_attr(
    feature = "tracing",
    tracing::instrument(level = "trace", skip_all, fields(bytes = data.len()))
)]
pub fn parse_pmt_section(data: Bytes) -> Result<Pmt, ParseError> {
    if !crc::is_valid(&data) {
        return Err(ParseError::CrcMismatch { table: "PMT" });
    }
    if data.len() < 16 {
        return Err(ParseError::SectionTooShort { table: "PMT" });
    }

    let section_length = (usize::from(data[1] & 0x0F) << 8) | usize::from(data[2]);
    let program_number = (u16::from(data[3]) << 8) | u16::from(data[4]);
    let version = (data[5] >> 1) & 0x1F;
    let current_next_indicator = data[5] & 0x01 != 0;
    let pcr_pid = (u16::from(data[8] & 0x1F) << 8) | u16::from(data[9]);
    let program_info_length = (usize::from(data[10] & 0x0F) << 8) | usize::from(data[11]);

    // The section ends at 3 + section_length; for a CRC-valid section that
    // equals data.len(). Clamp so a hand-crafted buffer can't slice OOB.
    let section_end = (3 + section_length).min(data.len());
    let es_limit = section_end.saturating_sub(4); // exclude the trailing CRC

    // Program-level descriptors occupy [12 .. 12 + program_info_length).
    let pi_end = (12 + program_info_length).min(es_limit).max(12);
    let program_info = data.slice(12.min(data.len())..pi_end);

    let mut elementary_streams = Vec::new();
    let mut offset = 12 + program_info_length;
    while offset + 5 <= es_limit {
        let stream_type = StreamType::from(data[offset]);
        let pid = (u16::from(data[offset + 1] & 0x1F) << 8) | u16::from(data[offset + 2]);
        let es_info_length =
            (usize::from(data[offset + 3] & 0x0F) << 8) | usize::from(data[offset + 4]);

        // Descriptor lengths from malformed input must not exceed the section.
        let desc_start = offset + 5;
        let desc_end = (desc_start + es_info_length).min(es_limit);
        let descriptors = data.slice(desc_start..desc_end);

        elementary_streams.push(ElementaryStream {
            stream_type,
            pid,
            descriptors,
        });
        offset = desc_end;
    }

    Ok(Pmt {
        program_number,
        pcr_pid,
        version,
        current_next_indicator,
        program_info,
        elementary_streams,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid PAT section with CRC.
    pub(crate) fn build_pat(ts_id: u16, programs: &[(u16, u16)]) -> Bytes {
        let section_length = 5 + programs.len() * 4 + 4; // hdr-after-len + entries + CRC
        let mut data = vec![0u8; 3 + section_length];
        data[0] = TABLE_ID_PAT;
        data[1] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
        data[2] = section_length as u8;
        data[3] = (ts_id >> 8) as u8;
        data[4] = ts_id as u8;
        data[5] = 0xC1; // reserved + version 0 + current_next 1
        let mut off = 8;
        for &(num, pid) in programs {
            data[off] = (num >> 8) as u8;
            data[off + 1] = num as u8;
            data[off + 2] = 0xE0 | ((pid >> 8) as u8 & 0x1F);
            data[off + 3] = pid as u8;
            off += 4;
        }
        let crc = crc::compute(&data[..off]);
        data[off..off + 4].copy_from_slice(&crc.to_be_bytes());
        Bytes::from(data)
    }

    /// Builds a valid PMT section with CRC.
    pub(crate) fn build_pmt(
        program_num: u16,
        pcr_pid: u16,
        streams: &[(u8, u16)],
    ) -> Bytes {
        let section_length = 9 + streams.len() * 5 + 4;
        let mut data = vec![0u8; 3 + section_length];
        data[0] = TABLE_ID_PMT;
        data[1] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
        data[2] = section_length as u8;
        data[3] = (program_num >> 8) as u8;
        data[4] = program_num as u8;
        data[5] = 0xC1;
        data[8] = 0xE0 | ((pcr_pid >> 8) as u8 & 0x1F);
        data[9] = pcr_pid as u8;
        data[10] = 0xF0; // program_info_length = 0
        data[11] = 0x00;
        let mut off = 12;
        for &(stream_type, pid) in streams {
            data[off] = stream_type;
            data[off + 1] = 0xE0 | ((pid >> 8) as u8 & 0x1F);
            data[off + 2] = pid as u8;
            data[off + 3] = 0xF0; // ES_info_length = 0
            data[off + 4] = 0x00;
            off += 5;
        }
        let crc = crc::compute(&data[..off]);
        data[off..off + 4].copy_from_slice(&crc.to_be_bytes());
        Bytes::from(data)
    }

    #[test]
    fn pat_one_program() {
        let pat = parse_pat_section(build_pat(1, &[(1, 0x1000)])).unwrap();
        assert_eq!(pat.transport_stream_id, 1);
        assert_eq!(pat.programs.len(), 1);
        assert_eq!(pat.programs[0].program_number, 1);
        assert_eq!(pat.programs[0].pmt_pid, 0x1000);
        assert_eq!(pat.version, 0);
        assert!(pat.current_next_indicator);
    }

    #[test]
    fn pat_two_programs() {
        let pat = parse_pat_section(build_pat(1, &[(1, 0x100), (2, 0x200)])).unwrap();
        assert_eq!(pat.programs.len(), 2);
    }

    #[test]
    fn pat_skips_nit() {
        let pat = parse_pat_section(build_pat(1, &[(0, 0x10), (1, 0x100)])).unwrap();
        assert_eq!(pat.programs.len(), 1);
        assert_eq!(pat.programs[0].program_number, 1);
    }

    #[test]
    fn pat_bad_crc() {
        let mut data = build_pat(1, &[(1, 0x100)]).to_vec();
        *data.last_mut().unwrap() ^= 0xFF;
        assert!(matches!(
            parse_pat_section(Bytes::from(data)),
            Err(ParseError::CrcMismatch { table: "PAT" })
        ));
    }

    #[test]
    fn pmt_h264_aac() {
        let pmt =
            parse_pmt_section(build_pmt(1, 481, &[(0x1B, 481), (0x0F, 494)])).unwrap();
        assert_eq!(pmt.program_number, 1);
        assert_eq!(pmt.pcr_pid, 481);
        assert_eq!(pmt.elementary_streams.len(), 2);
        assert_eq!(pmt.elementary_streams[0].stream_type, StreamType::H264);
        assert_eq!(pmt.elementary_streams[0].pid, 481);
        assert_eq!(pmt.elementary_streams[1].stream_type, StreamType::AdtsAac);
        assert_eq!(pmt.elementary_streams[1].pid, 494);
    }

    #[test]
    fn pmt_bad_crc() {
        let mut data = build_pmt(1, 481, &[(0x1B, 481)]).to_vec();
        *data.last_mut().unwrap() ^= 0xFF;
        assert!(matches!(
            parse_pmt_section(Bytes::from(data)),
            Err(ParseError::CrcMismatch { table: "PMT" })
        ));
    }

    #[test]
    fn stream_type_round_trips() {
        for v in [0x01u8, 0x02, 0x06, 0x0F, 0x1B, 0x24, 0x81, 0x86, 0x87, 0xAB] {
            assert_eq!(StreamType::from(v).raw(), v);
        }
        assert_eq!(StreamType::from(0x1B), StreamType::H264);
        assert_eq!(StreamType::from(0xAB), StreamType::Other(0xAB));
    }

    #[test]
    fn pmt_exposes_es_descriptors() {
        // Build a PMT with one stream carrying a 3-byte descriptor.
        let desc = [0x59u8, 0x01, 0xAB]; // subtitling_descriptor stub
        let es_info_len = desc.len();
        let section_length = 9 + (5 + es_info_len) + 4;
        let mut data = vec![0u8; 3 + section_length];
        data[0] = TABLE_ID_PMT;
        data[1] = 0xB0 | ((section_length >> 8) as u8 & 0x0F);
        data[2] = section_length as u8;
        data[3] = 0x00;
        data[4] = 0x01;
        data[5] = 0xC1;
        data[8] = 0xE0 | 0x01;
        data[9] = 0x00;
        data[10] = 0xF0;
        data[11] = 0x00;
        data[12] = 0x06; // PES private data
        data[13] = 0xE0 | 0x01;
        data[14] = 0x23;
        data[15] = 0xF0 | ((es_info_len >> 8) as u8 & 0x0F);
        data[16] = es_info_len as u8;
        data[17..17 + desc.len()].copy_from_slice(&desc);
        let off = 17 + desc.len();
        let crc = crc::compute(&data[..off]);
        data[off..off + 4].copy_from_slice(&crc.to_be_bytes());

        let pmt = parse_pmt_section(Bytes::from(data)).unwrap();
        assert_eq!(pmt.elementary_streams.len(), 1);
        let es = &pmt.elementary_streams[0];
        assert_eq!(es.stream_type, StreamType::PesPrivateData);
        assert_eq!(es.pid, 0x123);
        assert_eq!(&es.descriptors[..], &desc);
    }

    #[test]
    fn tables_encode_to_the_sections_they_parse_from() {
        let pat = Pat {
            transport_stream_id: 7,
            version: 3,
            current_next_indicator: true,
            programs: vec![
                PatProgram {
                    program_number: 1,
                    pmt_pid: 0x1000,
                },
                PatProgram {
                    program_number: 2,
                    pmt_pid: 0x1001,
                },
            ],
        };
        let section = pat.to_section().unwrap();
        assert_eq!(parse_pat_section(Bytes::from(section)).unwrap(), pat);
        assert_eq!(
            Pat {
                version: 0,
                transport_stream_id: 1,
                programs: vec![PatProgram {
                    program_number: 1,
                    pmt_pid: 0x1000
                }],
                ..pat
            }
            .to_section()
            .unwrap(),
            build_pat(1, &[(1, 0x1000)])
        );

        let pmt = Pmt {
            program_number: 1,
            pcr_pid: 0x100,
            version: 31,
            current_next_indicator: true,
            program_info: Bytes::from_static(&[0x05, 0x04, b'C', b'U', b'E', b'I']),
            elementary_streams: vec![
                ElementaryStream {
                    stream_type: StreamType::H264,
                    pid: 0x100,
                    descriptors: Bytes::new(),
                },
                ElementaryStream {
                    stream_type: StreamType::AdtsAac,
                    pid: 0x101,
                    descriptors: Bytes::from_static(&[0x0A, 0x04, b'e', b'n', b'g', 0]),
                },
            ],
        };
        let section = pmt.to_section().unwrap();
        assert_eq!(parse_pmt_section(Bytes::from(section)).unwrap(), pmt);
        let plain = Pmt {
            version: 0,
            program_info: Bytes::new(),
            elementary_streams: vec![
                ElementaryStream {
                    stream_type: StreamType::H264,
                    pid: 481,
                    descriptors: Bytes::new(),
                },
                ElementaryStream {
                    stream_type: StreamType::AdtsAac,
                    pid: 494,
                    descriptors: Bytes::new(),
                },
            ],
            pcr_pid: 481,
            ..pmt
        };
        assert_eq!(
            plain.to_section().unwrap(),
            build_pmt(1, 481, &[(0x1B, 481), (0x0F, 494)])
        );
    }

    #[test]
    fn tables_too_long_for_a_section_do_not_encode() {
        let stream = ElementaryStream {
            stream_type: StreamType::PesPrivateData,
            pid: 0x200,
            descriptors: Bytes::from(vec![0u8; 250]),
        };
        let pmt = Pmt {
            program_number: 1,
            pcr_pid: 0x1FFF,
            version: 0,
            current_next_indicator: true,
            program_info: Bytes::new(),
            elementary_streams: vec![stream; 4],
        };
        assert_eq!(pmt.to_section(), None);
        let pmt = Pmt {
            elementary_streams: pmt.elementary_streams[..3].to_vec(),
            ..pmt
        };
        assert!(pmt.to_section().is_some());
    }

    #[test]
    fn pmt_malformed_es_info_length_does_not_panic() {
        // A valid 2-stream PMT, but corrupt the first ES_info_length to a huge
        // value. Parsing must not panic and must clamp the descriptor slice.
        let mut data = build_pmt(1, 481, &[(0x1B, 481), (0x0F, 494)]).to_vec();
        // First ES entry begins at offset 12; ES_info_length is bytes [15..16].
        data[15] = 0x0F;
        data[16] = 0xFF;
        // CRC is now wrong, but parse_pmt_section checks CRC first and would
        // reject — recompute over the (now malformed-length) body to exercise
        // the loop bound instead of the CRC guard.
        let body_len = data.len() - 4;
        let crc = crc::compute(&data[..body_len]);
        data[body_len..].copy_from_slice(&crc.to_be_bytes());
        let pmt = parse_pmt_section(Bytes::from(data)).unwrap();
        // Must not panic; the oversized first entry swallows the rest.
        assert!(!pmt.elementary_streams.is_empty());
    }
}
