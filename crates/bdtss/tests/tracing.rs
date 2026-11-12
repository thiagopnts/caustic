//! Tracing exposes parser metadata without recording stream contents.

#![cfg(feature = "tracing")]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use bdtss::{Demuxer, PacketSize, TS_PACKET_SIZE, detect_packet_size};
use tracing_subscriber::fmt::format::FmtSpan;

struct Capture(Arc<Mutex<Vec<u8>>>);

impl Write for Capture {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
fn hot_path_spans_record_metadata_without_payloads() {
    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = output.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .with_span_events(FmtSpan::NEW)
        .with_writer(move || Capture(writer.clone()))
        .finish();
    let payload = b"private media payload";
    let mut packet = [0u8; TS_PACKET_SIZE];
    packet[..10].copy_from_slice(&[
        0x47,
        0x41,
        0,
        0x10,
        0,
        0,
        1,
        0xBE,
        0,
        payload.len() as u8,
    ]);
    packet[10..10 + payload.len()].copy_from_slice(payload);

    tracing::subscriber::with_default(subscriber, || {
        let fixture = include_bytes!("../testdata/bbb_clip.ts");
        assert_eq!(detect_packet_size(&fixture[..8192]), Some(PacketSize::Ts));
        let units = Demuxer::new(fixture.as_slice())
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert!(units.iter().any(|unit| unit.pat().is_some()));
        assert!(units.iter().any(|unit| unit.pmt().is_some()));
        assert!(units.iter().any(|unit| unit.pes().is_some()));

        let units = Demuxer::new(packet.as_slice())
            .collect::<io::Result<Vec<_>>>()
            .unwrap();
        assert_eq!(units.len(), 1);
        assert_eq!(units[0].pes().unwrap().data.as_ref(), payload);
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in [
        "detect_packet_size",
        "demux_next",
        "demux_push",
        "parse_packet",
        "accumulate_packet",
        "process_packets",
        "concat_payloads",
        "parse_psi_sections",
        "parse_pat_section",
        "parse_pmt_section",
        "parse_pes",
        "crc32",
        "drain",
    ] {
        assert!(output.contains(name), "missing span {name}");
    }
    assert!(output.contains("pid=256"));
    assert!(output.contains("bytes=188"));
    assert!(output.contains("stride=188"));
    assert!(!output.contains(std::str::from_utf8(payload).unwrap()));
    assert!(!output.contains(&format!("{payload:?}")));
    for field in ["self=", "data=", "payload=", "buf=", "reader="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
