//! Tracing records section sizes and command types, never section contents.

#![cfg(feature = "tracing")]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use beacon::{SpliceCommand, SpliceInfoSection, SpliceTime};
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
fn spans_record_metadata_without_payloads() {
    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = output.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .with_span_events(FmtSpan::NEW)
        .with_writer(move || Capture(writer.clone()))
        .finish();

    tracing::subscriber::with_default(subscriber, || {
        let section = SpliceInfoSection {
            command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
            ..Default::default()
        };
        let mut bytes = section.encode().unwrap();
        beacon::retime(&mut bytes, -90_000).unwrap();
        SpliceInfoSection::decode(&bytes).unwrap();
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for span in ["scte35_encode", "scte35_retime", "scte35_decode"] {
        assert!(output.contains(span), "missing span {span}: {output}");
    }
    assert!(output.contains("command=6"), "{output}");
    assert!(output.contains("bytes=25"), "{output}");
    assert!(output.contains("ticks=-90000"), "{output}");
    for field in ["data=", "section=", "payload="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
