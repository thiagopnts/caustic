//! Tracing exposes parser metadata without recording stream contents.

#![cfg(all(feature = "lumen", feature = "tracing"))]

mod common;

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use cleave::framing::{AdtsParser, Av1Parser, H264Parser, H265Parser};
use common::*;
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
fn parser_spans_record_metadata_without_payloads() {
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
        assert_eq!(
            parse(H264Parser::new(), &fixture("h264_5994.h264")).len(),
            12
        );
        assert_eq!(
            parse(H265Parser::new(), &fixture("hevc_2997.h265")).len(),
            12
        );
        assert_eq!(parse(Av1Parser::new(), &fixture("av1_25.obu")).len(), 6);
        assert_eq!(
            parse(AdtsParser::new(), &fixture("aac_44100.adts")).len(),
            23
        );
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in ["parse", "h264_sps", "hevc_sps", "av1_sequence_header"] {
        assert!(output.contains(name), "missing span {name}");
    }
    for codec in ["H264", "H265", "Av1", "Aac"] {
        let quoted = format!("codec=\"{codec}\"");
        assert!(output.contains(&quoted) || output.contains(&format!("codec={codec}")));
    }
    assert!(output.contains("bytes=18932"), "chunk sizes are recorded");
    for field in ["data=", "payload=", "nal=", "chunk="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
