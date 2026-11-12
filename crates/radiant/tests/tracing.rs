//! Tracing exposes broadcast metadata without recording media contents.

#![cfg(feature = "tracing")]

mod common;

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use common::*;
use lumen::codec::{H264, NalUnits};
use lumen::frame::Frame;
use radiant::{Config, Lag, broadcast};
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

    tracing::subscriber::with_default(subscriber, || {
        let (mut writer, reader) = broadcast(Config::default());
        let video = writer.create_track::<H264>(h264_track(VIDEO)).unwrap();
        let mut track = reader.track::<H264>(VIDEO, Lag::Live).unwrap();
        let secret = NalUnits::new(vec![Bytes::from_static(b"private picture")]);
        writer.write(&video, Frame::new(at(0), secret).key());
        let delivery = now(track.next()).flatten().unwrap();
        assert_eq!(delivery.frame.payload.units().len(), 1);
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in ["announce", "write", "next"] {
        assert!(output.contains(name), "missing span {name}");
    }
    assert!(output.contains("track=256"));
    assert!(output.contains("codec=\"H264\"") || output.contains("codec=H264"));
    assert!(!output.contains("private picture"));
    for field in ["payload=", "frame=", "info=", "entry="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
