//! Tracing exposes stage metadata without recording media contents.

#![cfg(feature = "tracing")]

mod common;

use std::io::{self, Write};
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use bytes::Bytes;
use common::*;
use lumen::codec::NalUnits;
use lumen::stage::{Emit, Inline, Source, Stage, drive};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackTable};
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

struct Once(Option<u32>);

impl Source for Once {
    type Item = u32;

    fn next(&mut self) -> impl Future<Output = Option<u32>> + Send {
        std::future::ready(self.0.take())
    }
}

struct Pass;

impl Stage for Pass {
    type In = u32;
    type Out = u32;

    fn push(&mut self, input: u32, out: &mut impl Emit<u32>) {
        out.emit(input);
    }
}

impl Inline for Pass {}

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
        let units = NalUnits::new(vec![Bytes::from_static(b"private picture")]);
        assert_eq!(units.length_prefixed().len(), 19);

        let mut table = TrackTable::default();
        let mut events = Vec::new();
        table.apply(vec![h264_track(VIDEO)], &mut events);
        events.push(TrackEvent::frame(VIDEO, picture(0, &[IDR])));
        let mut rebase = Rebase::new(RebaseConfig::default());
        for event in events {
            rebase.push(event, &mut Vec::new());
        }

        let mut driven = pin!(drive(Once(Some(7)), Pass, Vec::new()));
        let mut context = Context::from_waker(Waker::noop());
        assert!(
            matches!(driven.as_mut().poll(&mut context), Poll::Ready(out) if out == [7])
        );
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in ["length_prefix", "apply", "offset", "drive"] {
        assert!(output.contains(name), "missing span {name}");
    }
    assert!(output.contains("units=1"));
    assert!(output.contains("tracks=1"));
    assert!(output.contains("track=256"));
    assert!(!output.contains("private picture"));
    for field in ["payload=", "frame=", "event=", "source=", "info="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
