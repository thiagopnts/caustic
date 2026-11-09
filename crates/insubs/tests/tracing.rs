//! Instrumentation records decoding metadata without caption contents.

#![cfg(feature = "tracing")]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};

use insubs::teletext::{TeletextDecoder, parse_teletext_descriptor};
use insubs::{
    CaptionFrame, Cea608Decoder, Cea708Decoder, extract_captions, extract_captions_hevc,
    nal_units, parse_dtvcc_packet,
};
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
fn hot_path_spans_exclude_caption_text_and_payloads() {
    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = output.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .with_span_events(FmtSpan::NEW)
        .with_writer(move || Capture(writer.clone()))
        .finish();
    let marker = "PRIVATE CAPTION";

    tracing::subscriber::with_default(subscriber, || {
        let mut cea608 = Cea608Decoder::new();
        let mut cea708 = Cea708Decoder::new();
        for (stream, hevc) in [
            (
                include_bytes!("../testdata/h264_708_multiwindow.h264").as_slice(),
                false,
            ),
            (
                include_bytes!("../testdata/h265_caption_sei.h265").as_slice(),
                true,
            ),
        ] {
            let mut pairs = 0;
            for nal in nal_units(stream) {
                let captions = if hevc {
                    extract_captions_hevc(nal)
                } else {
                    extract_captions(nal)
                };
                if let Some(captions) = captions {
                    for pair in captions.cc608_pairs {
                        cea608.decode(pair.data[0], pair.data[1]);
                        pairs += 1;
                    }
                    for pair in captions.dtvcc {
                        cea708.add_pair(pair);
                        pairs += 1;
                    }
                }
            }
            assert!(pairs > 0);
        }
        let _ = cea608.styled_regions();
        let _ = cea708.styled_regions();
        assert_eq!(parse_dtvcc_packet(&[0, 0x21, b'A']).len(), 1);

        let entries = parse_teletext_descriptor(&[b'e', b'n', b'g', 0x11, 0]);
        let mut teletext = TeletextDecoder::from_descriptor(&entries);
        let mut header = [0x20; 42];
        header[..10].copy_from_slice(&[
            0x02, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15, 0x15,
        ]);
        let mut pes = vec![0x10, 0x03, 0x2C, 0, 0xE4];
        pes.extend(header.map(u8::reverse_bits));
        assert!(teletext.decode_pes(&pes, 90_000).is_empty());

        let mut row = [0x20; 42];
        row[..2].copy_from_slice(&[0xC7, 0x15]);
        for (byte, character) in row[2..].iter_mut().zip(marker.bytes()) {
            *byte = if character.count_ones().is_multiple_of(2) {
                character | 0x80
            } else {
                character
            };
        }
        assert!(teletext.decode_packet(&row).is_empty());
        let page = teletext.flush().unwrap();
        assert_eq!(page.text(), marker);
        let frame = CaptionFrame {
            channel: 1,
            regions: page.styled_regions(),
            ..Default::default()
        };
        assert_eq!(frame.plain_text(), marker);
        assert_eq!(
            CaptionFrame::deserialize(&frame.serialize()).unwrap(),
            frame
        );
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in [
        "next_nal",
        "extract_captions",
        "extract_captions_hevc",
        "parse_sei_payloads",
        "remove_epb",
        "cea608_decode",
        "cea608_styled_regions",
        "cea708_add_pair",
        "cea708_process_block",
        "cea708_styled_regions",
        "parse_dtvcc_packet",
        "drain_packet",
        "parse_teletext_descriptor",
        "teletext_decode_pes",
        "teletext_decode_packet",
        "teletext_data_unit",
        "teletext_flush",
        "teletext_text",
        "teletext_render_regions",
        "serialize",
        "deserialize",
    ] {
        assert!(output.contains(name), "missing span {name}");
    }
    assert!(output.contains("channel=1"));
    assert!(output.contains("bytes=42"));
    assert!(output.contains("pts=90000"));
    assert!(!output.contains(marker));
    assert!(!output.contains(&format!("{:?}", marker.as_bytes())));
    for field in [
        "self=", "data=", "payload=", "text=", "cc1=", "cc2=", "nal=",
    ] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
