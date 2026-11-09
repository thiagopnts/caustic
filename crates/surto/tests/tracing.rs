//! Metadata-only tracing for the public sans-I/O API.

#![cfg(feature = "tracing")]

use surto::clock::Timestamp;
use surto::config::CongestionType;
use surto::conn::{ConnConfig, Connection};
use surto::crypto::Context;
use surto::packet::PacketEncryption;

fn file_connection(socket_id: u32, peer_socket_id: u32) -> Connection {
    Connection::new(ConnConfig {
        socket_id,
        peer_socket_id,
        send_buf_size: 64,
        fc: 8192,
        payload_size: 64,
        congestion: CongestionType::File,
        message_api: false,
        ..ConnConfig::default()
    })
}

#[test]
fn hot_path_spans_identify_connections_without_recording_payloads() {
    use std::io::{self, Write};
    use std::sync::{Arc, Mutex};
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

    let output = Arc::new(Mutex::new(Vec::new()));
    let writer = output.clone();
    let subscriber = tracing_subscriber::fmt()
        .without_time()
        .with_ansi(false)
        .with_max_level(tracing::Level::TRACE)
        .with_span_events(FmtSpan::NEW)
        .with_writer(move || Capture(writer.clone()))
        .finish();
    let payload = b"private application payload";

    tracing::subscriber::with_default(subscriber, || {
        let mut sender = file_connection(7, 99);
        let mut receiver = file_connection(99, 7);
        sender.write(Timestamp(1000), payload).unwrap();
        let packet = sender.poll_transmit(Timestamp(1000)).unwrap();
        receiver.handle_packet(Timestamp(1000), packet);
        assert_eq!(receiver.read(Timestamp(1000)).unwrap(), payload);
        receiver.handle_timeout(Timestamp(1001));

        let crypto = Context::new(16).unwrap();
        let encrypted = crypto
            .encrypt_payload(payload, &[], PacketEncryption::Even, 42)
            .unwrap();
        let decrypted = crypto
            .decrypt_payload(&encrypted, &[], PacketEncryption::Even, 42)
            .unwrap();
        assert_eq!(decrypted, payload);
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in [
        "write_inner",
        "poll_transmit",
        "handle_packet",
        "read",
        "handle_timeout",
        "encrypt_payload",
        "decrypt_payload",
    ] {
        assert!(output.contains(name), "missing span {name}: {output}");
    }
    assert!(output.contains("socket_id=7"));
    assert!(output.contains("socket_id=99"));
    assert!(output.contains("sequence=42"));
    assert!(output.contains(&format!("bytes={}", payload.len())));
    assert!(!output.contains(std::str::from_utf8(payload).unwrap()));
    assert!(!output.contains("self="));
    assert!(!output.contains("data="));
    assert!(!output.contains("header="));
    assert!(!output.contains("key="));
}
