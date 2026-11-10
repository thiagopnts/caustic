//! Native networking spans contain metadata without application contents.

#![cfg(all(feature = "runtime", feature = "tracing"))]

use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use libsrt_rs::config::TransType;
use libsrt_rs::msgctrl::MsgCtrl;
use libsrt_rs::{Listener, default_config, dial};
use tokio::net::UdpSocket;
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
fn hot_path_spans_exclude_payloads_and_secrets() {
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
    let passphrase = "private-passphrase-secret";
    let stream_id = "private-stream-identifier";

    tracing::subscriber::with_default(subscriber, || {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
            .block_on(async {
                tokio::time::timeout(Duration::from_secs(8), async {
                    let mut cfg = default_config();
                    cfg.trans_type = TransType::File;
                    cfg.message_api = Some(true);
                    cfg.linger = Duration::from_millis(500);
                    cfg.passphrase = passphrase.into();
                    cfg.stream_id = stream_id.into();
                    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
                    let mut listener = Listener::bind(socket, cfg.clone()).unwrap();
                    let addr = listener.local_addr();
                    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
                    let (caller, accepted) =
                        tokio::join!(dial(socket, addr, &cfg), listener.accept());
                    let caller = caller.unwrap();
                    let accepted = accepted.unwrap();

                    caller.write(payload).await.unwrap();
                    assert_eq!(accepted.read_msg_ctrl().await.unwrap().0, payload);
                    caller
                        .write_msg_ctrl(payload, MsgCtrl::live())
                        .await
                        .unwrap();
                    let mut batch = Vec::new();
                    assert_eq!(accepted.read_batch(&mut batch, 2).await, 1);
                    assert_eq!(batch, [payload.to_vec()]);
                    caller.close().await;
                    accepted.close().await;
                })
                .await
                .expect("traced transfer timed out");
            });
    });

    let output = String::from_utf8(output.lock().unwrap().clone()).unwrap();
    for name in [
        "dial",
        "accept",
        "write",
        "write_msg_ctrl",
        "read_msg_ctrl",
        "read_batch",
        "close",
    ] {
        assert!(output.contains(name), "missing span {name}");
    }
    assert!(output.contains("socket_id="));
    assert!(output.contains(&format!("bytes={}", payload.len())));
    assert!(!output.contains(std::str::from_utf8(payload).unwrap()));
    assert!(!output.contains(&format!("{payload:?}")));
    assert!(!output.contains(passphrase));
    assert!(!output.contains(stream_id));
    for field in ["self=", "data=", "payload=", "passphrase=", "stream_id="] {
        assert!(!output.contains(field), "unexpected field {field}");
    }
}
