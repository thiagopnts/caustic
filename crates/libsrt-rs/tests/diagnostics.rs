//! Successful native operations do not emit warnings or errors.

#![cfg(feature = "runtime")]

use std::sync::Mutex;
use std::time::Duration;

use libsrt_rs::config::TransType;
use libsrt_rs::{Listener, default_config, dial};
use log::{Level, LevelFilter, Log, Metadata, Record};
use tokio::net::UdpSocket;

struct Capture(Mutex<Vec<String>>);

impl Log for Capture {
    fn enabled(&self, metadata: &Metadata<'_>) -> bool {
        metadata.level() <= Level::Warn
    }

    fn log(&self, record: &Record<'_>) {
        if self.enabled(record.metadata()) {
            self.0.lock().unwrap().push(format!(
                "{}: {}",
                record.target(),
                record.args()
            ));
        }
    }

    fn flush(&self) {}
}

static CAPTURE: Capture = Capture(Mutex::new(Vec::new()));

#[tokio::test]
async fn successful_connection_is_quiet_at_warn() {
    log::set_logger(&CAPTURE).unwrap();
    log::set_max_level(LevelFilter::Warn);
    tokio::time::timeout(Duration::from_secs(5), async {
        let mut config = default_config();
        config.trans_type = TransType::File;
        config.linger = Duration::from_millis(500);
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let mut listener = Listener::bind(socket, config.clone()).unwrap();
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let (caller, accepted) = tokio::join!(
            dial(socket, listener.local_addr(), &config),
            listener.accept()
        );
        let caller = caller.unwrap();
        let accepted = accepted.unwrap();
        caller.write(b"quiet transfer").await.unwrap();
        assert_eq!(accepted.read().await.unwrap(), b"quiet transfer");
        caller.close().await;
        accepted.close().await;
        drop(listener);
    })
    .await
    .expect("diagnostic check timed out");
    let diagnostics = CAPTURE.0.lock().unwrap();
    assert!(
        diagnostics.is_empty(),
        "unexpected diagnostics: {diagnostics:?}"
    );
}
