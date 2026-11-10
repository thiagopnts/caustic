//! Wire interoperability in both caller/listener directions.

#![cfg(feature = "interop-tests")]

use std::time::Duration;

use tokio::net::UdpSocket;

macro_rules! exchange {
    ($name:ident, $caller:ident, $listener:ident, $file:expr, $messages:expr, $encrypted:expr) => {
        #[tokio::test]
        async fn $name() {
            use $caller as caller_backend;
            use $listener as listener_backend;

            tokio::time::timeout(Duration::from_secs(10), async {
                let mut cfg = caller_backend::default_config();
                if $file {
                    cfg.trans_type = caller_backend::config::TransType::File;
                }
                cfg.message_api = Some($messages);
                cfg.latency = Duration::from_millis(20);
                cfg.linger = Duration::from_millis(500);
                cfg.stream_id = "interoperability".into();
                if $encrypted {
                    cfg.passphrase = "shared-interop-passphrase".into();
                    cfg.crypto_mode = caller_backend::config::CRYPTO_MODE_CTR;
                }

                let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
                let mut listener =
                    listener_backend::Listener::bind(socket, cfg.clone()).unwrap();
                let addr = listener.local_addr();
                let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
                let (caller, accepted) = tokio::join!(
                    caller_backend::dial(socket, addr, &cfg),
                    listener.accept()
                );
                let caller = caller.unwrap();
                let accepted = accepted.unwrap();
                assert_eq!(accepted.stream_id(), "interoperability");

                let request: Vec<u8> = (0..if $file && $messages { 5_000 } else { 512 })
                    .map(|n| (n % 251) as u8)
                    .collect();
                assert_eq!(caller.write(&request).await.unwrap(), request.len());
                let mut received = Vec::new();
                while received.len() < request.len() {
                    received
                        .extend(accepted.read().await.expect("closed before request"));
                    if $messages {
                        break;
                    }
                }
                assert_eq!(received.len(), request.len(), "message was truncated");
                assert_eq!(received, request);

                accepted.write(b"cross-backend response").await.unwrap();
                assert_eq!(caller.read().await.unwrap(), b"cross-backend response");
                assert_eq!(accepted.stats().await.unwrap().recv_undecrypt, 0);
                caller.close().await;
                accepted.close().await;
            })
            .await
            .expect("cross-backend transfer timed out");
        }
    };
}

exchange!(native_caller_live, libsrt_rs, surto, false, true, false);
exchange!(rust_caller_live, surto, libsrt_rs, false, true, false);
exchange!(native_caller_file, libsrt_rs, surto, true, false, false);
exchange!(rust_caller_file, surto, libsrt_rs, true, false, false);
exchange!(
    native_caller_encrypted_messages,
    libsrt_rs,
    surto,
    true,
    true,
    true
);
exchange!(
    rust_caller_encrypted_messages,
    surto,
    libsrt_rs,
    true,
    true,
    true
);
