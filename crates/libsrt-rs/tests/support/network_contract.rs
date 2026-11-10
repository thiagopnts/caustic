use std::future::Future;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::net::UdpSocket;
use tokio::sync::oneshot;
use transport::config::{Config, TransType};
use transport::conn::{ConnState, SockOpt, SockOptValue};
use transport::errors::REJ_X_FORBIDDEN;
use transport::msgctrl::MsgCtrl;
use transport::{Conn, ConnType, HandshakeError, Listener, Server, default_config, dial};

async fn bounded<T>(future: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(8), future)
        .await
        .expect("network operation timed out")
}

fn config(trans_type: TransType) -> Config {
    let mut cfg = default_config();
    cfg.trans_type = trans_type;
    cfg.latency = Duration::from_millis(20);
    cfg.linger = Duration::from_millis(500);
    cfg.conn_timeout = Duration::from_secs(2);
    cfg
}

async fn pair(cfg: Config) -> (Conn, Conn, Listener) {
    let socket = transport::bind_udp("127.0.0.1:0".parse().unwrap(), &cfg).unwrap();
    let mut listener = Listener::bind(socket, cfg.clone()).unwrap();
    let addr = listener.local_addr();
    let caller_socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let (accepted, connected) = bounded(async {
        tokio::join!(listener.accept(), dial(caller_socket, addr, &cfg))
    })
    .await;
    (connected.unwrap(), accepted.unwrap(), listener)
}

#[tokio::test]
async fn live_bidirectional_transfer_options_and_stats() {
    let mut cfg = config(TransType::Live);
    cfg.stream_id = "#!::r=compatibility,m=publish".into();
    let (caller, accepted, listener) = pair(cfg.clone()).await;
    assert_eq!(caller.stream_id(), cfg.stream_id);
    assert_eq!(accepted.stream_id(), cfg.stream_id);
    assert_eq!(caller.peer_addr(), Some(listener.local_addr()));
    assert_eq!(caller.state().await, ConnState::Connected);
    assert_eq!(
        caller.get_option(SockOpt::StreamId).await.unwrap(),
        SockOptValue::Str(cfg.stream_id)
    );
    caller
        .set_option(SockOpt::MaxBw, SockOptValue::I64(2_000_000))
        .await
        .unwrap();
    assert_eq!(
        caller.get_option(SockOpt::MaxBw).await.unwrap(),
        SockOptValue::I64(2_000_000)
    );

    assert_eq!(caller.write(b"caller to listener").await.unwrap(), 18);
    assert_eq!(
        bounded(accepted.read()).await.unwrap(),
        b"caller to listener"
    );
    accepted.write(b"listener to caller").await.unwrap();
    assert_eq!(bounded(caller.read()).await.unwrap(), b"listener to caller");

    let stats = caller.stats().await.unwrap();
    assert!(stats.sent_packets > 0);
    assert!(stats.recv_packets > 0);
    assert!(stats.sent_bytes > 0);
    assert!(caller.stats_interval().await.is_some());
    assert!(caller.extended_stats(false).await.is_some());
    let (send, receive) = oneshot::channel();
    let mut send = Some(send);
    caller
        .on_stats(
            Some(Duration::from_millis(10)),
            Some(Box::new(move |stats| {
                if let Some(send) = send.take() {
                    let _ = send.send(stats.sent_packets);
                }
            })),
        )
        .await;
    bounded(receive).await.unwrap();
    caller.on_stats(None, None).await;

    let mut batch = Vec::new();
    assert_eq!(accepted.read_batch(&mut batch, 0).await, 0);
    caller.write(b"batched").await.unwrap();
    assert_eq!(bounded(accepted.read_batch(&mut batch, 8)).await, 1);
    assert_eq!(batch, [b"batched".to_vec()]);
    bounded(caller.close()).await;
    assert!(bounded(accepted.read()).await.is_none());
    bounded(accepted.close()).await;
    bounded(caller.close()).await;
}

#[tokio::test]
async fn file_stream_preserves_bytes_across_write_boundaries() {
    let (caller, accepted, _listener) = pair(config(TransType::File)).await;
    let expected: Vec<u8> = (0..12_000).map(|n| (n % 251) as u8).collect();
    bounded(async {
        let sender = async {
            for chunk in expected.chunks(701) {
                let mut rest = chunk;
                while !rest.is_empty() {
                    let written = caller.write(rest).await.unwrap();
                    assert!(written > 0);
                    rest = &rest[written..];
                }
            }
        };
        let receiver = async {
            let mut actual = Vec::new();
            while actual.len() < expected.len() {
                actual.extend(
                    accepted
                        .read()
                        .await
                        .expect("closed before all bytes arrived"),
                );
            }
            assert_eq!(actual, expected);
        };
        tokio::join!(sender, receiver);
    })
    .await;
    bounded(caller.close()).await;
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn file_message_mode_preserves_large_message_boundaries() {
    let mut cfg = config(TransType::File);
    cfg.message_api = Some(true);
    let (caller, accepted, _listener) = pair(cfg).await;
    let payload: Vec<u8> = (0..7_000).map(|n| (n % 251) as u8).collect();
    assert_eq!(
        caller
            .write_msg_ctrl(&payload, MsgCtrl::live())
            .await
            .unwrap(),
        payload.len()
    );
    let (actual, metadata) = bounded(accepted.read_msg_ctrl()).await.unwrap();
    assert_eq!(actual.len(), payload.len(), "message was truncated");
    assert_eq!(actual, payload);
    assert!(metadata.msg_no > 0);
    bounded(caller.close()).await;
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn cancelled_accept_and_read_do_not_consume_future_connections_or_data() {
    let cfg = config(TransType::File);
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(socket, cfg.clone()).unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(20), listener.accept())
            .await
            .is_err()
    );
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr();
    let (accepted, caller) =
        bounded(async { tokio::join!(listener.accept(), dial(socket, addr, &cfg)) })
            .await;
    let accepted = accepted.unwrap();
    let caller = caller.unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(20), accepted.read())
            .await
            .is_err()
    );
    caller.write(b"after cancellation").await.unwrap();
    assert_eq!(
        bounded(accepted.read()).await.unwrap(),
        b"after cancellation"
    );
    bounded(caller.close()).await;
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn dropping_connection_closes_its_peer() {
    let mut cfg = config(TransType::File);
    cfg.peer_idle_timeout = Duration::from_secs(1);
    let (caller, accepted, _listener) = pair(cfg).await;
    caller.write(b"before drop").await.unwrap();
    assert_eq!(bounded(accepted.read()).await.unwrap(), b"before drop");
    drop(caller);
    assert!(bounded(accepted.read()).await.is_none());
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn rejection_callback_keeps_listener_available() {
    let cfg = config(TransType::File);
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(socket, cfg.clone()).unwrap();
    listener.set_on_accept(|request| {
        (request.stream_id != "allowed").then_some(REJ_X_FORBIDDEN)
    });
    let addr = listener.local_addr();
    let caller = async {
        let mut denied = cfg.clone();
        denied.stream_id = "denied".into();
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let result = dial(socket, addr, &denied).await;
        assert!(
            matches!(result, Err(HandshakeError::Rejected(code)) if code == REJ_X_FORBIDDEN.0),
            "unexpected rejection result: {:?}",
            result.err()
        );
        let mut allowed = cfg;
        allowed.stream_id = "allowed".into();
        let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        dial(socket, addr, &allowed).await.unwrap()
    };
    let (accepted, caller) =
        bounded(async { tokio::join!(listener.accept(), caller) }).await;
    let accepted = accepted.unwrap();
    assert_eq!(accepted.stream_id(), "allowed");
    caller.write(b"admitted").await.unwrap();
    assert_eq!(bounded(accepted.read()).await.unwrap(), b"admitted");
    bounded(caller.close()).await;
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn encrypted_bidirectional_transfer() {
    let mut cfg = config(TransType::File);
    cfg.passphrase = "compatibility-test-secret".into();
    cfg.crypto_mode = transport::config::CRYPTO_MODE_CTR;
    let (caller, accepted, _listener) = pair(cfg).await;
    caller.write(b"encrypted request").await.unwrap();
    assert_eq!(
        bounded(accepted.read()).await.unwrap(),
        b"encrypted request"
    );
    accepted.write(b"encrypted response").await.unwrap();
    assert_eq!(bounded(caller.read()).await.unwrap(), b"encrypted response");
    assert_eq!(accepted.stats().await.unwrap().recv_undecrypt, 0);
    bounded(caller.close()).await;
    bounded(accepted.close()).await;
}

#[tokio::test]
async fn rendezvous_connects_two_callers() {
    let cfg = config(TransType::File);
    let first = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let second = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let first_addr = first.local_addr().unwrap();
    let second_addr = second.local_addr().unwrap();
    let (first, second) = bounded(async {
        tokio::join!(
            transport::dial_rendezvous(first, second_addr, &cfg),
            transport::dial_rendezvous(second, first_addr, &cfg)
        )
    })
    .await;
    let first = first.unwrap();
    let second = second.unwrap();
    first.write(b"rendezvous").await.unwrap();
    assert_eq!(bounded(second.read()).await.unwrap(), b"rendezvous");
    bounded(first.close()).await;
    bounded(second.close()).await;
}

#[tokio::test]
async fn server_routes_connections_and_shuts_down() {
    let cfg = config(TransType::File);
    let mut server = Server::new("127.0.0.1:0".parse().unwrap(), cfg.clone());
    let (send, receive) = oneshot::channel();
    let send = Arc::new(Mutex::new(Some(send)));
    server.on_connect(|_| ConnType::Publish);
    server.on_publish(move |conn| {
        let send = send.clone();
        async move {
            let data = conn.read().await.unwrap();
            if let Some(send) = send.lock().unwrap().take() {
                let _ = send.send(data);
            }
            let _ = conn.read().await;
        }
    });
    let addr = server.listen().unwrap();
    let shutdown = server.handle();
    let running = tokio::spawn(server.serve());
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = bounded(dial(socket, addr, &cfg)).await.unwrap();
    caller.write(b"published").await.unwrap();
    assert_eq!(bounded(receive).await.unwrap(), b"published");
    bounded(shutdown.shutdown()).await;
    bounded(running).await.unwrap().unwrap();
    bounded(caller.close()).await;
}
