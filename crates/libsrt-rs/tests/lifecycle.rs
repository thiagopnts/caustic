//! Native resource cleanup and explicit capability failures.

#![cfg(feature = "runtime")]

use std::future::Future;
use std::task::Poll;
use std::time::Duration;

use libsrt_rs::clock::Timestamp;
use libsrt_rs::config::TransType;
use libsrt_rs::conn::{ConnState, Error, SockOpt, SockOptValue};
use libsrt_rs::msgctrl::MsgCtrl;
use libsrt_rs::{Config, Conn, Group, GroupMode, Listener, default_config, dial};
use tokio::net::UdpSocket;

async fn pair() -> (Conn, Conn, Listener) {
    let mut config = default_config();
    config.trans_type = TransType::File;
    config.linger = Duration::from_millis(500);
    pair_with_config(config).await
}

async fn pair_with_config(config: Config) -> (Conn, Conn, Listener) {
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(socket, config.clone()).unwrap();
    let socket = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let (caller, accepted) = tokio::join!(
        dial(socket, listener.local_addr(), &config),
        listener.accept()
    );
    (caller.unwrap(), accepted.unwrap(), listener)
}

#[tokio::test]
async fn stream_write_waits_until_the_entire_input_is_queued() {
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut config = default_config();
        config.trans_type = TransType::File;
        config.send_buf_size = 32;
        config.linger = Duration::from_millis(500);
        let (caller, accepted, _listener) = pair_with_config(config).await;
        let payload: Vec<u8> = (0..1_048_576).map(|n| (n % 251) as u8).collect();
        let sender = async {
            assert_eq!(caller.write(&payload).await.unwrap(), payload.len());
        };
        let receiver = async {
            let mut received = Vec::with_capacity(payload.len());
            while received.len() < payload.len() {
                let (data, control) =
                    accepted.read_msg_ctrl().await.expect("stream closed early");
                assert_eq!(control.pkt_seq, 0);
                assert_eq!(control.msg_no, 0);
                received.extend(data);
            }
            assert_eq!(received, payload);
        };
        tokio::join!(sender, receiver);
        caller.close().await;
        accepted.close().await;
    })
    .await
    .expect("stream write stalled under backpressure");
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

#[test]
fn close_finishes_when_its_runtime_stops_before_cleanup_is_polled() {
    let original = runtime();
    let (caller, accepted, _listener) = original.block_on(async {
        let pair = tokio::time::timeout(Duration::from_secs(5), pair())
            .await
            .unwrap();
        let mut closing = Box::pin(pair.0.close());
        std::future::poll_fn(|context| {
            assert!(closing.as_mut().poll(context).is_pending());
            Poll::Ready(())
        })
        .await;
        drop(closing);
        pair
    });
    drop(original);

    runtime().block_on(async {
        tokio::time::timeout(Duration::from_secs(5), async {
            caller.close().await;
            assert_eq!(caller.state().await, ConnState::Closed);
            assert!(accepted.read().await.is_none());
            accepted.close().await;
        })
        .await
        .expect("connection cleanup was lost during runtime shutdown");
    });
}

#[tokio::test]
async fn capability_and_option_errors_preserve_the_connection() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (caller, accepted, _listener) = pair().await;
        assert!(matches!(
            caller.try_send_peer_error(7).await,
            Err(Error::UnsupportedOperation(_))
        ));
        for control in [
            MsgCtrl {
                src_time: Some(Timestamp(1)),
                ..MsgCtrl::live()
            },
            MsgCtrl {
                msg_ttl: Duration::from_secs(1),
                ..MsgCtrl::live()
            },
        ] {
            assert!(matches!(
                caller
                    .write_msg_ctrl(b"unsupported metadata", control)
                    .await,
                Err(Error::UnsupportedOperation(_))
            ));
        }
        assert_eq!(
            caller
                .set_option(SockOpt::MaxBw, SockOptValue::Str("invalid".into()))
                .await,
            Err(Error::InvalidOptionValue)
        );
        assert_eq!(
            caller
                .set_option(SockOpt::MaxBw, SockOptValue::I64(-2))
                .await,
            Err(Error::InvalidOptionValue)
        );
        assert_eq!(
            caller
                .set_option(SockOpt::State, SockOptValue::State(ConnState::Closed))
                .await,
            Err(Error::ReadOnlyOption)
        );
        assert!(matches!(
            caller.get_option(SockOpt::PeerIsn).await,
            Err(Error::Backend(_)) | Err(Error::UnsupportedOperation(_))
        ));

        caller.write(b"still connected").await.unwrap();
        assert_eq!(accepted.read().await.unwrap(), b"still connected");
        caller.close().await;
        accepted.close().await;
    })
    .await
    .expect("connection failed after a rejected operation");
}

#[tokio::test]
async fn attaching_a_connection_to_a_group_reports_unsupported() {
    tokio::time::timeout(Duration::from_secs(5), async {
        let (caller, accepted, _listener) = pair().await;
        let group = Group::new(GroupMode::Broadcast);
        assert!(matches!(
            group.add_conn(caller, 1, 1).await,
            Err(libsrt_rs::errors::Error::UnsupportedOperation(_))
        ));
        assert!(group.members().is_empty());
        assert_eq!(group.stats().sent_packets, 0);
        assert!(accepted.read().await.is_none());
        accepted.close().await;
        group.close().await;
    })
    .await
    .expect("unsupported group attachment retained the connection");
}
