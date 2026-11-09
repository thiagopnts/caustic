//! End-to-end tests for the tokio edge over a real loopback UDP pair.

use std::time::Duration;

use tokio::net::UdpSocket;

use super::dialer::negotiate_filter;
use super::{
    Conn, ConnType, Group, GroupMode, HandshakeError, Listener, MemberStatus, Mux,
    PacketTransport, Server, dial, dial_packet_conn, dial_rendezvous,
};
use crate::config::{
    CRYPTO_MODE_CTR, CRYPTO_MODE_GCM, Config, CongestionType, TransType, default_config,
};
use crate::conn::{ConnConfig, Connection, KmState, Stats};
use crate::crypto::Context;
use crate::errors::{
    REJ_BAD_SECRET, REJ_CONGESTION, REJ_FILTER, REJ_GROUP, REJ_MESSAGE_API, REJ_ROGUE,
    REJ_UNSECURE, REJ_VERSION, REJ_X_FORBIDDEN,
};
use crate::handshake::{
    ConclusionExt, ConnInfo, SRT_VERSION, build_conclusion, build_conclusion_v4,
    build_ext_hsreq, build_induction, parse_ext_hsreq,
};
use crate::packet::{
    CifHandshake, CifKeyMaterial, CtrlType, GroupExtension, HandshakeType, Packet,
    PacketEncryption, SubType, flags,
};
use crate::seq::Number;
use std::net::SocketAddr;

#[test]
fn handshake_errors_preserve_context_and_sources() {
    use std::error::Error as _;

    let config = HandshakeError::from(crate::config::ConfigError::InvalidMss);
    assert!(
        config
            .to_string()
            .contains("invalid connection configuration")
    );
    assert!(
        config
            .to_string()
            .contains("MSS must be between 76 and 1500")
    );
    assert!(config.source().unwrap().is::<crate::config::ConfigError>());

    let io = HandshakeError::from(std::io::Error::from(std::io::ErrorKind::AddrInUse));
    assert!(io.to_string().contains("handshake I/O failed"));
    assert_eq!(
        io.source()
            .unwrap()
            .downcast_ref::<std::io::Error>()
            .unwrap()
            .kind(),
        std::io::ErrorKind::AddrInUse
    );

    let handshake = HandshakeError::from(crate::handshake::Error::HsreqTooShort(4));
    assert!(
        handshake
            .to_string()
            .contains("failed to construct handshake")
    );
    assert!(handshake.source().unwrap().is::<crate::handshake::Error>());

    let crypto = HandshakeError::from(crate::crypto::Error::InvalidPassphrase);
    assert!(crypto.to_string().contains("key-material setup failed"));
    assert!(crypto.source().unwrap().is::<crate::crypto::Error>());
}

#[test]
fn filter_negotiation_error_retains_mismatched_values() {
    use std::error::Error as _;

    let error = negotiate_filter("fec,cols:4", Some("fec,cols:8"))
        .map_err(HandshakeError::from)
        .unwrap_err();
    assert_eq!(
        error.to_string(),
        "srt: packet-filter negotiation failed: filter: cols mismatch (local=4, peer=8)"
    );
    assert_eq!(
        error
            .source()
            .unwrap()
            .downcast_ref::<crate::filter::Error>(),
        Some(&crate::filter::Error::Mismatch(
            "cols",
            "4".into(),
            "8".into()
        ))
    );
}

/// Builds a file/stream-mode connection (TSBPD off → immediate delivery, so the
/// test doesn't depend on cross-clock TSBPD time-base negotiation).
fn endpoint(socket_id: u32, peer_id: u32, remote: std::net::SocketAddr) -> Connection {
    Connection::new(ConnConfig {
        socket_id,
        peer_socket_id: peer_id,
        remote_addr: Some(remote),
        send_isn: Number::new(0),
        recv_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 1316,
        // A graceful close now honors the configured linger (the io driver no
        // longer hardcodes a drain window); give the loopback endpoints a finite
        // one so `close()` drains buffered data before SHUTDOWN.
        linger: Duration::from_millis(500),
        ..ConnConfig::default()
    })
}

async fn loopback_pair() -> (Conn, Conn) {
    let sock_a = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let sock_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let addr_a = sock_a.local_addr().unwrap();
    let addr_b = sock_b.local_addr().unwrap();

    let (mux_a, _hs_a) = Mux::new(sock_a, 1500);
    let (mux_b, _hs_b) = Mux::new(sock_b, 1500);

    let inbox_a = mux_a.register(100);
    let inbox_b = mux_b.register(200);

    let a = Conn::start(
        endpoint(100, 200, addr_b),
        mux_a,
        inbox_a,
        100,
        String::new(),
        Some(addr_b),
    );
    let b = Conn::start(
        endpoint(200, 100, addr_a),
        mux_b,
        inbox_b,
        200,
        String::new(),
        Some(addr_a),
    );
    (a, b)
}

#[tokio::test]
async fn loopback_single_message() {
    let (a, b) = loopback_pair().await;

    a.write(b"hello world").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"hello world");
}

#[tokio::test]
async fn loopback_many_messages() {
    let (a, b) = loopback_pair().await;

    // Sender task: write 50 messages.
    let sender = tokio::spawn(async move {
        for i in 0..50u32 {
            a.write(format!("message-{i}").as_bytes()).await.unwrap();
        }
        // Keep `a` alive until the receiver has drained everything.
        tokio::time::sleep(Duration::from_millis(500)).await;
    });

    // Receiver: accumulate bytes until all 50 messages have arrived (stream mode
    // has no boundaries, so compare the concatenation).
    let mut got = Vec::new();
    let want: Vec<u8> = (0..50u32)
        .flat_map(|i| format!("message-{i}").into_bytes())
        .collect();

    while got.len() < want.len() {
        let chunk = tokio::time::timeout(Duration::from_secs(2), b.read())
            .await
            .expect("read timed out")
            .expect("stream closed");
        got.extend_from_slice(&chunk);
    }

    assert_eq!(got, want);
    sender.await.unwrap();
}

#[tokio::test]
async fn close_delivers_buffered_data_then_shuts_down() {
    let (a, b) = loopback_pair().await;

    a.write(b"final payload").await.unwrap();
    // Graceful close: linger until the data is acknowledged, then send SHUTDOWN.
    tokio::time::timeout(Duration::from_secs(2), a.close())
        .await
        .expect("close timed out");

    // The buffered data is delivered before the stream ends...
    let got = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read timed out")
        .expect("stream closed before delivering buffered data");
    assert_eq!(got, b"final payload");

    // ...and the inbound SHUTDOWN ends the stream PROMPTLY — well under the ~5s
    // peer-idle timeout, proving teardown is driven by SHUTDOWN, not inactivity.
    let end = tokio::time::timeout(Duration::from_secs(1), b.read())
        .await
        .expect("stream did not end promptly after SHUTDOWN");
    assert_eq!(end, None);
}

/// A connection whose peer never ACKs — its socket is bound but never driven, so
/// the send buffer stays full. Used to observe the close-time linger window in
/// isolation. The dead socket is returned so the caller keeps it bound.
async fn conn_dead_peer(linger: Duration) -> (Conn, UdpSocket) {
    let sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let dead = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let dead_addr = dead.local_addr().unwrap();
    let (mux, _hs) = Mux::new(sock, 1500);
    let inbox = mux.register(100);
    let conn = Connection::new(ConnConfig {
        socket_id: 100,
        peer_socket_id: 200,
        remote_addr: Some(dead_addr),
        send_isn: Number::new(0),
        recv_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 1316,
        linger,
        ..ConnConfig::default()
    });
    (
        Conn::start(conn, mux, inbox, 100, String::new(), Some(dead_addr)),
        dead,
    )
}

#[tokio::test]
async fn close_with_zero_linger_returns_immediately() {
    // Zero linger sends SHUTDOWN immediately without draining unacknowledged data.
    let (a, _dead) = conn_dead_peer(Duration::ZERO).await;
    a.write(b"never acked").await.unwrap();
    // The un-ACKed write must still be buffered, so the close genuinely exercises
    // the (skipped, linger=0) drain path rather than passing vacuously.
    assert!(
        a.stats().await.map(|s| s.send_buf_bytes).unwrap_or(0) > 0,
        "the un-acked write should still be in the send buffer before close"
    );
    let start = std::time::Instant::now();
    tokio::time::timeout(Duration::from_secs(1), a.close())
        .await
        .expect("close hung with linger=0");
    assert!(
        start.elapsed() < Duration::from_millis(200),
        "linger=0 must close immediately, took {:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn close_with_linger_waits_for_drain_deadline() {
    // A positive linger drains until the buffer empties or the deadline passes.
    // The peer never ACKs, so close can only end at the ~400ms linger deadline.
    let (a, _dead) = conn_dead_peer(Duration::from_millis(400)).await;
    a.write(b"never acked").await.unwrap();
    let start = std::time::Instant::now();
    tokio::time::timeout(Duration::from_secs(3), a.close())
        .await
        .expect("close hung past the linger deadline");
    assert!(
        start.elapsed() >= Duration::from_millis(300),
        "close should wait ~linger before SHUTDOWN, waited {:?}",
        start.elapsed()
    );
}

#[tokio::test]
async fn handshake_dial_accept_transfer() {
    // File mode so delivery is immediate (no cross-clock TSBPD time base needed).
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();

    // Accept runs concurrently with the dial.
    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect("dial failed");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // The handshake established a bidirectional connection.
    caller.write(b"over the wire").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"over the wire");
}

#[tokio::test]
async fn listener_echoes_caller_isn_bidirectional() {
    // Regression guard for the SRT ISN invariant (Bug A): the listener must adopt
    // and echo the caller's ISN, seeding a single sequence space for both
    // directions. The caller now enforces the echo (dialer.rs, mirroring libsrt
    // core.cpp:4082); if the listener regressed to a self-generated ISN, dial()
    // would fail here. Bidirectional transfer additionally proves both sequence
    // spaces are consistent.
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();

    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect("dial failed (listener must echo the caller's ISN)");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // caller -> server
    caller.write(b"caller-to-server").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"caller-to-server");

    // server -> caller (exercises the listener's send sequence, seeded by the
    // adopted caller ISN)
    server.write(b"server-to-caller").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), caller.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"server-to-caller");
}

#[tokio::test]
async fn accept_callback_rejects_by_stream_id() {
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();
    listener.set_on_accept(|req| {
        if req.stream_id == "live/allowed" {
            None
        } else {
            Some(REJ_X_FORBIDDEN)
        }
    });
    // The listener keeps running; we only care about the dial result.
    tokio::spawn(async move {
        let _ = listener.accept().await;
    });

    let mut ccfg = cfg.clone();
    ccfg.stream_id = "live/denied".into();
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let result = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &ccfg))
        .await
        .expect("dial timed out");

    match result {
        Err(HandshakeError::Rejected(code)) => assert_eq!(code, REJ_X_FORBIDDEN.0),
        other => panic!("expected rejection, got {other:?}"),
    }
}

#[tokio::test]
async fn accept_callback_admits_matching_stream_id() {
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();
    let seen = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let seen2 = seen.clone();
    listener.set_on_accept(move |req| {
        *seen2.lock().unwrap() = req.stream_id.clone();
        if req.stream_id == "live/allowed" {
            None
        } else {
            Some(REJ_X_FORBIDDEN)
        }
    });
    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let mut ccfg = cfg.clone();
    ccfg.stream_id = "live/allowed".into();
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &ccfg))
        .await
        .expect("dial timed out")
        .expect("dial failed");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // The callback saw the caller's stream ID, and data flows.
    assert_eq!(*seen.lock().unwrap(), "live/allowed");
    caller.write(b"authorized").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"authorized");
}

#[tokio::test]
async fn handshake_encrypted_transfer_ctr() {
    encrypted_roundtrip(CRYPTO_MODE_CTR).await;
}

#[tokio::test]
async fn handshake_encrypted_transfer_gcm() {
    encrypted_roundtrip(CRYPTO_MODE_GCM).await;
}

/// Drives a full encrypted caller↔listener handshake (KM exchanged in the
/// CONCLUSION) and asserts the connection is SECURED and an encrypted payload
/// round-trips without any decryption failures.
async fn encrypted_roundtrip(crypto_mode: i32) {
    // File mode so delivery is immediate (no cross-clock TSBPD time base needed).
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;
    cfg.passphrase = "swordfish-passphrase".to_string();
    cfg.crypto_mode = crypto_mode;

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();
    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect("encrypted dial failed");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // Both ends report a SECURED connection (KM was installed during handshake).
    assert_eq!(caller.stats().await.unwrap().snd_km_state, KmState::Secured);
    assert_eq!(server.stats().await.unwrap().rcv_km_state, KmState::Secured);

    // caller → server: the payload is encrypted on the wire and decrypts cleanly.
    caller.write(b"cipher payload over the wire").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"cipher payload over the wire");

    // server → caller: the listener encrypts with the SEK it unwrapped from the
    // caller's KM, and the caller decrypts it — proving the shared keys agree in
    // both directions.
    server.write(b"reply on the secured link").await.unwrap();
    let back = tokio::time::timeout(Duration::from_secs(2), caller.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(back, b"reply on the secured link");

    assert_eq!(
        server.stats().await.unwrap().recv_undecrypt,
        0,
        "no packet should have failed decryption"
    );
    assert_eq!(caller.stats().await.unwrap().recv_undecrypt, 0);
}

#[tokio::test]
async fn handshake_wrong_passphrase_rejected() {
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;
    lcfg.passphrase = "listener-passphrase".to_string();

    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File;
    ccfg.passphrase = "caller-passphrase-xx".to_string();

    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_BAD_SECRET.0),
        "expected BADSECRET rejection, got {err:?}"
    );
}

#[tokio::test]
async fn handshake_enforced_encryption_caller_only_rejected() {
    // Caller requests encryption; listener has no passphrase → REJ_UNSECURE.
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;

    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File;
    ccfg.passphrase = "caller-passphrase-xx".to_string();

    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_UNSECURE.0),
        "expected UNSECURE rejection, got {err:?}"
    );
}

#[tokio::test]
async fn handshake_enforced_encryption_listener_only_rejected() {
    // Listener requires encryption; caller sends none → REJ_UNSECURE.
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;
    lcfg.passphrase = "listener-passphrase".to_string();

    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File;

    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_UNSECURE.0),
        "expected UNSECURE rejection, got {err:?}"
    );
}

/// Spawns a listener with `lcfg`, dials it with `ccfg`, and returns the dial
/// error. The listener keeps running (a clean rejection does not close it).
async fn dial_rejected(ccfg: Config, lcfg: Config) -> HandshakeError {
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();
    tokio::spawn(async move {
        let _ = listener.accept().await;
    });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &ccfg))
        .await
        .expect("dial timed out")
        .expect_err("dial should have been rejected")
}

#[tokio::test]
async fn handshake_rekey_long_stream_survives() {
    // A low KM refresh rate forces the active key to rotate several times over the
    // stream. Rotation is driven UNIDIRECTIONALLY (one bulk sender): the receiver
    // adopts the sender's fresh keys via KMREQ, so simultaneous bidirectional
    // rotation on the shared crypto context cannot corrupt the stream.
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;
    cfg.passphrase = "rotating-key-passphrase".to_string();
    cfg.crypto_mode = CRYPTO_MODE_CTR;
    cfg.km_refresh_rate = 40; // switch the active key every 40 packets
    cfg.km_pre_announce = 10; // announce 10 packets ahead, decommission 10 behind

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();
    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect("encrypted dial failed");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // The receiver collects every message; over ~10 key rotations none must be lost
    // or fail to decrypt.
    const N: usize = 400;
    let reader = tokio::spawn(async move {
        let mut got = 0usize;
        while got < N {
            match tokio::time::timeout(Duration::from_secs(5), server.read()).await {
                Ok(Some(_)) => got += 1,
                _ => break,
            }
        }
        (got, server)
    });

    for i in 0..N {
        caller
            .write(format!("rotating-message-{i:04}").as_bytes())
            .await
            .expect("write failed");
    }

    let (got, server) = reader.await.unwrap();
    assert_eq!(got, N, "every message must arrive across the key rotations");

    let sstats = server.stats().await.unwrap();
    assert_eq!(
        sstats.recv_undecrypt, 0,
        "key rotation must not break decryption"
    );
    assert!(
        sstats.recv_km >= 1,
        "the receiver should have seen rotation KMREQs"
    );
    assert_eq!(sstats.rcv_km_state, KmState::Secured);

    let cstats = caller.stats().await.unwrap();
    assert!(
        cstats.sent_km >= 1,
        "the sender should have announced at least one key rotation, got {}",
        cstats.sent_km
    );
}

#[tokio::test]
async fn peer_error_unblocks_writer_once() {
    use crate::conn::Error;
    let (a, b) = loopback_pair().await;

    // b reports an unrecoverable processing error to a (UMSG_PEERERROR).
    b.send_peer_error(crate::errors::PEER_ERROR_FILE_SYSTEM)
        .await;

    // Wait until a has processed it (its stats reflect the peer error code).
    let mut seen = false;
    for _ in 0..200 {
        if let Some(s) = a.stats().await
            && s.peer_error_code == crate::errors::PEER_ERROR_FILE_SYSTEM
        {
            seen = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(seen, "a should have recorded the peer error code");

    // a's next write surfaces the error exactly once; the following write proceeds.
    assert!(
        matches!(a.write(b"x").await, Err(Error::PeerError)),
        "the peer error must unblock the next write once"
    );
    assert!(a.write(b"y").await.is_ok(), "the error is one-shot");
}

/// A valid live-mode CONCLUSION extension matching a default-config listener
/// (message mode, "live" congestion, current SRT version via `apply`).
fn live_ext() -> ConclusionExt {
    ConclusionExt {
        recv_latency: 120,
        send_latency: 120,
        srt_flags: 0, // 0 → DEFAULT_FLAGS (message mode + TSBPD + REXMIT + ...)
        stream_id: None,
        congestion: Some("live".to_string()),
        filter: None,
        group: None,
        km: None,
    }
}

/// Binds a listener with `cfg` and accepts in a loop on a detached task, holding
/// accepted connections alive. A clean rejection never tears the loop down, so a
/// rogue caller can't stop the listener serving subsequent ones.
async fn spawn_listening(cfg: Config) -> SocketAddr {
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg).unwrap();
    let laddr = listener.local_addr();
    tokio::spawn(async move {
        let mut conns = Vec::new();
        while let Ok(c) = listener.accept().await {
            conns.push(c);
        }
    });
    laddr
}

/// A minimal raw handshake client: it drives INDUCTION to capture the SYN cookie,
/// then can send arbitrary (including malformed) CONCLUSIONs — something the
/// high-level [`dial`] never does, since it always builds a well-formed one.
struct RawClient {
    sock: UdpSocket,
    laddr: SocketAddr,
    info: ConnInfo,
    cookie: u32,
}

impl RawClient {
    /// Binds a client and completes INDUCTION, capturing the SYN cookie.
    async fn induct(laddr: SocketAddr, mss: u32) -> RawClient {
        let sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
        let info = ConnInfo {
            socket_id: 0xCAFE_F00D,
            isn: 0x0010_0000,
            mss,
            fc: 25600,
        };
        let induction = build_induction(info, Some(laddr));
        sock.send_to(&induction.marshal_to(), laddr).await.unwrap();
        let resp = recv_handshake(&sock).await.expect("induction response");
        RawClient {
            sock,
            laddr,
            info,
            cookie: resp.syn_cookie,
        }
    }

    /// Sends a (well-formed) CONCLUSION from `ext`, returning the response, if any.
    async fn conclude(&self, ext: &ConclusionExt) -> Option<CifHandshake> {
        let c = build_conclusion(self.info, self.cookie, ext, Some(self.laddr));
        self.send_raw(&c).await
    }

    /// Sends a pre-built CONCLUSION packet, returning the response, if any.
    async fn send_raw(&self, pkt: &Packet) -> Option<CifHandshake> {
        self.sock
            .send_to(&pkt.marshal_to(), self.laddr)
            .await
            .unwrap();
        recv_handshake(&self.sock).await
    }
}

/// Receives the next *handshake* control packet (skipping data/keepalives from an
/// accepted connection), or `None` if none arrives within 500 ms.
async fn recv_handshake(sock: &UdpSocket) -> Option<CifHandshake> {
    let mut buf = [0u8; 1500];
    while let Ok((n, _)) =
        tokio::time::timeout(Duration::from_millis(500), sock.recv_from(&mut buf))
            .await
            .ok()?
    {
        let Ok(pkt) = Packet::parse(&buf[..n], None) else {
            continue;
        };
        // Skip data/keepalives from a spawned conn; only return handshakes.
        if pkt.header.control().map(|c| c.control_type) == Some(CtrlType::HANDSHAKE)
            && let Ok(hs) = pkt.unmarshal_cif::<CifHandshake>()
        {
            return Some(hs);
        }
    }
    None
}

/// Builds a valid CONCLUSION, applies `mutate` to its CIF, and re-marshals it into
/// a fresh handshake packet (destination socket 0, so the mux routes it to the
/// handshake channel). For v5 CONCLUSIONs the extension field is recomputed on
/// marshal from the extensions present, so removing/adding extensions is honoured.
fn craft_conclusion(
    client: &RawClient,
    mutate: impl FnOnce(&mut CifHandshake),
) -> Packet {
    let ext = live_ext();
    let base = build_conclusion(client.info, client.cookie, &ext, Some(client.laddr));
    let mut hs = base.unmarshal_cif::<CifHandshake>().unwrap();
    mutate(&mut hs);
    let mut pkt = Packet::new_control(Some(client.laddr), CtrlType::HANDSHAKE, 0, 0);
    pkt.marshal_cif(&hs).unwrap();
    pkt
}

#[tokio::test]
async fn conclusion_missing_extensions_rejected_rogue() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    // Strip every extension → ExtensionField marshals to 0 (gate 3).
    let pkt = craft_conclusion(&client, |hs| {
        hs.hs = None;
        hs.km = None;
        hs.stream_id = None;
        hs.congestion = None;
        hs.filter = None;
        hs.group = None;
    });
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);
}

#[tokio::test]
async fn conclusion_bad_version_rejected() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| hs.version = 3);
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_VERSION.0);
}

#[tokio::test]
async fn conclusion_mss_too_small_rejected_rogue() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| hs.max_transmission_unit_size = 50);
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);
}

#[tokio::test]
async fn conclusion_flow_window_too_small_rejected_rogue() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    // FC < 2 (gate 7). FC, unlike ISN, is not masked on the wire, so this gate is
    // actually reachable — and was previously missing in surto.
    let pkt = craft_conclusion(&client, |hs| hs.max_flow_window_size = 1);
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);
}

#[tokio::test]
async fn conclusion_group_ext_rejected_when_bonding_disabled() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| {
        hs.group = Some(GroupExtension {
            group_id: 7,
            group_type: 1, // broadcast
            group_flags: 0,
            group_weight: 0,
        });
    });
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_GROUP.0);
}

#[tokio::test]
async fn conclusion_bad_cookie_silently_dropped() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    // A CONCLUSION whose cookie doesn't verify is dropped without any reply — no
    // reflection toward an unverified (possibly spoofed) source.
    let bad = RawClient {
        cookie: client.cookie ^ 0xFFFF_FFFF,
        sock: client.sock,
        laddr: client.laddr,
        info: client.info,
    };
    let resp = bad.conclude(&live_ext()).await;
    assert!(
        resp.is_none(),
        "an unverified cookie must produce no response"
    );
}

#[tokio::test]
async fn rogue_conclusion_does_not_kill_accept() {
    // A rejected rogue CONCLUSION must not tear down the listener: a well-formed
    // dial right after must still connect. (Guards the G2 fix — a rejection now
    // continues the accept loop instead of returning a fatal error.)
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;
    let laddr = spawn_listening(cfg.clone()).await;

    // Rogue: FC < 2 → rejected.
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| hs.max_flow_window_size = 1);
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);

    // The listener is still serving: a normal dial succeeds.
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect("listener must keep serving after a rejection");
    caller.write(b"after rogue").await.unwrap();
}

#[tokio::test]
async fn duplicate_conclusion_resends_cached_response() {
    // The first CONCLUSION response may be lost; a retransmitted CONCLUSION must
    // get the SAME cached response back (proving no second connection was minted —
    // a fresh conn would carry a different, randomly generated listener socket ID).
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;

    let resp1 = client
        .conclude(&live_ext())
        .await
        .expect("first conclusion response");
    assert_eq!(
        resp1.handshake_type,
        crate::packet::HandshakeType::CONCLUSION
    );

    let resp2 = client
        .conclude(&live_ext())
        .await
        .expect("resent conclusion response");
    assert_eq!(
        resp1.srt_socket_id, resp2.srt_socket_id,
        "a duplicate CONCLUSION must resend the cached response, not mint a new conn"
    );
}

#[tokio::test]
async fn conclusion_negotiates_mss_in_response() {
    // The response carries the negotiated MSS (min of caller and listener).
    let mut cfg = default_config();
    cfg.mss = 1500;
    let laddr = spawn_listening(cfg).await;
    let client = RawClient::induct(laddr, 1200).await; // caller MSS 1200 < listener 1500
    let resp = client
        .conclude(&live_ext())
        .await
        .expect("conclusion response");
    assert_eq!(
        resp.handshake_type,
        crate::packet::HandshakeType::CONCLUSION
    );
    assert_eq!(
        resp.max_transmission_unit_size, 1200,
        "response MSS must be min(caller, listener)"
    );
}

#[tokio::test]
async fn congestion_mismatch_rejected() {
    // Differ ONLY on congestion: both stay in message mode (so the message-API
    // gate, which precedes congestion, passes) but the caller advertises "file"
    // congestion against a "live" listener.
    let mut lcfg = default_config();
    lcfg.congestion = Some(CongestionType::Live);
    lcfg.message_api = Some(true);
    let mut ccfg = default_config();
    ccfg.congestion = Some(CongestionType::File);
    ccfg.message_api = Some(true);
    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_CONGESTION.0),
        "expected CONGESTION rejection, got {err:?}"
    );
}

#[tokio::test]
async fn min_version_rejected() {
    // Listener requires a higher SRT version than the caller advertises.
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;
    lcfg.min_version = 0x02_00_00; // 2.0.0 > caller's 1.5.3
    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File;
    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_VERSION.0),
        "expected VERSION rejection, got {err:?}"
    );
}

#[tokio::test]
async fn message_api_mismatch_rejected() {
    // Caller in stream mode (FlagStream) but listener in message mode → mismatch.
    let mut lcfg = default_config();
    lcfg.message_api = Some(true);
    let mut ccfg = default_config();
    ccfg.message_api = Some(false); // stream mode, but still "live" congestion
    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_MESSAGE_API.0),
        "expected MESSAGE_API rejection, got {err:?}"
    );
}

#[tokio::test]
async fn fec_incompatible_rejected() {
    // Both sides configure FEC, but with mismatched column counts → REJ_FILTER.
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;
    lcfg.packet_filter = "fec,cols:20,rows:5".to_string();
    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File;
    ccfg.packet_filter = "fec,cols:10,rows:5".to_string();
    let err = dial_rejected(ccfg, lcfg).await;
    assert!(
        matches!(err, HandshakeError::Rejected(c) if c == REJ_FILTER.0),
        "expected FILTER rejection, got {err:?}"
    );
}

#[tokio::test]
async fn fec_caller_adopts_listener_filter() {
    // Caller configures no filter; the listener has one. Both must end up agreeing
    // on the listener's filter (the dialer adopts the echoed filter) — the dial
    // succeeds and data flows over the negotiated pipeline.
    let mut lcfg = default_config();
    lcfg.trans_type = TransType::File;
    lcfg.packet_filter = "fec,cols:10,rows:5".to_string();
    let mut ccfg = default_config();
    ccfg.trans_type = TransType::File; // no packet_filter

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();
    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &ccfg))
        .await
        .expect("dial timed out")
        .expect("dial should succeed and adopt the listener filter");
    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    caller.write(b"fec-negotiated payload").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"fec-negotiated payload");
}

#[test]
fn negotiate_filter_cases() {
    // No peer filter → keep local.
    assert_eq!(
        negotiate_filter("fec,cols:10", None).unwrap(),
        "fec,cols:10"
    );
    assert_eq!(negotiate_filter("", None).unwrap(), "");
    // Peer filter, no local → adopt peer.
    assert_eq!(
        negotiate_filter("", Some("fec,cols:10")).unwrap(),
        "fec,cols:10"
    );
    // Both present + compatible → adopt peer (the agreed value).
    assert_eq!(
        negotiate_filter("fec,cols:10,rows:5", Some("fec,cols:10,rows:5")).unwrap(),
        "fec,cols:10,rows:5"
    );
    // Both present + incompatible → error.
    assert!(negotiate_filter("fec,cols:10", Some("fec,cols:20")).is_err());
    // Untrusted peer filter is validated even with NO local filter (H1): an
    // out-of-bounds config is rejected at the gate, never adopted into a huge alloc.
    assert!(negotiate_filter("", Some("fec,cols:1000000,rows:2")).is_err());
}

/// Builds a valid Key Material extension for `passphrase` and key slot, mirroring
/// what a caller ships in its CONCLUSION KMREQ.
fn build_km(passphrase: &str, key: PacketEncryption) -> CifKeyMaterial {
    let ctx = Context::new(16).expect("crypto ctx");
    let mut km = CifKeyMaterial::default();
    ctx.marshal_km(&mut km, passphrase, key)
        .expect("marshal km");
    km
}

#[tokio::test]
async fn conclusion_huge_filter_rejected() {
    // A peer advertising an out-of-bounds FEC filter (cols beyond the wire /
    // allocation limit) is rejected at the gate — not adopted into a huge alloc.
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| {
        hs.filter = Some("fec,cols:1000000,rows:2".to_string());
    });
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_FILTER.0);
}

#[tokio::test]
async fn conclusion_old_srt_version_rejected_rogue() {
    // A pre-HSv5 SRT version (< 1.3.0) is rejected with REJ_ROGUE — NOT the
    // REJ_VERSION used by the separate MinVersion gate (guards the label-flip risk).
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| {
        if let Some(h) = hs.hs.as_mut() {
            h.srt_version = 0x01_02_07; // 1.2.7
        }
    });
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);
}

#[tokio::test]
async fn conclusion_mss_too_large_rejected_rogue() {
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| hs.max_transmission_unit_size = 1600);
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_ROGUE.0);
}

#[tokio::test]
async fn conclusion_group_balancing_rejected_even_when_bonding_enabled() {
    // With group_connect ENABLED the first disjunct is false, so this exercises the
    // GroupBalancing-specific reject (the unimplemented mode is always refused).
    let mut cfg = default_config();
    cfg.group_connect = true;
    let laddr = spawn_listening(cfg).await;
    let client = RawClient::induct(laddr, 1500).await;
    let pkt = craft_conclusion(&client, |hs| {
        hs.group = Some(GroupExtension {
            group_id: 9,
            group_type: 3, // GroupBalancing (unimplemented)
            group_flags: 0,
            group_weight: 0,
        });
    });
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_GROUP.0);
}

#[tokio::test]
async fn conclusion_km_only_caller_accepted() {
    // A caller that sends KMREQ but NO HSREQ is valid: ExtensionField is non-zero
    // (KM bit), the version-floor gates are skipped, and it defaults to message
    // mode. Guards the most under-tested reachable control-flow shape.
    let mut cfg = default_config();
    cfg.passphrase = "km-only-passphrase".to_string();
    let laddr = spawn_listening(cfg).await;
    let client = RawClient::induct(laddr, 1500).await;
    let km = build_km("km-only-passphrase", PacketEncryption::Even);
    let pkt = craft_conclusion(&client, move |hs| {
        hs.hs = None; // no HSREQ
        hs.km = Some(km); // KMREQ only
    });
    let resp = client.send_raw(&pkt).await.expect("a conclusion response");
    assert_eq!(
        resp.handshake_type,
        crate::packet::HandshakeType::CONCLUSION,
        "a KM-only caller (no HSREQ) must be accepted"
    );
}

#[tokio::test]
async fn conclusion_both_key_rejected() {
    // Both key slots cannot serve as the single active send key.
    let mut cfg = default_config();
    cfg.passphrase = "both-key-passphrase!".to_string();
    let laddr = spawn_listening(cfg).await;
    let client = RawClient::induct(laddr, 1500).await;
    let km = build_km("both-key-passphrase!", PacketEncryption::Both);
    let pkt = craft_conclusion(&client, move |hs| hs.km = Some(km));
    let resp = client.send_raw(&pkt).await.expect("a rejection response");
    assert_eq!(resp.handshake_type.value(), REJ_BAD_SECRET.0);
}

#[tokio::test]
async fn hsrsp_clears_rexmit_when_peer_omits_it() {
    // Gate 19: the listener clears REXMIT in its HSRSP when the caller didn't set
    // it (capability negotiation).
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;
    let mut ext = live_ext();
    // Message mode (no STREAM) so gate 8 passes; deliberately omit REXMIT.
    ext.srt_flags =
        flags::TSBPD_SEND | flags::TSBPD_RECV | flags::TLPKTDROP | flags::PERIODIC_NAK;
    let resp = client.conclude(&ext).await.expect("a conclusion response");
    let rsp_flags = resp.hs.expect("HSRSP extension").srt_flags;
    assert_eq!(
        rsp_flags & flags::REXMIT,
        0,
        "REXMIT must be cleared when the peer omits it"
    );
}

#[tokio::test]
async fn hsrsp_keeps_stream_flag_in_stream_mode() {
    // The listener advertises its own stream mode in HSRSP.
    let mut cfg = default_config();
    cfg.message_api = Some(false); // stream / byte mode
    let laddr = spawn_listening(cfg).await;
    let client = RawClient::induct(laddr, 1500).await;
    let mut ext = live_ext();
    // Caller must also be in stream mode (STREAM set) to pass the message-API gate.
    ext.srt_flags = flags::TSBPD_SEND
        | flags::TSBPD_RECV
        | flags::TLPKTDROP
        | flags::PERIODIC_NAK
        | flags::REXMIT
        | flags::STREAM;
    let resp = client.conclude(&ext).await.expect("a conclusion response");
    let rsp_flags = resp.hs.expect("HSRSP extension").srt_flags;
    assert_ne!(
        rsp_flags & flags::STREAM,
        0,
        "HSRSP must keep STREAM in stream mode"
    );
}

#[tokio::test]
async fn rejection_not_cached_allows_later_success() {
    // A rejected CONCLUSION must NOT poison the cache: a later valid CONCLUSION with
    // the same caller socket ID must still establish a real connection (only
    // successful responses are cached).
    let laddr = spawn_listening(default_config()).await;
    let client = RawClient::induct(laddr, 1500).await;

    let rogue = craft_conclusion(&client, |hs| hs.max_flow_window_size = 1);
    let r1 = client.send_raw(&rogue).await.expect("a rejection response");
    assert_eq!(r1.handshake_type.value(), REJ_ROGUE.0);

    let r2 = client
        .conclude(&live_ext())
        .await
        .expect("a conclusion response");
    assert_eq!(
        r2.handshake_type,
        crate::packet::HandshakeType::CONCLUSION,
        "a rejected CONCLUSION must not be cached as a response for the same socket ID"
    );
}

#[tokio::test]
async fn edge_sockopt_and_state_roundtrip() {
    use crate::conn::{ConnState, EVENT_OUT, SockOpt, SockOptValue};

    let (a, b) = loopback_pair().await;

    // ConnState query and poll events over the channel.
    assert_eq!(a.state().await, ConnState::Connected);
    assert_eq!(a.events().await & EVENT_OUT, EVENT_OUT);

    // StreamId is answered locally from the cached value (empty in loopback_pair).
    assert_eq!(
        a.get_option(SockOpt::StreamId).await.unwrap(),
        SockOptValue::Str(String::new())
    );

    // Mid-stream MaxBW set/get round-trip through the driver.
    a.set_option(SockOpt::MaxBw, SockOptValue::I64(3_000_000))
        .await
        .unwrap();
    assert_eq!(
        a.get_option(SockOpt::MaxBw).await.unwrap(),
        SockOptValue::I64(3_000_000)
    );

    // A read-only option is rejected at the edge too.
    assert!(
        a.set_option(SockOpt::Rtt, SockOptValue::I64(1))
            .await
            .is_err()
    );

    drop(b);
}

#[tokio::test]
async fn edge_write_msg_ctrl_carries_read_metadata() {
    use crate::msgctrl::MsgCtrl;

    let (a, b) = loopback_pair().await;

    a.write_msg_ctrl(b"payload", MsgCtrl::live()).await.unwrap();
    let (data, ctrl) = tokio::time::timeout(Duration::from_secs(2), b.read_msg_ctrl())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(data, b"payload");
    // The first delivered packet of the message carries its sequence/message no.
    assert_eq!(ctrl.pkt_seq, 0);
    assert_eq!(ctrl.boundary, crate::packet::PacketPosition::Single as i32);
}

#[tokio::test]
async fn edge_extended_interval_and_onstats_callback() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (a, b) = loopback_pair().await;

    // A fast periodic stats callback fires on its cadence (poll_stats every tick).
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_cb = hits.clone();
    let cb: Box<dyn FnMut(Stats) + Send> = Box::new(move |_s: Stats| {
        hits_cb.fetch_add(1, Ordering::Relaxed);
    });
    a.on_stats(Some(Duration::from_millis(30)), Some(cb)).await;

    // Move some counters.
    a.write(b"telemetry").await.unwrap();
    let _ = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read timed out");

    // Give the 30 ms cadence several windows to fire.
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert!(hits.load(Ordering::Relaxed) >= 1, "on_stats callback fired");

    // Extended + interval stats round-trip over the ctrl channel.
    let ext = a.extended_stats(false).await.expect("extended stats");
    assert!(ext.base.sent_packets >= 1, "sent at least one packet");
    let _ = a.stats_interval().await.expect("interval stats");

    // Unregistering is a no-op-safe path.
    a.on_stats(None, None).await;
}

/// A file/stream-mode config for rendezvous tests (TSBPD off → immediate
/// delivery, so the loopback pair doesn't depend on cross-clock TSBPD timing).
fn rdv_config() -> Config {
    let mut c = default_config();
    c.trans_type = TransType::File;
    c.conn_timeout = Duration::from_secs(5);
    c
}

/// Connects two loopback peers using simultaneous rendezvous handshakes.
async fn rendezvous_pair(cfg: Config) -> (Conn, Conn) {
    let sock_a = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let sock_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let addr_a = sock_a.local_addr().unwrap();
    let addr_b = sock_b.local_addr().unwrap();

    let cfg_a = cfg.clone();
    let cfg_b = cfg;
    let ta = tokio::spawn(async move { dial_rendezvous(sock_a, addr_b, &cfg_a).await });
    let tb = tokio::spawn(async move { dial_rendezvous(sock_b, addr_a, &cfg_b).await });

    let a = tokio::time::timeout(Duration::from_secs(8), ta)
        .await
        .expect("A timed out")
        .unwrap()
        .expect("rendezvous A failed");
    let b = tokio::time::timeout(Duration::from_secs(8), tb)
        .await
        .expect("B timed out")
        .unwrap()
        .expect("rendezvous B failed");
    (a, b)
}

#[tokio::test]
async fn rendezvous_basic_bidirectional() {
    let (a, b) = rendezvous_pair(rdv_config()).await;

    a.write(b"hello from A").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read B timed out")
        .expect("B closed");
    assert_eq!(got, b"hello from A");

    b.write(b"hello from B").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), a.read())
        .await
        .expect("read A timed out")
        .expect("A closed");
    assert_eq!(got, b"hello from B");
}

#[tokio::test]
async fn rendezvous_encrypted() {
    let mut cfg = rdv_config();
    cfg.passphrase = "rendezvous-secret-key".into();

    let (a, b) = rendezvous_pair(cfg).await;

    let payload = b"encrypted rendezvous data";
    a.write(payload).await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read timed out")
        .expect("B closed");
    assert_eq!(got, payload);

    // Both ends established a secured link (one became INITIATOR via the cookie
    // contest, the other RESPONDER), with no undecryptable packets. The KM-state
    // assertions make the round-trip non-vacuous: a both-sides-cleartext
    // regression would flip these to Unsecured rather than silently pass.
    let sa = a.stats().await.expect("A stats");
    let sb = b.stats().await.expect("B stats");
    assert_eq!(sa.snd_km_state, KmState::Secured, "A snd KM not secured");
    assert_eq!(sa.rcv_km_state, KmState::Secured, "A rcv KM not secured");
    assert_eq!(sb.snd_km_state, KmState::Secured, "B snd KM not secured");
    assert_eq!(sb.rcv_km_state, KmState::Secured, "B rcv KM not secured");
    assert_eq!(sa.recv_undecrypt, 0, "A undecrypt");
    assert_eq!(sb.recv_undecrypt, 0, "B undecrypt");
}

#[tokio::test]
async fn rendezvous_file_bulk() {
    let (a, b) = rendezvous_pair(rdv_config()).await;

    let payload: Vec<u8> = b"file-data".iter().copied().cycle().take(9 * 100).collect();
    a.write(&payload).await.unwrap();

    // Stream mode may coalesce/split; read until the full payload arrives.
    let mut got = Vec::new();
    while got.len() < payload.len() {
        let chunk = tokio::time::timeout(Duration::from_secs(2), b.read())
            .await
            .expect("read timed out")
            .expect("B closed");
        got.extend_from_slice(&chunk);
    }
    assert_eq!(got, payload);
}

#[tokio::test]
async fn rendezvous_stream_id_propagates() {
    let mut cfg = rdv_config();
    cfg.stream_id = "rendezvous/stream".into();

    let (a, b) = rendezvous_pair(cfg).await;
    // Each side reports its own advertised stream id (same config, so both match).
    assert_eq!(a.stream_id(), "rendezvous/stream");
    assert_eq!(b.stream_id(), "rendezvous/stream");
}

#[tokio::test]
async fn rendezvous_timeout_on_dead_peer() {
    let mut cfg = rdv_config();
    cfg.conn_timeout = Duration::from_millis(500);

    let sock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    // A peer that never answers (nothing bound to receive/respond).
    let dead: SocketAddr = "127.0.0.1:9".parse().unwrap();

    let start = std::time::Instant::now();
    let err = dial_rendezvous(sock, dead, &cfg).await.unwrap_err();
    let elapsed = start.elapsed();

    assert!(matches!(err, HandshakeError::Timeout), "got {err:?}");
    assert!(
        elapsed >= Duration::from_millis(400) && elapsed < Duration::from_secs(2),
        "timeout took {elapsed:?}, expected ~500ms"
    );
}

#[tokio::test]
async fn rendezvous_filter_mismatch_rejected() {
    // Rendezvous requires an exact FEC filter match.
    let mut cfg_a = rdv_config();
    cfg_a.packet_filter = "fec,cols:10".into();
    let mut cfg_b = rdv_config();
    cfg_b.packet_filter = "fec,cols:8".into();

    let sock_a = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let sock_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let addr_a = sock_a.local_addr().unwrap();
    let addr_b = sock_b.local_addr().unwrap();

    let ta = tokio::spawn(async move { dial_rendezvous(sock_a, addr_b, &cfg_a).await });
    let tb = tokio::spawn(async move { dial_rendezvous(sock_b, addr_a, &cfg_b).await });

    let ra = tokio::time::timeout(Duration::from_secs(8), ta)
        .await
        .expect("A hung")
        .unwrap();
    let rb = tokio::time::timeout(Duration::from_secs(8), tb)
        .await
        .expect("B hung")
        .unwrap();

    // Both sides deterministically reject the mismatched filter at connect time.
    let rejected = |r: &Result<Conn, HandshakeError>| matches!(r, Err(HandshakeError::Rejected(code)) if *code == crate::errors::REJ_FILTER.0);
    assert!(
        rejected(&ra) && rejected(&rb),
        "expected both sides to reject with REJ_FILTER; got A={ra:?} B={rb:?}"
    );
}

#[tokio::test]
async fn rendezvous_encrypted_gcm() {
    // GCM exercises the RESPONDER's mode adoption: it creates a CTR-default
    // Context and adopts GCM from the peer's KM during unmarshal_km.
    let mut cfg = rdv_config();
    cfg.passphrase = "rendezvous-secret-key".into();
    cfg.crypto_mode = CRYPTO_MODE_GCM;

    let (a, b) = rendezvous_pair(cfg).await;

    let payload = b"encrypted rendezvous data (gcm)";
    a.write(payload).await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), b.read())
        .await
        .expect("read timed out")
        .expect("B closed");
    assert_eq!(got, payload);

    let sa = a.stats().await.expect("A stats");
    let sb = b.stats().await.expect("B stats");
    assert_eq!(sa.snd_km_state, KmState::Secured, "A snd KM not secured");
    assert_eq!(sb.rcv_km_state, KmState::Secured, "B rcv KM not secured");
    assert_eq!(sa.recv_undecrypt, 0, "A undecrypt");
    assert_eq!(sb.recv_undecrypt, 0, "B undecrypt");
}

#[tokio::test]
async fn rendezvous_mismatched_passphrase_fails() {
    // Distinct passphrases: the RESPONDER's KM unwrap fails, so it never sends a
    // valid KMRSP and the INITIATOR times out — neither side connects.
    let mut cfg_a = rdv_config();
    cfg_a.passphrase = "rendezvous-secret-aaaa".into();
    cfg_a.conn_timeout = Duration::from_secs(1);
    let mut cfg_b = rdv_config();
    cfg_b.passphrase = "rendezvous-secret-bbbb".into();
    cfg_b.conn_timeout = Duration::from_secs(1);

    let sock_a = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let sock_b = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let addr_a = sock_a.local_addr().unwrap();
    let addr_b = sock_b.local_addr().unwrap();

    let ta = tokio::spawn(async move { dial_rendezvous(sock_a, addr_b, &cfg_a).await });
    let tb = tokio::spawn(async move { dial_rendezvous(sock_b, addr_a, &cfg_b).await });

    let ra = tokio::time::timeout(Duration::from_secs(5), ta)
        .await
        .expect("A hung")
        .unwrap();
    let rb = tokio::time::timeout(Duration::from_secs(5), tb)
        .await
        .expect("B hung")
        .unwrap();
    assert!(
        ra.is_err(),
        "A should not connect with a mismatched passphrase: {ra:?}"
    );
    assert!(
        rb.is_err(),
        "B should not connect with a mismatched passphrase: {rb:?}"
    );
}

#[tokio::test]
async fn rendezvous_live_roundtrip() {
    // Live mode (default): exercises build_connection's TSBPD path end-to-end
    // (the only rendezvous payload round-trip through seed_tsbpd_base).
    let mut cfg = default_config();
    cfg.conn_timeout = Duration::from_secs(5);

    let (a, b) = rendezvous_pair(cfg).await;
    a.write(b"live rendezvous payload").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(3), b.read())
        .await
        .expect("read timed out")
        .expect("B closed");
    assert_eq!(got, b"live rendezvous payload");
}

/// A broadcast group of two links to one listener-group deduplicates: each
/// payload is sent on both links (one shared sequence space, coordinated at dial)
/// and the receiver delivers it exactly once. Exercises the full path — dialer
/// group-ext send, listener echo, ISN coordination, per-member receive tasks,
/// and wrap-aware seq dedup.
#[tokio::test]
async fn group_broadcast_dedups_across_links() {
    let mut lcfg = default_config();
    lcfg.group_connect = true; // accept grouped callers
    let ccfg = default_config();

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();

    // Receiver side: accept two grouped connections into a broadcast group.
    let accept = tokio::spawn(async move {
        let group = Group::new(GroupMode::Broadcast);
        for token in 0..2 {
            let conn = listener.accept().await.expect("accept");
            group.add_conn(conn, token, 100).await.expect("add_conn");
        }
        (group, listener)
    });

    // Sender side: a broadcast group dialing both links to the same listener.
    let group_a = Group::new(GroupMode::Broadcast);
    let laddr_s = laddr.to_string();
    tokio::time::timeout(
        Duration::from_secs(3),
        group_a.connect(&laddr_s, &ccfg, 1, 100),
    )
    .await
    .expect("connect 1 timed out")
    .expect("connect 1");
    tokio::time::timeout(
        Duration::from_secs(3),
        group_a.connect(&laddr_s, &ccfg, 2, 100),
    )
    .await
    .expect("connect 2 timed out")
    .expect("connect 2");

    let (group_b, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap();

    // Send ten distinct messages on the group; the receiver must deliver each
    // exactly once, in order, despite arriving on both links.
    for i in 0..10u8 {
        group_a.write(&[i, i, i, i]).await.expect("group write");
    }
    // Read until a short timeout: returns the 10 unique payloads, and the
    // trailing read also drains+dedups the duplicate copies that arrived on the
    // second link (dedup is lazy — duplicates are only counted when pulled).
    let mut got = Vec::new();
    loop {
        match tokio::time::timeout(Duration::from_millis(800), group_b.read()).await {
            Ok(Some(msg)) => got.push(msg[0]),
            Ok(None) => break, // group closed
            Err(_) => break,   // no more unique messages (duplicates drained)
        }
    }
    assert_eq!(got, (0..10u8).collect::<Vec<_>>(), "deduped, in order");

    let sa = group_a.stats();
    assert_eq!(sa.sent_packets, 20, "10 messages × 2 links");
    let sb = group_b.stats();
    assert_eq!(sb.recv_packets, 10, "10 delivered after dedup");
    assert_eq!(sb.recv_dedups, 10, "the 10 duplicate copies were dropped");
    assert_eq!(group_b.members().len(), 2);
    assert!(
        group_b
            .members()
            .iter()
            .all(|m| m.member_state == MemberStatus::Running),
        "both receiver members running"
    );

    group_a.close().await;
    group_b.close().await;
}

/// A grouped dial to a listener that does not accept groups is rejected: the
/// dialer now advertises the group handshake extension, so the listener's
/// REJ_GROUP gate fires and `connect` fails (end-to-end group negotiation).
#[tokio::test]
async fn group_connect_rejected_when_listener_disallows_groups() {
    let lcfg = default_config(); // group_connect defaults to false
    let ccfg = default_config();

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();
    // Keep accepting (it should never yield a connection here).
    tokio::spawn(async move { while listener.accept().await.is_ok() {} });

    let group = Group::new(GroupMode::Broadcast);
    let res = tokio::time::timeout(
        Duration::from_secs(2),
        group.connect(&laddr.to_string(), &ccfg, 1, 100),
    )
    .await
    .expect("connect did not resolve");
    assert!(
        res.is_err(),
        "grouped connect must be rejected by a non-group listener"
    );
    assert!(
        group.members().is_empty(),
        "no member added on a rejected connect"
    );
}

/// A receive-only group returns `None` from `read()` once the peer closes the
/// only link (regression for SB-1: the recv task must mark the member broken on
/// a clean EOS so `all_broken()` lets `read()` return instead of looping).
#[tokio::test]
async fn group_read_returns_none_after_peer_close() {
    let mut lcfg = default_config();
    lcfg.group_connect = true;
    let ccfg = default_config();

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();

    let accept = tokio::spawn(async move {
        let g = Group::new(GroupMode::Broadcast);
        let c = listener.accept().await.expect("accept");
        g.add_conn(c, 1, 100).await.expect("add_conn");
        (g, listener)
    });

    let group_a = Group::new(GroupMode::Broadcast);
    group_a
        .connect(&laddr.to_string(), &ccfg, 1, 100)
        .await
        .expect("connect");
    let (group_b, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .unwrap()
        .unwrap();

    group_a.write(b"hi").await.expect("write");
    let got = tokio::time::timeout(Duration::from_secs(2), group_b.read())
        .await
        .expect("read timed out")
        .expect("group closed early");
    assert_eq!(got, b"hi");

    // Peer closes; the receive-only group must observe EOS and return None
    // rather than hanging forever.
    group_a.close().await;
    let eos = tokio::time::timeout(Duration::from_secs(3), group_b.read())
        .await
        .expect("read hung after peer close");
    assert_eq!(eos, None, "read must return None once all peers closed");
    group_b.close().await;
}

/// A reader parked in `Group::read()` wakes and returns `None` when the group is
/// closed (regression for SB-2: close() must wake a parked reader; recv tasks are
/// aborted, so a Broken signal is not guaranteed to arrive).
#[tokio::test]
async fn group_read_unblocks_on_close() {
    use std::sync::Arc;
    let group = Arc::new(Group::new(GroupMode::Broadcast));
    let g = group.clone();
    let reader = tokio::spawn(async move { g.read().await });
    tokio::time::sleep(Duration::from_millis(100)).await; // let the reader park
    group.close().await;
    let r = tokio::time::timeout(Duration::from_secs(2), reader)
        .await
        .expect("reader hung after close")
        .unwrap();
    assert_eq!(
        r, None,
        "a parked read must return None when the group closes"
    );
}

/// A broadcast group keeps delivering when one link is lost: it writes on both
/// links, and after one peer link is closed it breaks that member on the next
/// write and continues on the survivor. The receiver still gets every message.
#[tokio::test]
async fn group_broadcast_survives_link_loss() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let mut lcfg = default_config();
    lcfg.group_connect = true;
    let ccfg = default_config();

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();

    let (rx_tx, mut rx_rx) = tokio::sync::mpsc::channel::<(usize, u8)>(64);
    let accept = tokio::spawn(async move {
        let mut conns: Vec<Arc<Conn>> = Vec::new();
        for _ in 0..2 {
            conns.push(Arc::new(listener.accept().await.expect("accept")));
        }
        for (idx, c) in conns.iter().cloned().enumerate() {
            let tx = rx_tx.clone();
            tokio::spawn(async move {
                while let Some(msg) = c.read().await {
                    if tx.send((idx, msg[0])).await.is_err() {
                        break;
                    }
                }
            });
        }
        (conns, listener)
    });

    let group_a = Group::new(GroupMode::Broadcast);
    let laddr_s = laddr.to_string();
    group_a
        .connect(&laddr_s, &ccfg, 1, 100)
        .await
        .expect("connect 1");
    group_a
        .connect(&laddr_s, &ccfg, 2, 100)
        .await
        .expect("connect 2");

    let (b_conns, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap();

    // Both links carry the first five messages.
    for i in 0..5u8 {
        group_a.write(&[i, i, i, i]).await.expect("write phase 1");
    }
    let mut got: BTreeSet<u8> = BTreeSet::new();
    for _ in 0..10 {
        // 5 messages × 2 links
        let (_idx, v) = tokio::time::timeout(Duration::from_secs(2), rx_rx.recv())
            .await
            .expect("phase-1 recv timed out")
            .expect("receiver closed");
        got.insert(v);
    }

    // Drop one link; the group breaks it on the next write and continues on the
    // survivor.
    b_conns[0].close().await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    for i in 5..10u8 {
        group_a
            .write(&[i, i, i, i])
            .await
            .expect("write after link loss");
    }
    while let Ok(Some((_idx, v))) =
        tokio::time::timeout(Duration::from_millis(800), rx_rx.recv()).await
    {
        got.insert(v);
    }
    for i in 0..10u8 {
        assert!(
            got.contains(&i),
            "message {i} lost after a link dropped (got {got:?})"
        );
    }
    group_a.close().await;
}

/// A backup group sends on one active (highest-weight) link; when that link is
/// lost the group fails over to the standby, replaying the sender buffer so the
/// stream continues without loss. The receiver side holds the two links as raw
/// conns (so the test can deterministically kill the active one and observe the
/// failover at the value level).
#[tokio::test]
async fn group_backup_fails_over_with_replay() {
    use std::collections::BTreeSet;
    use std::sync::Arc;

    let mut lcfg = default_config();
    lcfg.group_connect = true;
    let ccfg = default_config();

    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, lcfg).unwrap();
    let laddr = listener.local_addr();

    // Receiver: accept two links; forward (link index, first byte) from each.
    let (rx_tx, mut rx_rx) = tokio::sync::mpsc::channel::<(usize, u8)>(64);
    let accept = tokio::spawn(async move {
        let mut conns: Vec<Arc<Conn>> = Vec::new();
        for _ in 0..2 {
            conns.push(Arc::new(listener.accept().await.expect("accept")));
        }
        for (idx, c) in conns.iter().cloned().enumerate() {
            let tx = rx_tx.clone();
            tokio::spawn(async move {
                while let Some(msg) = c.read().await {
                    if tx.send((idx, msg[0])).await.is_err() {
                        break;
                    }
                }
            });
        }
        (conns, listener)
    });

    // Sender: a backup group, link 1 (weight 100) preferred over link 2 (50).
    let group_a = Group::new(GroupMode::Backup);
    let laddr_s = laddr.to_string();
    group_a
        .connect(&laddr_s, &ccfg, 1, 100)
        .await
        .expect("connect link 1");
    group_a
        .connect(&laddr_s, &ccfg, 2, 50)
        .await
        .expect("connect link 2");

    let (b_conns, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap();

    // Phase 1: five messages flow over the active (highest-weight) link.
    for i in 0..5u8 {
        group_a.write(&[i, i, i, i]).await.expect("write phase 1");
    }
    let mut got: BTreeSet<u8> = BTreeSet::new();
    let mut active_idx = 0usize;
    for _ in 0..5 {
        let (idx, v) = tokio::time::timeout(Duration::from_secs(2), rx_rx.recv())
            .await
            .expect("phase-1 recv timed out")
            .expect("receiver closed");
        active_idx = idx;
        got.insert(v);
    }

    // Kill the active link; let the SHUTDOWN propagate to the sender.
    b_conns[active_idx].close().await;
    tokio::time::sleep(Duration::from_millis(300)).await;

    // Phase 2: five more messages must fail over to the standby link.
    for i in 5..10u8 {
        group_a
            .write(&[i, i, i, i])
            .await
            .expect("write after failover");
    }
    // Drain everything that arrives within the window.
    while let Ok(Some((_idx, v))) =
        tokio::time::timeout(Duration::from_millis(800), rx_rx.recv()).await
    {
        got.insert(v);
    }

    for i in 0..10u8 {
        assert!(
            got.contains(&i),
            "message {i} lost across failover (got {got:?})"
        );
    }
    group_a.close().await;
}

/// Receives the next packet on a Mux channel (with a timeout) and parses it as a
/// handshake CIF.
async fn recv_hs(rx: &mut tokio::sync::mpsc::Receiver<Packet>) -> CifHandshake {
    let pkt = tokio::time::timeout(Duration::from_secs(3), rx.recv())
        .await
        .expect("recv timed out")
        .expect("channel closed");
    pkt.unmarshal_cif::<CifHandshake>()
        .expect("a handshake CIF")
}

/// Receives the next control packet of sub-type `want` on a Mux channel.
async fn recv_ctrl(
    rx: &mut tokio::sync::mpsc::Receiver<Packet>,
    want: SubType,
) -> Packet {
    loop {
        let pkt = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("recv timed out")
            .expect("channel closed");
        if pkt.header.control().map(|c| c.sub_type) == Some(want) {
            return pkt;
        }
    }
}

/// A surto Listener accepts a legacy HSv4 caller (basic UDT handshake), echoes the
/// caller's ISN in a v4 response, and answers the caller's post-handshake HSREQ
/// with an HSRSP — exercising `handle_conclusion_v4` + the conn HSREQ handler
/// end-to-end over the real io edge.
#[tokio::test]
async fn hsv4_listener_accepts_and_negotiates() {
    let cfg = default_config();
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();

    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    // Raw HSv4 caller over a Mux (which handles the wire marshalling).
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let (cmux, _chs) = Mux::new(csock, 1500);
    let socket_id = 0x5151_u32;
    let isn = 1000_u32;
    let mut crecv = cmux.register(socket_id);
    let info = ConnInfo {
        socket_id,
        isn,
        mss: 1500,
        fc: 8192,
    };

    // INDUCTION → SYN cookie.
    cmux.send(&build_induction(info, Some(laddr)))
        .await
        .unwrap();
    let cookie = recv_hs(&mut crecv).await.syn_cookie;

    // v4 CONCLUSION → v4 response that echoes the caller ISN (libsrt security check).
    cmux.send(&build_conclusion_v4(info, cookie, Some(laddr)))
        .await
        .unwrap();
    let concl = recv_hs(&mut crecv).await;
    assert_eq!(concl.version, 4, "listener answered HSv4");
    assert_eq!(
        concl.extension_field, 2,
        "v4 response carries the UDT_DGRAM marker"
    );
    assert_eq!(
        concl.initial_packet_sequence_number, isn,
        "v4 response echoes the caller ISN"
    );
    let listener_id = concl.srt_socket_id;

    // accept() returns the listener-side connection.
    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // The caller (data sender / initiator) negotiates SRT features via HSREQ; the
    // accepted conn (data receiver) replies HSRSP with TSBPD_RECV at v1.5.3.
    cmux.send(&build_ext_hsreq(
        listener_id,
        SRT_VERSION,
        0,
        120,
        Some(laddr),
    ))
    .await
    .unwrap();
    let hsrsp = recv_ctrl(&mut crecv, SubType::HSRSP).await;
    let (ver, rsp_flags, _lat) = parse_ext_hsreq(&hsrsp.data).unwrap();
    assert_eq!(ver, SRT_VERSION, "HSRSP advertises our SRT version");
    assert!(
        rsp_flags & flags::TSBPD_RECV != 0,
        "listener will receive with TSBPD"
    );
    assert!(
        rsp_flags & flags::TLPKTDROP != 0,
        "live mode advertises TLPKTDROP"
    );

    drop(server);
}

/// A surto Listener configured with `min_version >= 1.3.0` rejects a legacy HSv4
/// caller with a SHUTDOWN (HSv4 clients do not parse error handshakes).
#[tokio::test]
async fn hsv4_listener_rejects_when_min_version_requires_hsv5() {
    let mut cfg = default_config();
    cfg.min_version = 0x01_03_00; // SRT_VERSION_FEAT_HSv5
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let mut listener = Listener::bind(lsock, cfg.clone()).unwrap();
    let laddr = listener.local_addr();

    let accept = tokio::spawn(async move {
        tokio::time::timeout(Duration::from_secs(1), listener.accept()).await
    });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let (cmux, _chs) = Mux::new(csock, 1500);
    let socket_id = 0x6262_u32;
    let mut crecv = cmux.register(socket_id);
    let info = ConnInfo {
        socket_id,
        isn: 2000,
        mss: 1500,
        fc: 8192,
    };

    cmux.send(&build_induction(info, Some(laddr)))
        .await
        .unwrap();
    let cookie = recv_hs(&mut crecv).await.syn_cookie;
    cmux.send(&build_conclusion_v4(info, cookie, Some(laddr)))
        .await
        .unwrap();

    // The rejection is a SHUTDOWN control packet, not a handshake.
    let pkt = tokio::time::timeout(Duration::from_secs(3), crecv.recv())
        .await
        .expect("recv timed out")
        .expect("channel closed");
    assert_eq!(
        pkt.header.control().map(|c| c.control_type),
        Some(CtrlType::SHUTDOWN),
        "HSv4 rejection is a SHUTDOWN, not an error handshake"
    );

    // accept() never produced a connection.
    let accepted = accept.await.unwrap();
    assert!(accepted.is_err(), "accept timed out without a connection");
}

/// The surto dialer falls back to the HSv4 CONCLUSION path when a legacy listener
/// answers INDUCTION with HSv4 (version 4 + UDT_DGRAM marker, no SRT magic),
/// exercising the dialer's v4 detection and `dial_conclusion_v4`. A mock listener
/// hand-crafts the raw v4 responses.
#[tokio::test]
async fn hsv4_dialer_falls_back_when_listener_lacks_srt_magic() {
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let laddr = lsock.local_addr().unwrap();
    let (lmux, mut lhs) = Mux::new(lsock, 1500);

    let mock_id = 0xABCD_u32;
    let mock_isn = 5000_u32;

    let mock = tokio::spawn(async move {
        // INDUCTION request → HSv4 induction response (version 4, UDT_DGRAM, no
        // magic), addressed back to the caller's socket id so its dialer sees it.
        let req = tokio::time::timeout(Duration::from_secs(3), lhs.recv())
            .await
            .expect("induction timed out")
            .expect("induction");
        let hs = req.unmarshal_cif::<CifHandshake>().unwrap();
        let caller_id = hs.srt_socket_id;
        let caller_addr = req.header.addr.unwrap();
        let ind_resp = CifHandshake {
            version: 4,
            extension_field: 2, // UDT_V4_MARKER → triggers the dialer's v4 path
            handshake_type: HandshakeType::INDUCTION,
            syn_cookie: 0x1357,
            initial_packet_sequence_number: mock_isn,
            max_transmission_unit_size: 1500,
            max_flow_window_size: 8192,
            srt_socket_id: mock_id,
            ..Default::default()
        };
        let mut p =
            Packet::new_control(Some(caller_addr), CtrlType::HANDSHAKE, caller_id, 0);
        p.marshal_cif(&ind_resp).unwrap();
        lmux.send(&p).await.unwrap();

        // v4 CONCLUSION → v4 conclusion response.
        let concl = tokio::time::timeout(Duration::from_secs(3), lhs.recv())
            .await
            .expect("conclusion timed out")
            .expect("conclusion");
        let chs = concl.unmarshal_cif::<CifHandshake>().unwrap();
        assert_eq!(chs.version, 4, "caller fell back to a v4 CONCLUSION");
        assert_eq!(chs.syn_cookie, 0x1357, "caller echoed our cookie");
        let concl_resp = CifHandshake {
            version: 4,
            handshake_type: HandshakeType::CONCLUSION,
            initial_packet_sequence_number: mock_isn,
            max_transmission_unit_size: 1500,
            max_flow_window_size: 8192,
            srt_socket_id: mock_id,
            is_request: false,
            ..Default::default()
        };
        let mut rp =
            Packet::new_control(Some(caller_addr), CtrlType::HANDSHAKE, caller_id, 0);
        rp.marshal_cif(&concl_resp).unwrap();
        lmux.send(&rp).await.unwrap();
    });

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let conn = tokio::time::timeout(
        Duration::from_secs(3),
        dial(csock, laddr, &default_config()),
    )
    .await
    .expect("dial timed out")
    .expect("v4 dial failed");
    assert_eq!(conn.peer_addr(), Some(laddr));
    mock.await.unwrap();
    drop(conn);
}

/// A [`PacketTransport`] wrapping a `UdpSocket` and counting datagrams, to prove
/// the custom-transport entry points route I/O through the trait object rather
/// than a hardcoded `UdpSocket`.
struct CountingTransport {
    inner: UdpSocket,
    sends: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    recvs: std::sync::Arc<std::sync::atomic::AtomicUsize>,
}

impl PacketTransport for CountingTransport {
    fn recv_from<'a>(
        &'a self,
        buf: &'a mut [u8],
    ) -> std::pin::Pin<
        Box<
            dyn std::future::Future<Output = std::io::Result<(usize, SocketAddr)>>
                + Send
                + 'a,
        >,
    > {
        self.recvs
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::pin(self.inner.recv_from(buf))
    }

    fn send_to<'a>(
        &'a self,
        buf: &'a [u8],
        target: SocketAddr,
    ) -> std::pin::Pin<
        Box<dyn std::future::Future<Output = std::io::Result<usize>> + Send + 'a>,
    > {
        self.sends
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Box::pin(self.inner.send_to(buf, target))
    }

    fn local_addr(&self) -> std::io::Result<SocketAddr> {
        self.inner.local_addr()
    }
}

#[tokio::test]
async fn custom_transport_dial_listen_transfer() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    // File mode → immediate delivery (no cross-clock TSBPD base needed).
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let (l_sends, l_recvs) =
        (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let lsock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let laddr = lsock.local_addr().unwrap();
    let l_transport = CountingTransport {
        inner: lsock,
        sends: l_sends.clone(),
        recvs: l_recvs.clone(),
    };
    let mut listener = Listener::listen_packet_conn(l_transport, cfg.clone()).unwrap();

    let accept =
        tokio::spawn(async move { listener.accept().await.map(|c| (c, listener)) });

    let (c_sends, c_recvs) =
        (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let c_transport = CountingTransport {
        inner: csock,
        sends: c_sends.clone(),
        recvs: c_recvs.clone(),
    };
    let caller = tokio::time::timeout(
        Duration::from_secs(3),
        dial_packet_conn(c_transport, laddr, &cfg),
    )
    .await
    .expect("dial timed out")
    .expect("dial_packet_conn failed");

    let (server, _listener) = tokio::time::timeout(Duration::from_secs(3), accept)
        .await
        .expect("accept timed out")
        .unwrap()
        .expect("accept failed");

    // Data flows over the custom transport, both directions.
    caller.write(b"via custom transport").await.unwrap();
    let got = tokio::time::timeout(Duration::from_secs(2), server.read())
        .await
        .expect("read timed out")
        .expect("stream closed");
    assert_eq!(got, b"via custom transport");

    // The trait object — not a bare UdpSocket — actually carried the bytes: both
    // ends sent and received through CountingTransport.
    assert!(
        c_sends.load(Ordering::Relaxed) > 0,
        "caller never sent via the trait"
    );
    assert!(
        c_recvs.load(Ordering::Relaxed) > 0,
        "caller never recv'd via the trait"
    );
    assert!(
        l_sends.load(Ordering::Relaxed) > 0,
        "listener never sent via the trait"
    );
    assert!(
        l_recvs.load(Ordering::Relaxed) > 0,
        "listener never recv'd via the trait"
    );
}

#[tokio::test]
async fn server_routes_publisher_then_shuts_down() {
    use std::sync::{Arc, Mutex};

    // File mode → immediate delivery.
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    // The publish handler collects everything the caller sends.
    let received = Arc::new(Mutex::new(Vec::<u8>::new()));
    let sink = received.clone();

    let mut server = Server::new("127.0.0.1:0".parse().unwrap(), cfg.clone());
    server.on_connect(|req| {
        if req.stream_id == "pub" {
            ConnType::Publish
        } else {
            ConnType::Reject
        }
    });
    server.on_publish(move |conn| {
        let sink = sink.clone();
        async move {
            while let Some(msg) = conn.read().await {
                sink.lock().unwrap().extend_from_slice(&msg);
            }
        }
    });

    let laddr = server.listen().expect("listen");
    let handle = server.handle();
    let serve_jh = tokio::spawn(server.serve());

    // Dial as a publisher (stream_id "pub" → routed to on_publish).
    let mut ccfg = cfg.clone();
    ccfg.stream_id = "pub".to_string();
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let caller = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &ccfg))
        .await
        .expect("dial timed out")
        .expect("publisher dial failed");
    caller.write(b"published bytes").await.unwrap();

    // Wait (bounded) for the handler to collect the payload.
    let mut ok = false;
    for _ in 0..50 {
        if received.lock().unwrap().as_slice() == b"published bytes" {
            ok = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(40)).await;
    }
    assert!(
        ok,
        "publish handler never received the payload: {:?}",
        received.lock().unwrap()
    );

    // Graceful shutdown unblocks the handler and serve() drains + returns.
    handle.shutdown().await;
    tokio::time::timeout(Duration::from_secs(3), serve_jh)
        .await
        .expect("serve() did not return after shutdown")
        .unwrap()
        .expect("serve returned an error");
}

#[tokio::test]
async fn server_rejects_when_connect_returns_reject() {
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let mut server = Server::new("127.0.0.1:0".parse().unwrap(), cfg.clone());
    // Reject everything not named "allowed"; the caller below isn't.
    server.on_connect(|req| {
        if req.stream_id == "allowed" {
            ConnType::Subscribe
        } else {
            ConnType::Reject
        }
    });
    let laddr = server.listen().expect("listen");
    let handle = server.handle();
    let serve_jh = tokio::spawn(server.serve());

    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let err = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial timed out")
        .expect_err("rejected caller should fail to connect");
    assert!(
        matches!(err, HandshakeError::Rejected(1002)),
        "expected REJ_PEER rejection, got {err:?}"
    );

    handle.shutdown().await;
    let _ = tokio::time::timeout(Duration::from_secs(3), serve_jh).await;
}

#[tokio::test]
async fn server_survives_handler_panic() {
    let mut cfg = default_config();
    cfg.trans_type = TransType::File;

    let mut server = Server::new("127.0.0.1:0".parse().unwrap(), cfg.clone());
    server.on_connect(|_| ConnType::Publish);
    server.on_publish(|_conn| async move {
        panic!("intentional handler panic");
    });
    let laddr = server.listen().expect("listen");
    let handle = server.handle();
    let serve_jh = tokio::spawn(server.serve());

    // First caller drives the panicking handler.
    let csock = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let c1 = tokio::time::timeout(Duration::from_secs(3), dial(csock, laddr, &cfg))
        .await
        .expect("dial1 timed out")
        .expect("dial1 failed");
    tokio::time::sleep(Duration::from_millis(150)).await; // let the handler panic
    drop(c1);

    // The accept loop is still alive: a second caller still connects.
    let csock2 = UdpSocket::bind("127.0.0.1:0").await.unwrap();
    let c2 = tokio::time::timeout(Duration::from_secs(3), dial(csock2, laddr, &cfg))
        .await
        .expect("dial2 timed out")
        .expect("server died after a handler panic");
    drop(c2);

    handle.shutdown().await;
    tokio::time::timeout(Duration::from_secs(3), serve_jh)
        .await
        .expect("serve() did not return after shutdown")
        .unwrap()
        .expect("serve returned an error");
}
