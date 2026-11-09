//! Connection state-machine tests.

use super::*;
use crate::packet::{Cif, CifAck};

fn ts(us: i64) -> Timestamp {
    Timestamp(us)
}

fn live_conn(payload: usize, fc: i32, isn: u32) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(isn),
        send_buf_size: 64,
        fc,
        payload_size: payload,
        max_bw: 1000, // small → large pacing interval for the pacing test
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    })
}

fn file_conn(payload: usize, fc: i32) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_buf_size: 64,
        fc,
        payload_size: payload,
        congestion: CongestionType::File,
        message_api: false,
        ..ConnConfig::default()
    })
}

fn seq_of(p: &Packet) -> u32 {
    p.header.data().unwrap().sequence_number
}

/// Builds an ACK control packet acknowledging up to (excluding) `ack_seq`.
fn full_ack(ack_seq: u32, avail_buf: u32, peer_dest: u32) -> Packet {
    let ack = CifAck {
        last_ack_packet_sequence_number: ack_seq,
        available_buffer_size: avail_buf,
        ..CifAck::default()
    };
    let mut p = Packet::new_control(None, CtrlType::ACK, peer_dest, 0);
    p.set_data(ack.marshal_cif().unwrap());
    p
}

#[test]
fn write_single_packet_transmits() {
    let mut c = live_conn(100, 8192, 1);
    let n = c.write(ts(1000), b"hello").unwrap();
    assert_eq!(n, 5);
    assert_eq!(c.flight_size(), 1);

    let p = c.poll_transmit(ts(1000)).expect("a data packet");
    assert_eq!(seq_of(&p), 1);
    assert_eq!(&p.data[..], b"hello");
    assert_eq!(p.header.destination_socket_id, 99);

    // Nothing else queued.
    assert!(c.poll_transmit(ts(1000)).is_none());
}

/// Drains all currently-queued packets, advancing `now` to each pacing
/// deadline as needed.
fn drain(c: &mut Connection, mut now: Timestamp) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        if let Some(p) = c.poll_transmit(now) {
            out.push(p);
        } else if let Some(t) = c.poll_timeout() {
            now = t;
        } else {
            break;
        }
    }
    out
}

#[test]
fn write_fragments_message() {
    // File mode (TSBPD off) allows multi-packet messages.
    let mut c = file_conn(4, 8192);
    let n = c.write(ts(0), b"ABCDEFGHIJ").unwrap(); // 10 bytes / 4 = 3 packets
    assert_eq!(n, 10);
    assert_eq!(c.flight_size(), 3);

    let pkts = drain(&mut c, ts(0));
    assert_eq!(pkts.len(), 3);
    let (p0, p1, p2) = (&pkts[0], &pkts[1], &pkts[2]);
    assert_eq!((seq_of(p0), seq_of(p1), seq_of(p2)), (0, 1, 2));
    assert_eq!(&p0.data[..], b"ABCD");
    assert_eq!(&p1.data[..], b"EFGH");
    assert_eq!(&p2.data[..], b"IJ");

    // Positions: First, Middle, Last.
    assert_eq!(p0.header.data().unwrap().position, PacketPosition::First);
    assert_eq!(p1.header.data().unwrap().position, PacketPosition::Middle);
    assert_eq!(p2.header.data().unwrap().position, PacketPosition::Last);
    // Same message number.
    let m = p0.header.data().unwrap().message_number;
    assert_eq!(p1.header.data().unwrap().message_number, m);
    assert_eq!(p2.header.data().unwrap().message_number, m);
}

#[test]
fn live_rejects_oversized_payload() {
    let mut c = live_conn(4, 8192, 1);
    let err = c.write(ts(0), b"too long for one packet").unwrap_err();
    // Congestion validation rejects oversized live messages before the TSBPD guard.
    assert!(matches!(
        err,
        Error::Congestion(crate::congestion::Error::PayloadTooLarge { max: 4, .. })
    ));
}

#[test]
fn write_would_block_when_flow_window_full() {
    // FC = 2: a 3-packet message does not fit.
    let mut c = file_conn(4, 2);
    let err = c.write(ts(0), b"ABCDEFGHIJ").unwrap_err();
    assert_eq!(err, Error::WouldBlock);
    assert_eq!(c.flight_size(), 0); // nothing committed
}

#[test]
fn pacing_delays_second_packet() {
    // ISN 1 so the first packet (seq 1) is not a probe and paces normally.
    let mut c = live_conn(100, 8192, 1);
    c.write(ts(1000), b"aaaa").unwrap();
    c.write(ts(1000), b"bbbb").unwrap();

    let p0 = c.poll_transmit(ts(1000)).unwrap();
    assert_eq!(seq_of(&p0), 1);

    // Second packet is paced out into the future.
    assert!(c.poll_transmit(ts(1000)).is_none());
    let due = c.poll_timeout().expect("a pacing deadline");
    assert!(due.0 > 1000);

    // At the deadline it becomes available.
    let p1 = c.poll_transmit(due).unwrap();
    assert_eq!(seq_of(&p1), 2);
}

#[test]
fn full_ack_advances_buffer_and_replies_ackack() {
    let mut c = live_conn(100, 8192, 0);
    // Send 4 packets: seq 0..3.
    for i in 0..4 {
        c.write(ts(0), format!("p{i}").as_bytes()).unwrap();
    }
    assert_eq!(c.flight_size(), 4);

    // ACK acknowledges up to seq 2 (i.e. 0 and 1).
    c.handle_packet(ts(5000), full_ack(2, 100, 0));
    assert_eq!(c.flight_size(), 2);

    // A Writable event fired.
    assert_eq!(c.poll_event(), Some(Event::Writable));

    // An ACKACK was queued (control packets come out before paced data).
    let reply = c.poll_transmit(ts(5000)).expect("an ACKACK");
    assert!(reply.header.is_control());
    assert_eq!(
        reply.header.control().unwrap().control_type,
        CtrlType::ACKACK
    );
}

#[test]
fn lite_ack_advances_without_ackack() {
    let mut c = live_conn(100, 8192, 0);
    for i in 0..4 {
        c.write(ts(0), format!("p{i}").as_bytes()).unwrap();
    }
    // Drain the queued data so only control replies would remain.
    while c.poll_transmit(ts(0)).is_some() {}

    // Lite ACK: a 4-byte CIF (sequence number only) up to seq 3.
    let mut lite = Packet::new_control(None, CtrlType::ACK, 0, 0);
    lite.set_data(bytes::Bytes::copy_from_slice(&3u32.to_be_bytes()));
    c.handle_packet(ts(6000), lite);

    assert_eq!(c.flight_size(), 1); // acked 0,1,2
    // No ACKACK for a lite ACK.
    assert!(c.poll_transmit(ts(6000)).is_none());
}

use crate::packet::CifNak;

/// A stream-mode (file) connection that receives starting at `recv_isn`.
fn recv_conn(recv_isn: u32) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 7,
        recv_isn: Number::new(recv_isn),
        recv_buf_size: 64,
        send_buf_size: 64,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        ..ConnConfig::default()
    })
}

/// Builds an inbound data packet.
fn data_pkt(seq: u32, payload: &[u8]) -> Packet {
    Packet::new_data(None, seq, 0, 0, bytes::Bytes::copy_from_slice(payload))
}

/// Builds a NAK control packet for `losses`.
fn make_nak(losses: Vec<u32>) -> Packet {
    let mut p = Packet::new_control(None, CtrlType::NAK, 0, 0);
    p.marshal_cif(&CifNak { loss_list: losses }).unwrap();
    p
}

#[test]
fn receive_in_order_and_read() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"AB"));
    c.handle_packet(ts(0), data_pkt(1, b"CD"));

    assert_eq!(c.poll_event(), Some(Event::Readable));
    assert_eq!(c.read(ts(0)), Some(b"AB".to_vec()));
    assert_eq!(c.read(ts(0)), Some(b"CD".to_vec()));
    assert_eq!(c.read(ts(0)), None);
}

#[test]
fn gap_triggers_immediate_nak() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(2, b"c")); // gap at seq 1

    // A NAK is queued among the control packets (file mode also quick-ACKs).
    let p = ctrl_of(&mut c, ts(0), CtrlType::NAK).expect("a NAK");
    let nak = p.unmarshal_cif::<CifNak>().unwrap();
    assert_eq!(nak.loss_list, vec![1]);
}

#[test]
fn nak_retransmits_lost_packet() {
    let mut c = live_conn(100, 8192, 0);
    for i in 0..3 {
        c.write(ts(0), format!("p{i}").as_bytes()).unwrap();
    }
    // "Send" all three (drain the paced data queue).
    let _ = drain(&mut c, ts(0));

    // Peer reports seq 1 lost.
    c.handle_packet(ts(1000), make_nak(vec![1]));

    let rp = c.poll_transmit(ts(1000)).expect("a retransmission");
    assert_eq!(seq_of(&rp), 1);
    assert!(rp.header.data().unwrap().retransmitted);
}

#[test]
fn nak_beyond_send_range_closes() {
    let mut c = live_conn(100, 8192, 0);
    c.write(ts(0), b"x").unwrap(); // next_seq = 1
    c.handle_packet(ts(0), make_nak(vec![99]));
    assert_eq!(c.poll_event(), Some(Event::Closed));
    assert!(matches!(c.take_error(), Some(Error::ConnectionBroken(_))));
}

#[test]
fn inbound_shutdown_sets_peer_shutdown_and_closes() {
    let mut c = live_conn(100, 8192, 0);
    let shutdown = Packet::new_control(None, CtrlType::SHUTDOWN, 0, 0);
    c.handle_packet(ts(0), shutdown);

    assert_eq!(c.poll_event(), Some(Event::Closed));
    assert_eq!(c.poll_event(), None); // exactly one Closed

    // A second inbound SHUTDOWN is idempotent: the terminal error is still set
    // (first-error-wins), so no new Closed event is emitted.
    c.handle_packet(ts(0), Packet::new_control(None, CtrlType::SHUTDOWN, 0, 0));
    assert_eq!(c.poll_event(), None);

    assert_eq!(c.take_error(), Some(Error::PeerShutdown));
}

#[test]
fn queue_shutdown_emits_shutdown_packet() {
    let mut c = live_conn(100, 8192, 1);
    c.write(ts(0), b"data").unwrap();

    c.queue_shutdown(ts(0));
    // The control queue is drained first, so SHUTDOWN precedes the data packet.
    let p = c.poll_transmit(ts(0)).expect("a queued packet");
    assert_eq!(p.header.control().unwrap().control_type, CtrlType::SHUTDOWN);
    assert_eq!(p.header.destination_socket_id, 99); // peer_socket_id

    // Idempotent: a second call queues nothing more.
    c.queue_shutdown(ts(0));
    while let Some(p) = c.poll_transmit(ts(0)) {
        assert_ne!(
            p.header.control().map(|h| h.control_type),
            Some(CtrlType::SHUTDOWN),
            "only one SHUTDOWN should ever be queued"
        );
    }
}

#[test]
fn queue_shutdown_skips_when_peer_gone() {
    let mut c = live_conn(100, 8192, 0);
    // Peer already shut us down → no point signalling back.
    c.handle_packet(ts(0), Packet::new_control(None, CtrlType::SHUTDOWN, 0, 0));
    let _ = c.poll_event();

    c.queue_shutdown(ts(0));
    assert!(
        ctrl_of(&mut c, ts(0), CtrlType::SHUTDOWN).is_none(),
        "no SHUTDOWN should be queued when the peer is already gone"
    );
}

#[test]
fn queue_shutdown_skips_without_peer_id() {
    // peer_socket_id defaults to 0 (unknown) → cannot address a SHUTDOWN.
    let mut c = Connection::new(ConnConfig {
        send_isn: Number::new(1),
        send_buf_size: 64,
        payload_size: 100,
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    });
    c.queue_shutdown(ts(0));
    assert!(ctrl_of(&mut c, ts(0), CtrlType::SHUTDOWN).is_none());
}

#[test]
fn send_buffer_empty_tracks_acknowledgement() {
    let mut c = live_conn(100, 8192, 1);
    assert!(c.send_buffer_empty());

    c.write(ts(0), b"data").unwrap(); // seq 1 written, unacked
    assert!(!c.send_buffer_empty());

    c.handle_packet(ts(0), full_ack(2, 100, 0)); // ack through seq 1
    assert!(c.send_buffer_empty());
}

#[test]
fn drop_req_ignored_in_file_mode() {
    // File transfer must preserve every packet, so DROPREQ cannot discard data
    // or skip a receive gap.
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(2, b"c")); // gap at 0,1 → also queues a NAK
    assert!(c.read(ts(0)).is_none()); // blocked on the gap

    let mut dr = Packet::new_control(None, CtrlType::DROPREQ, 0, 0);
    dr.marshal_cif(&crate::packet::CifDropReq {
        msg_id: 0,
        first_seq_no: 0,
        last_seq_no: 1,
    })
    .unwrap();
    c.handle_packet(ts(0), dr);

    // The DROPREQ was ignored: seq 2 is still blocked behind the gap, and nothing
    // was dropped.
    assert!(c.read(ts(0)).is_none());
    assert_eq!(c.stats(ts(0), false).recv_dropped, 0);
}

#[test]
fn tsbpd_read_honours_delivery_time() {
    // Live mode with a 100ms TSBPD delay.
    let mut c = Connection::new(ConnConfig {
        recv_isn: Number::new(0),
        recv_buf_size: 64,
        tsbpd_delay: Microseconds(100_000),
        congestion: CongestionType::Live,
        message_api: true,
        payload_size: 100,
        ..ConnConfig::default()
    });
    // The TSBPD time base is seeded from the first observed clock reading — in
    // production the driver's first timer tick (~t=0, right after the handshake),
    // before any data flows. With the peer's handshake epoch at 0, that puts the
    // base at 0; model it explicitly so the clock jump below doesn't become the
    // origin.
    c.handle_timeout(ts(0));
    // Packet stamped at t=1.0s → deliverable at 1.1s.
    c.handle_packet(
        ts(1_000_000),
        Packet::new_data(None, 0, 1_000_000, 0, bytes::Bytes::from_static(b"live")),
    );

    assert_eq!(c.read(ts(1_050_000)), None); // too early
    assert_eq!(c.read(ts(1_100_001)), Some(b"live".to_vec()));
}

#[test]
fn stats_track_send_receive_and_control() {
    // Sender side: write + transmit counts sent packets/bytes.
    let mut sender = live_conn(100, 8192, 0);
    for i in 0..3u32 {
        sender.write(ts(0), format!("p{i}").as_bytes()).unwrap();
    }
    let _ = drain(&mut sender, ts(0));
    let s = sender.stats(ts(0), false);
    assert_eq!(s.sent_packets, 3);
    assert_eq!(s.sent_bytes, 6); // "p0".."p2" = 2 bytes each
    assert_eq!(s.flight_size, 3);

    // A received ACK is counted, and replying queues an ACKACK.
    sender.handle_packet(ts(1000), full_ack(2, 100, 0));
    let s = sender.stats(ts(0), false);
    assert_eq!(s.recv_acks, 1);
    assert_eq!(s.sent_ackacks, 1);

    // Receiver side: a gap counts loss and a sent NAK.
    let mut receiver = recv_conn(0);
    receiver.handle_packet(ts(0), data_pkt(0, b"a"));
    receiver.handle_packet(ts(0), data_pkt(2, b"c")); // gap at 1
    let s = receiver.stats(ts(0), false);
    assert_eq!(s.recv_packets, 2);
    assert_eq!(s.recv_loss, 1);
    assert_eq!(s.sent_naks, 1);
}

fn ctrl_of(c: &mut Connection, now: Timestamp, kind: CtrlType) -> Option<Packet> {
    // Drains queued control packets looking for one of the given type.
    while let Some(p) = c.poll_transmit(now) {
        if p.header.control().is_some_and(|h| h.control_type == kind) {
            return Some(p);
        }
    }
    None
}

#[test]
fn periodic_full_ack() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"x")); // received seq 0
    c.handle_timeout(ts(0));

    let ack = ctrl_of(&mut c, ts(0), CtrlType::ACK).expect("a periodic ACK");
    let cif = ack.unmarshal_cif::<CifAck>().unwrap();
    assert_eq!(cif.last_ack_packet_sequence_number, 1); // next expected
    assert_ne!(ack.header.control().unwrap().type_specific, 0); // ack number set
}

#[test]
fn ackack_measures_rtt() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"x"));
    c.handle_timeout(ts(0));
    let ack = ctrl_of(&mut c, ts(0), CtrlType::ACK).expect("an ACK");
    let ack_no = ack.header.control().unwrap().type_specific;

    // The peer's ACKACK echoes the ACK number, 5ms later.
    let mut ackack = Packet::new_control(None, CtrlType::ACKACK, 0, 0);
    if let crate::packet::HeaderBody::Control(h) = &mut ackack.header.body {
        h.type_specific = ack_no;
    }
    ackack.set_data(bytes::Bytes::from_static(&[0, 0, 0, 0]));
    c.handle_packet(ts(5_000), ackack);

    assert_eq!(c.rtt(), 5_000);
}

#[test]
fn keepalive_after_idle() {
    let mut c = recv_conn(0);
    // No data sent; after the keepalive period a keepalive goes out.
    c.handle_timeout(Timestamp(1_000_000));
    assert!(ctrl_of(&mut c, Timestamp(1_000_000), CtrlType::KEEPALIVE).is_some());
}

#[test]
fn exp_timeout_closes_connection() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"x")); // last heard at t0

    let mut closed = false;
    for k in 1..30 {
        c.handle_timeout(Timestamp(k * 1_000_000)); // advance 1s per tick
        while let Some(ev) = c.poll_event() {
            if ev == Event::Closed {
                closed = true;
            }
        }
        if closed {
            break;
        }
    }
    assert!(closed, "connection should time out");
    assert_eq!(c.take_error(), Some(Error::Timeout));
}

#[test]
fn rto_fastrexmit_retransmits() {
    // Live mode, peer sends no periodic NAK → FASTREXMIT on RTO.
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 9,
        send_isn: Number::new(0),
        payload_size: 100,
        congestion: CongestionType::Live,
        message_api: true,
        peer_nak_report: false,
        ..ConnConfig::default()
    });
    c.write(ts(0), b"a").unwrap();
    c.write(ts(0), b"b").unwrap();
    let _ = drain(&mut c, ts(0));

    // ACK acknowledges seq 0 (last_ack = 1); seq 1 stays in flight.
    c.handle_packet(ts(1000), full_ack(1, 100, 0));
    assert_eq!(c.flight_size(), 1);

    // Long after the last ACK, the RTO fires and blind-retransmits seq 1.
    c.handle_timeout(ts(2_000_000));
    let rp = ctrl_of_data_retransmit(&mut c, ts(2_000_000)).expect("a retransmission");
    assert_eq!(seq_of(&rp), 1);
}

/// Drains looking for a retransmitted data packet.
fn ctrl_of_data_retransmit(c: &mut Connection, now: Timestamp) -> Option<Packet> {
    while let Some(p) = c.poll_transmit(now) {
        if p.header.data().is_some_and(|d| d.retransmitted) {
            return Some(p);
        }
    }
    None
}

use crate::crypto::{CipherMode, Context};
use crate::packet::{CifKeyMaterial, PacketEncryption};

const PASS: &str = "test passphrase 1234";

/// Builds a key-material-sharing pair of crypto contexts (sender, receiver).
fn shared_contexts(mode: CipherMode) -> (Context, Context) {
    let sender = Context::new_with_mode(16, mode).unwrap();
    let mut km = CifKeyMaterial::default();
    sender
        .marshal_km(&mut km, PASS, PacketEncryption::Even)
        .unwrap();
    let mut receiver = Context::new_with_mode(16, mode).unwrap();
    receiver.unmarshal_km(&km, PASS).unwrap();
    (sender, receiver)
}

fn crypto_conn(crypto: Option<Context>, send_isn: u32, recv_isn: u32) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(send_isn),
        recv_isn: Number::new(recv_isn),
        send_buf_size: 64,
        recv_buf_size: 64,
        congestion: CongestionType::File, // stream mode → immediate read
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Even,
        crypto,
        ..ConnConfig::default()
    })
}

fn crypto_roundtrip(mode: CipherMode) {
    let (sctx, rctx) = shared_contexts(mode);
    let mut sender = crypto_conn(Some(sctx), 1, 0);
    let mut receiver = crypto_conn(Some(rctx), 0, 1);

    sender.write(ts(0), b"secret").unwrap();
    let pkts = drain(&mut sender, ts(0));
    assert_eq!(pkts.len(), 1);
    let p = &pkts[0];
    assert_eq!(p.header.data().unwrap().encryption, PacketEncryption::Even);
    assert_ne!(&p.data[..], b"secret"); // ciphertext on the wire

    receiver.handle_packet(ts(0), pkts.into_iter().next().unwrap());
    assert_eq!(receiver.read(ts(0)), Some(b"secret".to_vec()));
}

#[test]
fn crypto_ctr_roundtrip() {
    crypto_roundtrip(CipherMode::Ctr);
}

#[test]
fn crypto_gcm_roundtrip() {
    crypto_roundtrip(CipherMode::Gcm);
}

#[test]
fn crypto_drops_cleartext_on_secured() {
    let (_sctx, rctx) = shared_contexts(CipherMode::Ctr);
    let mut receiver = crypto_conn(Some(rctx), 0, 0);

    // An unencrypted data packet on a secured connection is dropped.
    receiver.handle_packet(ts(0), data_pkt(0, b"plaintext"));
    assert_eq!(receiver.read(ts(0)), None);
    assert_eq!(receiver.poll_event(), None);
}

#[test]
fn crypto_gcm_drops_tampered() {
    let (sctx, rctx) = shared_contexts(CipherMode::Gcm);
    let mut sender = crypto_conn(Some(sctx), 1, 0);
    let mut receiver = crypto_conn(Some(rctx), 0, 1);

    sender.write(ts(0), b"authentic").unwrap();
    let mut p = drain(&mut sender, ts(0)).pop().unwrap();
    // Flip a ciphertext byte → GCM authentication must fail.
    let mut tampered = p.data.to_vec();
    tampered[0] ^= 0xFF;
    p.set_data(bytes::Bytes::from(tampered));

    receiver.handle_packet(ts(0), p);
    assert_eq!(receiver.read(ts(0)), None); // dropped, not delivered
}

#[test]
fn crypto_fail_closed_drops_packet_instead_of_cleartext() {
    // An unusable encryption slot must discard the packet rather than transmit
    // cleartext under an encrypted header.
    let (sctx, _rctx) = shared_contexts(CipherMode::Ctr);
    let mut sender = Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(1),
        recv_isn: Number::new(0),
        send_buf_size: 64,
        recv_buf_size: 64,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Both, // no usable single send key → encrypt fails
        crypto: Some(sctx),
        ..ConnConfig::default()
    });

    sender.write(ts(0), b"topsecretpayload").unwrap();
    let mut emitted = Vec::new();
    for _ in 0..8 {
        match sender.poll_transmit(ts(0)) {
            Some(p) => emitted.push(p),
            None => break,
        }
    }
    assert!(
        emitted
            .iter()
            .all(|p| p.data.as_ref() != b"topsecretpayload"),
        "cleartext payload leaked on a secured connection"
    );
    assert_eq!(
        sender.stats(ts(0), false).sent_packets,
        0,
        "an unencryptable packet must not be counted as sent"
    );
}

#[test]
fn fec_packets_flow_through_connection() {
    let filter = "fec,cols:5,rows:3,layout:even,arq:always";
    let mut sender = Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        packet_filter: filter.into(),
        ..ConnConfig::default()
    });

    let count = 15;
    for i in 0..count {
        sender.write(ts(0), format!("msg{i}").as_bytes()).unwrap();
    }
    let pkts = drain(&mut sender, ts(0));

    // The sender emitted at least one FEC control packet (message number 0).
    assert!(
        pkts.iter()
            .any(|p| p.header.data().unwrap().message_number == 0),
        "expected an FEC control packet"
    );

    // The receiver routes FEC packets aside and still delivers every message.
    let mut receiver = Connection::new(ConnConfig {
        socket_id: 1,
        recv_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        packet_filter: filter.into(),
        ..ConnConfig::default()
    });
    for p in pkts {
        receiver.handle_packet(ts(0), p);
    }

    let mut got = Vec::new();
    while let Some(msg) = receiver.read(ts(0)) {
        got.push(String::from_utf8(msg).unwrap());
    }
    let want: Vec<String> = (0..count).map(|i| format!("msg{i}")).collect();
    assert_eq!(got, want);
}

#[test]
fn ack_beyond_send_range_closes() {
    let mut c = live_conn(100, 8192, 0);
    c.write(ts(0), b"x").unwrap(); // only seq 0 sent; next_seq = 1

    c.handle_packet(ts(0), full_ack(50, 100, 0)); // way beyond
    assert_eq!(c.poll_event(), Some(Event::Closed));
    assert!(c.take_error().is_some());
}

/// Builds an inbound data packet with an explicit SRT wire timestamp.
fn data_pkt_ts(seq: u32, ts_val: u32, payload: &[u8]) -> Packet {
    Packet::new_data(None, seq, ts_val, 0, bytes::Bytes::copy_from_slice(payload))
}

/// A live (TSBPD) receiver with a 100 ms delay and the given extra config.
fn live_recv(peer_start_time: u32, drift_tracer: bool) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 7,
        recv_isn: Number::new(0),
        recv_buf_size: 256,
        send_buf_size: 64,
        tsbpd_delay: Microseconds(100_000),
        congestion: CongestionType::Live,
        message_api: true,
        payload_size: 100,
        peer_start_time,
        drift_tracer,
        ..ConnConfig::default()
    })
}

#[test]
fn tsbpd_base_seeded_from_peer_start_time() {
    // The peer's clock predates the connection by ten seconds. Delivery must
    // use the negotiated epoch: a packet timestamped at ten seconds arrives
    // locally after the configured 100 ms delay, not after 10.1 seconds.
    let mut c = live_recv(10_000_000, true);
    // First observed clock reading at t=0 seeds base = 0 − 10_000_000.
    c.handle_packet(ts(0), data_pkt_ts(0, 10_000_000, b"x"));
    assert_eq!(c.read(ts(50_000)), None); // before 0.1 s: too early
    assert_eq!(c.read(ts(100_001)), Some(b"x".to_vec())); // delivered ~0.1 s
}

#[test]
fn keepalive_feeds_tsbpd_drift_unless_disabled() {
    // Feed 1000 keepalives, each showing the local clock 2 ms ahead of the
    // expected arrival for its timestamp → an average +2 ms drift. With drift
    // tracing ON the delivery deadline shifts +2 ms; with it OFF (SRTO_DRIFTTRACER
    // = false) the keepalives have no effect.
    fn feed_drift_and_probe(c: &mut Connection) {
        c.handle_timeout(ts(0)); // seed base = 0
        for i in 1..=1000i64 {
            let kts = (i * 1000) as u32; // 1 ms..1 s, well below the wrap window
            let mut ka = Packet::new_control(None, CtrlType::KEEPALIVE, 0, 0);
            ka.header.timestamp = kts;
            ka.set_data(bytes::Bytes::from_static(&[0, 0, 0, 0]));
            c.handle_packet(ts(kts as i64 + 2000), ka); // local clock +2 ms
        }
        // Probe with the first in-order packet (seq 0 → no gap to block delivery).
        c.handle_packet(ts(2_002_000), data_pkt_ts(0, 2_000_000, b"z"));
    }

    // Drift ON: delivery = base + ts + delay + 2 ms = 2_102_000.
    let mut on = live_recv(0, true);
    feed_drift_and_probe(&mut on);
    assert!(on.read(ts(2_100_500)).is_none()); // would be ready WITHOUT the drift
    assert_eq!(on.read(ts(2_102_001)), Some(b"z".to_vec()));

    // Drift OFF: no shift → ready at base + ts + delay = 2_100_000.
    let mut off = live_recv(0, false);
    feed_drift_and_probe(&mut off);
    assert_eq!(off.read(ts(2_100_001)), Some(b"z".to_vec()));
}

#[test]
fn drop_req_live_defers_to_tsbpd() {
    // Live-mode DROPREQ leaves buffered packets intact. TSBPD skips missing
    // packets only at their delivery deadline.
    let mut c = live_recv(0, true);
    c.handle_timeout(ts(0)); // seed base = 0
    c.handle_packet(ts(0), data_pkt_ts(2, 0, b"c")); // gap at 0,1; seq 2 due at 0.1 s

    let mut dr = Packet::new_control(None, CtrlType::DROPREQ, 0, 0);
    dr.marshal_cif(&crate::packet::CifDropReq {
        msg_id: 0,
        first_seq_no: 0,
        last_seq_no: 1,
    })
    .unwrap();
    c.handle_packet(ts(0), dr);

    // The DROPREQ did NOT drop anything from the buffer (isolates the gating: the
    // pre-fix code would have dropped 0,1 here, advancing recv_dropped).
    assert_eq!(c.stats(ts(0), false).recv_dropped, 0);
    assert_eq!(c.recv_ack_seq(), Number::new(0)); // still waiting on the gap at 0
    // seq 2 only becomes deliverable once its own TSBPD deadline passes and the
    // missing 0,1 are skipped as too-late.
    assert_eq!(c.read(ts(0)), None);
    assert_eq!(c.read(ts(150_000)), Some(b"c".to_vec()));
}

#[test]
fn snd_drop_delay_minus_one_disables_sender_drop() {
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(0),
        send_buf_size: 64,
        fc: 8192,
        payload_size: 100,
        tsbpd_delay: Microseconds(100_000),
        congestion: CongestionType::Live,
        message_api: true,
        snd_drop_delay: -1, // disables sender-side too-late drop
        ..ConnConfig::default()
    });
    // Non-zero send time (a zero send time would suppress the drop on its own).
    c.write(ts(1), b"x").unwrap();
    // Far past any threshold: with drop disabled the packet stays in flight and no
    // DROPREQ is emitted.
    c.handle_timeout(ts(5_000_000));
    assert!(ctrl_of(&mut c, ts(5_000_000), CtrlType::DROPREQ).is_none());
    assert_eq!(c.flight_size(), 1);
}

#[test]
fn sender_drop_emits_dropreq_past_threshold() {
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(0),
        send_buf_size: 64,
        fc: 8192,
        payload_size: 100,
        tsbpd_delay: Microseconds(100_000),
        peer_tsbpd_delay: Microseconds(100_000),
        congestion: CongestionType::Live,
        message_api: true,
        snd_drop_delay: 0,
        ..ConnConfig::default()
    });
    // Write at a non-zero send time (a zero send time reads as "not yet sent").
    c.write(ts(1), b"x").unwrap();
    // threshold = max(peer 100 ms + 0, 1 s) + 20 ms = 1.02 s; at 2 s it is too late.
    c.handle_timeout(ts(2_000_000));
    assert!(ctrl_of(&mut c, ts(2_000_000), CtrlType::DROPREQ).is_some());
    assert_eq!(c.flight_size(), 0);
}

#[test]
fn ack_cif_size_depends_on_peer_version() {
    fn ack_len_for(peer_ver: u32) -> usize {
        let mut c = Connection::new(ConnConfig {
            peer_socket_id: 7,
            recv_isn: Number::new(0),
            recv_buf_size: 64,
            send_buf_size: 64,
            congestion: CongestionType::Live,
            message_api: true,
            payload_size: 100,
            peer_srt_version: peer_ver,
            ..ConnConfig::default()
        });
        c.handle_packet(ts(0), data_pkt(0, b"x")); // received seq 0
        c.handle_timeout(ts(0)); // emits the first full ACK
        ctrl_of(&mut c, ts(0), CtrlType::ACK)
            .expect("a full ACK")
            .data
            .len()
    }
    assert_eq!(ack_len_for(0x01_0002), 32); // v1.0.2: extra XMRATE field
    assert_eq!(ack_len_for(0x01_0001), 24); // pre-1.0.3: UDT base
    assert_eq!(ack_len_for(0), 24); // unknown peer: UDT base
    assert_eq!(ack_len_for(0x01_0003), 28); // 1.0.3+: normal CIF
    assert_eq!(ack_len_for(0x01_0500), 28); // current
}

/// Builds a USER control packet carrying `km` under the given KM sub-type.
fn km_packet(sub_type: SubType, km: &CifKeyMaterial) -> Packet {
    let mut p = Packet::new_control(None, CtrlType::USER, 5, 0);
    if let HeaderBody::Control(c) = &mut p.header.body {
        c.sub_type = sub_type;
    }
    p.marshal_cif(km).unwrap();
    p
}

/// A secured sender with a configured rekey policy (CTR).
fn rekey_sender(refresh: u64, pre_announce: u64) -> Connection {
    let (sctx, _r) = shared_contexts(CipherMode::Ctr);
    Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(1),
        recv_isn: Number::new(0),
        send_buf_size: 256,
        recv_buf_size: 256,
        fc: 256,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Even,
        crypto: Some(sctx),
        passphrase: PASS.to_string(),
        km_refresh_rate: refresh,
        km_pre_announce: pre_announce,
        ..ConnConfig::default()
    })
}

#[test]
fn rekey_announces_switches_and_decommissions() {
    let mut s = rekey_sender(20, 4); // pre-announce at packet 16, switch at 20

    // Nothing happens before the pre-announce point.
    for _ in 0..15 {
        s.check_key_rotation(ts(0));
    }
    assert!(!s.km_announced, "must not announce before packet 16");
    assert!(s.ctrl_queue.is_empty(), "no KMREQ before pre-announce");
    assert_eq!(s.active_key, PacketEncryption::Even);

    // 16th fresh packet → pre-announce: a KMREQ is queued, state is SECURING, but
    // the active key has NOT switched yet.
    s.check_key_rotation(ts(0));
    assert!(s.km_announced);
    assert_eq!(s.snd_km_state, KmState::Securing);
    assert_eq!(
        s.active_key,
        PacketEncryption::Even,
        "key not switched at announce"
    );
    assert_eq!(
        s.stats(ts(0), false).sent_km,
        1,
        "exactly one KMREQ (no same-call retry)"
    );
    let kmreq = ctrl_of(&mut s, ts(0), CtrlType::USER).expect("a KMREQ");
    assert_eq!(kmreq.header.control().unwrap().sub_type, SubType::KMREQ);
    assert!(kmreq.data.len() > 4, "full key material, not an error");

    // Through packet 20 → refresh: the active key flips and decommission is armed.
    for _ in 0..4 {
        s.check_key_rotation(ts(0));
    }
    assert_eq!(
        s.active_key,
        PacketEncryption::Odd,
        "key switched at refresh"
    );
    assert!(s.km_decommission);
    assert!(!s.km_announced, "announce flag reset at refresh");

    // km_pre_announce (4) more fresh packets → the superseded key is decommissioned.
    for _ in 0..4 {
        s.check_key_rotation(ts(0));
    }
    assert!(
        !s.km_decommission,
        "old key decommissioned after the grace window"
    );
}

#[test]
fn rekey_kmreq_retries_on_rtt_timer() {
    let mut s = rekey_sender(20, 4);
    s.rtt = 200_000; // SRTT 200ms → retry interval = 300ms

    for _ in 0..16 {
        s.check_key_rotation(ts(0)); // announce at packet 16 (km_last_send_time = 0)
    }
    assert_eq!(s.stats(ts(0), false).sent_km, 1);
    assert_eq!(s.km_retry_count, SRT_MAX_KM_RETRY);

    // Too soon (200ms < 300ms): no retry.
    s.check_key_rotation(ts(200_000));
    assert_eq!(
        s.stats(ts(0), false).sent_km,
        1,
        "no retry before the RTT interval"
    );

    // Past the interval (350ms): one retry fires, decrementing the budget.
    s.check_key_rotation(ts(350_000));
    assert_eq!(
        s.stats(ts(0), false).sent_km,
        2,
        "a KMREQ retransmits after 1.5x SRTT"
    );
    assert_eq!(s.km_retry_count, SRT_MAX_KM_RETRY - 1);
}

#[test]
fn handle_km_request_installs_and_echoes_kmrsp() {
    let rctx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut receiver = Connection::new(ConnConfig {
        peer_socket_id: 5,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        crypto: Some(rctx),
        passphrase: PASS.to_string(),
        ..ConnConfig::default()
    });

    // A peer announces fresh key material (both slots) under the shared passphrase.
    let sctx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut km = CifKeyMaterial::default();
    sctx.marshal_km(&mut km, PASS, PacketEncryption::Both)
        .unwrap();
    receiver.handle_packet(ts(0), km_packet(SubType::KMREQ, &km));

    assert_eq!(receiver.stats(ts(0), false).recv_km, 1);
    let rsp = ctrl_of(&mut receiver, ts(0), CtrlType::USER).expect("a KMRSP");
    assert_eq!(rsp.header.control().unwrap().sub_type, SubType::KMRSP);
    assert!(
        rsp.data.len() > 4,
        "a full key-material echo, not an error code"
    );
}

#[test]
fn handle_km_request_bad_passphrase_sends_error() {
    let rctx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut receiver = Connection::new(ConnConfig {
        peer_socket_id: 5,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        crypto: Some(rctx),
        passphrase: PASS.to_string(),
        ..ConnConfig::default()
    });

    // Key material wrapped under a DIFFERENT passphrase → unwrap fails.
    let sctx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut km = CifKeyMaterial::default();
    sctx.marshal_km(&mut km, "a-different-secret-99", PacketEncryption::Both)
        .unwrap();
    receiver.handle_packet(ts(0), km_packet(SubType::KMREQ, &km));

    let st = receiver.stats(ts(0), false);
    assert_eq!(st.rcv_km_state, KmState::BadSecret);
    assert_eq!(st.snd_km_state, KmState::BadSecret);
    let err = ctrl_of(&mut receiver, ts(0), CtrlType::USER).expect("an error KMRSP");
    assert_eq!(err.header.control().unwrap().sub_type, SubType::KMRSP);
    assert_eq!(err.data.len(), 4, "error KMRSP is a bare 4-byte code");
    let code = u32::from_be_bytes([err.data[0], err.data[1], err.data[2], err.data[3]]);
    assert_eq!(code, KmState::BadSecret as u32);
}

#[test]
fn handle_km_request_no_secret() {
    // A receiver without a passphrase reports NOSECRET and sends no response.
    let mut receiver = file_conn(100, 64);
    let sctx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut km = CifKeyMaterial::default();
    sctx.marshal_km(&mut km, PASS, PacketEncryption::Both)
        .unwrap();
    receiver.handle_packet(ts(0), km_packet(SubType::KMREQ, &km));

    assert_eq!(receiver.stats(ts(0), false).rcv_km_state, KmState::NoSecret);
    assert!(
        ctrl_of(&mut receiver, ts(0), CtrlType::USER).is_none(),
        "no KMRSP without a secret"
    );
}

#[test]
fn handle_km_response_confirms_or_records_error() {
    let mut s = rekey_sender(20, 4);
    // Simulate an outstanding announce awaiting confirmation.
    s.km_announced = true;
    s.km_pending_confirmed = false;
    s.snd_km_state = KmState::Securing;

    // A full key-material echo confirms the rekey.
    let octx = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut km = CifKeyMaterial::default();
    octx.marshal_km(&mut km, PASS, PacketEncryption::Both)
        .unwrap();
    s.handle_packet(ts(0), km_packet(SubType::KMRSP, &km));
    assert!(
        s.km_pending_confirmed,
        "full KMRSP confirms the announced key"
    );
    assert_eq!(s.stats(ts(0), false).snd_km_state, KmState::Secured);
    assert_eq!(s.stats(ts(0), false).recv_km, 1);

    // A 4-byte error KMRSP records the state without confirming.
    let mut s2 = rekey_sender(20, 4);
    s2.km_announced = true;
    s2.km_pending_confirmed = false;
    let mut errp = Packet::new_control(None, CtrlType::USER, 5, 0);
    if let HeaderBody::Control(c) = &mut errp.header.body {
        c.sub_type = SubType::KMRSP;
    }
    errp.set_data(bytes::Bytes::copy_from_slice(
        &(KmState::BadSecret as u32).to_be_bytes(),
    ));
    s2.handle_packet(ts(0), errp);
    assert!(!s2.km_pending_confirmed, "an error KMRSP must not confirm");
    assert_eq!(s2.stats(ts(0), false).snd_km_state, KmState::BadSecret);
    assert_eq!(s2.stats(ts(0), false).rcv_km_state, KmState::BadSecret);
}

#[test]
fn mid_stream_rekey_new_key_decrypts() {
    // End-to-end at the conn level: a sender rotates its key, the receiver installs
    // it from the KMREQ, and a packet encrypted under the NEW key decrypts cleanly.
    let (sctx, rctx) = shared_contexts(CipherMode::Ctr);
    let mut sender = Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(1),
        recv_isn: Number::new(0),
        send_buf_size: 256,
        recv_buf_size: 256,
        fc: 256,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Even,
        crypto: Some(sctx),
        passphrase: PASS.to_string(),
        km_refresh_rate: 20,
        km_pre_announce: 4,
        ..ConnConfig::default()
    });
    let mut receiver = Connection::new(ConnConfig {
        peer_socket_id: 9,
        send_isn: Number::new(0),
        recv_isn: Number::new(1),
        send_buf_size: 256,
        recv_buf_size: 256,
        fc: 256,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Even,
        crypto: Some(rctx),
        passphrase: PASS.to_string(),
        ..ConnConfig::default()
    });

    // Drive the sender to the pre-announce point (packet 16) and relay the KMREQ.
    for _ in 0..16 {
        sender.check_key_rotation(ts(0));
    }
    let kmreq = ctrl_of(&mut sender, ts(0), CtrlType::USER).expect("KMREQ");
    receiver.handle_packet(ts(0), kmreq);
    let kmrsp = ctrl_of(&mut receiver, ts(0), CtrlType::USER).expect("KMRSP");
    sender.handle_packet(ts(0), kmrsp);
    assert!(sender.km_pending_confirmed);

    // Drive through the switch point (packet 20): the active key flips to odd.
    for _ in 0..4 {
        sender.check_key_rotation(ts(0));
    }
    assert_eq!(sender.active_key, PacketEncryption::Odd);

    // A payload written now is stamped + encrypted with the new (odd) key.
    sender.write(ts(0), b"after the rekey").unwrap();
    let pkt = drain(&mut sender, ts(0))
        .into_iter()
        .find(|p| p.header.data().is_some())
        .expect("a data packet");
    assert_eq!(pkt.header.data().unwrap().encryption, PacketEncryption::Odd);
    assert_ne!(&pkt.data[..], b"after the rekey", "ciphertext on the wire");

    // The receiver decrypts it with the odd key it installed from the KMREQ.
    receiver.handle_packet(ts(0), pkt);
    assert_eq!(receiver.read(ts(0)), Some(b"after the rekey".to_vec()));
    assert_eq!(receiver.stats(ts(0), false).recv_undecrypt, 0);
}

#[test]
fn peer_error_reported_once_then_clears() {
    let mut c = file_conn(100, 64);

    // The peer reports an unrecoverable error via UMSG_PEERERROR.
    let mut pe = Packet::new_control(None, CtrlType::PEER_ERROR, 99, 0);
    if let HeaderBody::Control(h) = &mut pe.header.body {
        h.type_specific = crate::errors::PEER_ERROR_FILE_SYSTEM;
    }
    pe.set_data(bytes::Bytes::from_static(&[0, 0, 0, 0]));
    c.handle_packet(ts(0), pe);
    assert_eq!(
        c.stats(ts(0), false).peer_error_code,
        crate::errors::PEER_ERROR_FILE_SYSTEM
    );

    // Exactly one write surfaces the error; the next write proceeds normally.
    assert_eq!(c.write(ts(0), b"payload"), Err(Error::PeerError));
    assert!(c.write(ts(0), b"payload").is_ok(), "the error is one-shot");
}

#[test]
fn queue_peer_error_emits_control_with_code() {
    let mut c = file_conn(100, 64);
    c.queue_peer_error(ts(0), crate::errors::PEER_ERROR_FILE_SYSTEM);
    let p = ctrl_of(&mut c, ts(0), CtrlType::PEER_ERROR).expect("a PEERERROR control");
    assert_eq!(
        p.header.control().unwrap().type_specific,
        crate::errors::PEER_ERROR_FILE_SYSTEM
    );
}

#[test]
fn rekey_holds_old_key_until_unacked_retransmit_drains() {
    // Retransmissions are encrypted from buffered plaintext. Keep the old key
    // until its unacknowledged packets drain, or retransmission would fail.
    let mut s = rekey_sender(20, 4);
    // Send one packet (seq 1, stamped with the even key) and leave it unacked.
    s.write(ts(0), b"old-key payload").unwrap();
    let first = s.poll_transmit(ts(0)).expect("a data packet");
    assert_eq!(
        first.header.data().unwrap().encryption,
        PacketEncryption::Even
    );

    // Drive past the switch (packet 20) and well past the decommission grace
    // (4 packets), but before a second pre-announce (packet 16 of the new cycle),
    // WITHOUT acknowledging seq 1.
    for _ in 0..30 {
        s.check_key_rotation(ts(0));
    }
    assert_eq!(s.active_key, PacketEncryption::Odd, "active key switched");
    assert!(
        s.km_decommission,
        "old key still pending — seq 1 is unacked"
    );

    // A NAK for seq 1 must still retransmit it (the even key is held, not cleared).
    let mut nak = Packet::new_control(None, CtrlType::NAK, 5, 0);
    nak.marshal_cif(&CifNak { loss_list: vec![1] }).unwrap();
    s.handle_packet(ts(0), nak);
    let rx = ctrl_of_data_retransmit(&mut s, ts(0))
        .expect("seq 1 must be retransmitted, not dropped for want of its key");
    assert_eq!(rx.header.data().unwrap().sequence_number, 1);
    assert_eq!(rx.header.data().unwrap().encryption, PacketEncryption::Even);

    // Once seq 1 is acknowledged, the next rotation cycle can decommission it.
    s.handle_packet(ts(0), full_ack(2, 100, 5)); // ack through seq 1
    s.check_key_rotation(ts(0));
    assert!(
        !s.km_decommission,
        "old key decommissioned after its packet drained"
    );
}

#[test]
fn bad_kmreq_does_not_poison_established_context() {
    // A forged KMREQ must not corrupt the salt, cipher mode, or keys still
    // needed to decrypt in-flight packets.
    let (sctx, rctx) = shared_contexts(CipherMode::Ctr);
    let mut sender = crypto_conn(Some(sctx), 1, 0);
    let mut receiver = Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(0),
        recv_isn: Number::new(1),
        send_buf_size: 64,
        recv_buf_size: 64,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        active_key: PacketEncryption::Even,
        crypto: Some(rctx),
        passphrase: PASS.to_string(),
        ..ConnConfig::default()
    });

    // A forged KMREQ: a foreign context (different random salt) wrapped under the
    // wrong passphrase. It parses as a valid CIF but cannot be unwrapped.
    let foreign = Context::new_with_mode(16, CipherMode::Ctr).unwrap();
    let mut km = CifKeyMaterial::default();
    foreign
        .marshal_km(&mut km, "an-utterly-wrong-key", PacketEncryption::Both)
        .unwrap();
    receiver.handle_packet(ts(0), km_packet(SubType::KMREQ, &km));
    assert_eq!(
        receiver.stats(ts(0), false).rcv_km_state,
        KmState::BadSecret
    );

    // The receiver's crypto context is intact: a packet encrypted under the
    // ORIGINAL shared key still decrypts.
    sender.write(ts(0), b"still readable").unwrap();
    let p = drain(&mut sender, ts(0))
        .into_iter()
        .find(|p| p.header.data().is_some())
        .expect("a data packet");
    receiver.handle_packet(ts(0), p);
    assert_eq!(receiver.read(ts(0)), Some(b"still readable".to_vec()));
    assert_eq!(
        receiver.stats(ts(0), false).recv_undecrypt,
        0,
        "context must not be poisoned"
    );
}

/// A file-mode receiver with a configured reorder tolerance (`SRTO_LOSSMAXTTL`).
fn recv_conn_ttl(recv_isn: u32, loss_max_ttl: i32) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 7,
        recv_isn: Number::new(recv_isn),
        recv_buf_size: 64,
        send_buf_size: 64,
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        loss_max_ttl,
        ..ConnConfig::default()
    })
}

/// A live sender with explicit MaxBW (auto input-rate off) and a retransmit cap.
fn sender_conn(max_bw: i64, max_rexmit_bw: i64, payload: usize) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(0),
        send_buf_size: 64,
        fc: 8192,
        payload_size: payload,
        max_bw,
        max_rexmit_bw,
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    })
}

/// A full ACK carrying a specific ACK control sequence number (`type_specific`).
fn full_ack_no(ackno: u32, peer: u32) -> Packet {
    let ack = CifAck {
        last_ack_packet_sequence_number: 0,
        available_buffer_size: 8192,
        ..CifAck::default()
    };
    let mut p = Packet::new_control(None, CtrlType::ACK, peer, 0);
    p.set_data(ack.marshal_cif().unwrap());
    if let crate::packet::HeaderBody::Control(c) = &mut p.header.body {
        c.type_specific = ackno;
    }
    p
}

#[test]
fn reorder_tolerance_defers_immediate_nak() {
    // With LOSSMAXTTL > 0 a gap is NOT NAK'd immediately; the loss is deferred
    // so out-of-order packets can still arrive (contrast `gap_triggers_immediate_nak`).
    let mut c = recv_conn_ttl(0, 5);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(2, b"c")); // gap at seq 1

    assert!(
        ctrl_of(&mut c, ts(0), CtrlType::NAK).is_none(),
        "NAK must be deferred under reorder tolerance"
    );
    assert_eq!(c.stats(ts(0), false).sent_naks, 0);
}

#[test]
fn reorder_tolerance_nak_fires_after_ttl_expires() {
    // The deferred loss is reported once its TTL drains (one tick per received
    // in-buffer packet): seq 2 pushes ttl=2, then it decrements on each arrival.
    let mut c = recv_conn_ttl(0, 2);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(2, b"c")); // gap [1]; ttl 2 -> 1
    c.handle_packet(ts(0), data_pkt(3, b"d")); // ttl 1 -> 0
    assert_eq!(c.stats(ts(0), false).sent_naks, 0, "still deferred");
    c.handle_packet(ts(0), data_pkt(4, b"e")); // ttl <= 0 -> expire + NAK

    let nak = ctrl_of(&mut c, ts(0), CtrlType::NAK).expect("the deferred NAK fires");
    assert_eq!(nak.unmarshal_cif::<CifNak>().unwrap().loss_list, vec![1]);
    assert_eq!(c.stats(ts(0), false).sent_naks, 1);
}

#[test]
fn max_rexmit_bw_throttles_retransmits() {
    // The token bucket starts with a 100ms burst = max_rexmit_bw/10 = 350 bytes,
    // enough for exactly 3 of the 100-byte retransmits at a single `now`.
    let mut c = sender_conn(1_000_000_000, 3_500, 100);
    for _ in 0..10u32 {
        c.write(ts(0), &[b'x'; 100]).unwrap();
    }
    let _ = drain(&mut c, ts(0)); // first transmission

    c.handle_packet(ts(1_000_000), make_nak((0..10).collect()));
    let retx = drain(&mut c, ts(1_000_000))
        .into_iter()
        .filter(|p| p.header.data().is_some_and(|d| d.retransmitted))
        .count();
    assert_eq!(retx, 3, "retransmits capped by the bandwidth limiter");
}

#[test]
fn retransmits_unlimited_without_rexmit_cap() {
    // With max_rexmit_bw = 0 there is no shaper: every NAK'd packet retransmits.
    let mut c = sender_conn(1_000_000_000, 0, 100);
    for _ in 0..10u32 {
        c.write(ts(0), &[b'x'; 100]).unwrap();
    }
    let _ = drain(&mut c, ts(0));

    c.handle_packet(ts(1_000_000), make_nak((0..10).collect()));
    let retx = drain(&mut c, ts(1_000_000))
        .into_iter()
        .filter(|p| p.header.data().is_some_and(|d| d.retransmitted))
        .count();
    assert_eq!(retx, 10);
}

#[test]
fn ackack_throttled_and_resent() {
    let mut c = recv_conn(0);

    // First full ACK -> ACKACK sent.
    c.handle_packet(ts(0), full_ack_no(10, 7));
    assert_eq!(c.stats(ts(0), false).sent_ackacks, 1);

    // A different ACK seqno within the SYN interval is throttled.
    c.handle_packet(ts(5_000), full_ack_no(11, 7));
    assert_eq!(
        c.stats(ts(0), false).sent_ackacks,
        1,
        "throttled within the SYN interval"
    );

    // The SAME ACK seqno repeating means our ACKACK was lost -> resend it.
    c.handle_packet(ts(6_000), full_ack_no(10, 7));
    assert_eq!(
        c.stats(ts(0), false).sent_ackacks,
        2,
        "resent on a repeated ACK seqno"
    );

    // Once the SYN interval has elapsed, a new ACK seqno gets its ACKACK.
    c.handle_packet(ts(20_000), full_ack_no(12, 7));
    assert_eq!(
        c.stats(ts(0), false).sent_ackacks,
        3,
        "sent after the SYN interval elapses"
    );
}

#[test]
fn auto_input_rate_tracks_source_rate() {
    // MaxBW = 0 and InputBW = 0 in live mode enables auto input-rate sampling.
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(0),
        send_buf_size: 512,
        fc: 512,
        payload_size: 1000,
        max_bw: 0,
        input_bw: 0,
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    });

    // Baseline: with no sample yet, pacing runs at the controller default (fast).
    let before = c.stats(ts(0), false).pkt_send_period_us;

    // Write a 1000-byte packet every 1 ms: a ~1 MB/s source. The first write only
    // seeds the window; >50 packets in fast-start triggers an early rate update.
    let payload = [0u8; 1000];
    for i in 0..=60i64 {
        c.write(ts(i * 1_000), &payload).unwrap();
    }
    // Apply the sampled rate to the controller (a periodic tick does this).
    c.handle_timeout(ts(100_000));

    let after = c.stats(ts(0), false).pkt_send_period_us;
    assert!(
        after > before * 20,
        "auto-rate must lower pacing toward the source rate (before={before}, after={after})"
    );
    assert!(
        (300..=2_000).contains(&after),
        "pacing interval should track the ~1 MB/s source, got {after}us"
    );
}

/// Drives `c` with contiguous packets from `from` until a NAK is queued, or the
/// range is exhausted. Returns the NAK's loss list.
fn run_until_nak(c: &mut Connection, from: u32, to: u32) -> Vec<u32> {
    for s in from..to {
        c.handle_packet(ts(0), data_pkt(s, b"x"));
        if let Some(p) = ctrl_of(c, ts(0), CtrlType::NAK) {
            return p.unmarshal_cif::<CifNak>().unwrap().loss_list;
        }
    }
    panic!("no NAK fired in [{from}, {to})");
}

#[test]
fn belated_arrival_cancels_pending_nak() {
    // A deferred loss whose packet later arrives (re-delivered as a duplicate —
    // the only way to drive the belated branch) is removed from the fresh-loss
    // deque, so no NAK fires even after the TTL window would have elapsed
    // (exercises fresh_loss_remove single-element delete).
    let mut c = recv_conn_ttl(0, 3);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(2, b"c")); // gap [1] deferred, ttl=3
    c.handle_packet(ts(0), data_pkt(1, b"b")); // fills the gap (inserted)
    c.handle_packet(ts(0), data_pkt(1, b"b")); // duplicate -> belated -> unlose removes {1}

    // Drive well past the original TTL; with the entry removed, no NAK fires.
    for s in 3..12u32 {
        c.handle_packet(ts(0), data_pkt(s, b"x"));
    }
    assert_eq!(
        c.stats(ts(0), false).sent_naks,
        0,
        "the belated arrival cancelled the deferred NAK"
    );
}

#[test]
fn belated_edge_arrivals_shrink_fresh_loss_range() {
    // Belated arrivals at the front and back of a deferred range shrink it from
    // both ends (fresh_loss_remove shrink-front then shrink-back); only the
    // still-missing middle is NAK'd on expiry.
    let mut c = recv_conn_ttl(0, 20);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(4, b"e")); // gap [1,3] deferred
    c.handle_packet(ts(0), data_pkt(1, b"b")); // fill front (inserted)
    c.handle_packet(ts(0), data_pkt(3, b"d")); // fill back (inserted)
    c.handle_packet(ts(0), data_pkt(1, b"b")); // dup -> shrink-front -> [2,3]
    c.handle_packet(ts(0), data_pkt(3, b"d")); // dup -> shrink-back  -> [2,2]

    assert_eq!(run_until_nak(&mut c, 5, 40), vec![2]);
}

#[test]
fn belated_middle_arrival_splits_fresh_loss_range() {
    // A belated arrival in the middle of a deferred range splits it in two; the
    // eventual NAK omits only the arrived sequence (fresh_loss_remove split).
    let mut c = recv_conn_ttl(0, 20);
    c.handle_packet(ts(0), data_pkt(0, b"a"));
    c.handle_packet(ts(0), data_pkt(4, b"e")); // gap [1,3] deferred
    c.handle_packet(ts(0), data_pkt(2, b"c")); // fill middle (inserted)
    c.handle_packet(ts(0), data_pkt(2, b"c")); // dup -> split [1,1] + [3,3]

    assert_eq!(run_until_nak(&mut c, 5, 40), vec![1, 3]);
}

#[test]
fn rexmit_bucket_refills_over_elapsed_time() {
    // After the first tick seeds the bucket, one elapsed second fills it to
    // capacity so this later loss burst is not throttled.
    let mut c = sender_conn(1_000_000_000, 3_500, 100);
    // An inbound packet seeds the bucket's refill epoch at t0 (via the sans-io
    // first-`now` hook) without arming the periodic tick that would make drain()
    // spin.
    let mut ka = Packet::new_control(None, CtrlType::KEEPALIVE, 0, 0);
    ka.set_data(bytes::Bytes::from_static(&[0, 0, 0, 0]));
    c.handle_packet(ts(0), ka);
    for _ in 0..10u32 {
        c.write(ts(0), &[b'x'; 100]).unwrap();
    }
    let _ = drain(&mut c, ts(0));

    c.handle_packet(ts(1_000_000), make_nak((0..10).collect())); // 1s later
    let retx = drain(&mut c, ts(1_000_000))
        .into_iter()
        .filter(|p| p.header.data().is_some_and(|d| d.retransmitted))
        .count();
    assert_eq!(retx, 10, "a full second refills the bucket to its cap");
}

use crate::msgctrl::MsgCtrl;

/// Builds an inbound data packet with explicit message number and position.
fn data_pkt_full(
    seq: u32,
    msgno: u32,
    pos: crate::packet::PacketPosition,
    payload: &[u8],
) -> Packet {
    let mut p = Packet::new_data(None, seq, 0, 0, bytes::Bytes::copy_from_slice(payload));
    if let crate::packet::HeaderBody::Data(d) = &mut p.header.body {
        d.message_number = msgno;
        d.position = pos;
    }
    p
}

#[test]
fn msgctrl_live_constructor_defaults_in_order() {
    assert!(!MsgCtrl::default().in_order);
    assert!(MsgCtrl::live().in_order);
}

#[test]
fn msgctrl_src_time_used_raw_no_base_subtraction() {
    // Explicit source timestamps are stamped directly; only default timestamps
    // are adjusted by `snd_ts_base`.
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_isn: Number::new(0),
        send_buf_size: 64,
        fc: 8192,
        payload_size: 100,
        max_bw: 1_000_000,
        snd_ts_base: 500,
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    });

    let mc = MsgCtrl {
        src_time: Some(Timestamp(0xABCD)),
        ..MsgCtrl::live()
    };
    c.write_msg_ctrl(ts(10_000), b"x", &mc).unwrap();
    let p = c.poll_transmit(ts(10_000)).expect("data packet");
    // Raw src_time on the wire — NOT reduced by snd_ts_base.
    assert_eq!(p.header.timestamp, 0xABCD);

    // A plain write uses now - snd_ts_base.
    c.write(ts(20_000), b"y").unwrap();
    let p2 = c.poll_transmit(ts(20_000)).expect("data packet");
    assert_eq!(
        p2.header.timestamp,
        ts(20_000).srt_timestamp().wrapping_sub(500)
    );
}

#[test]
fn msgctrl_src_time_zero_falls_back_to_default() {
    // A source timestamp that wraps to zero is treated as unset.
    let mut c = sender_conn(1_000_000, 0, 100);
    let mc = MsgCtrl {
        src_time: Some(Timestamp(0)),
        ..MsgCtrl::live()
    };
    c.write_msg_ctrl(ts(7_000), b"x", &mc).unwrap();
    let p = c.poll_transmit(ts(7_000)).expect("data packet");
    assert_eq!(p.header.timestamp, ts(7_000).srt_timestamp());
}

#[test]
fn msgctrl_in_order_flag_honored_verbatim() {
    let mut c = sender_conn(1_000_000, 0, 100);
    // An explicit false ordering flag also applies to live connections.
    let mc_off = MsgCtrl {
        in_order: false,
        ..MsgCtrl::default()
    };
    c.write_msg_ctrl(ts(0), b"a", &mc_off).unwrap();
    assert!(!c.poll_transmit(ts(0)).unwrap().header.data().unwrap().order);

    let mc_on = MsgCtrl::live(); // in_order = true
    c.write_msg_ctrl(ts(0), b"b", &mc_on).unwrap();
    assert!(c.poll_transmit(ts(0)).unwrap().header.data().unwrap().order);
}

#[test]
fn plain_live_write_defaults_in_order_on() {
    // Live connections request in-order delivery by default.
    let mut live = sender_conn(1_000_000, 0, 100);
    live.write(ts(0), b"x").unwrap();
    assert!(
        live.poll_transmit(ts(0))
            .unwrap()
            .header
            .data()
            .unwrap()
            .order
    );

    // File connections default to out-of-order.
    let mut file = file_conn(100, 8192);
    file.write(ts(0), b"x").unwrap();
    assert!(
        !file
            .poll_transmit(ts(0))
            .unwrap()
            .header
            .data()
            .unwrap()
            .order
    );
}

#[test]
fn msgctrl_ttl_drops_expired_and_sends_dropreq() {
    // File mode so the only sender drop in play is the per-message TTL (the
    // TSBPD too-late drop is live-only).
    let mut c = file_conn(100, 8192);
    let ttl = MsgCtrl {
        msg_ttl: Duration::from_millis(100),
        ..MsgCtrl::default()
    };
    c.write_msg_ctrl(ts(1_000), b"ttl", &ttl).unwrap(); // seq 0, expires
    c.write(ts(1_000), b"keep").unwrap(); // seq 1, no TTL
    assert_eq!(c.flight_size(), 2);
    let _ = drain(&mut c, ts(1_000)); // flush the initial transmits

    // Tick well past the TTL (100ms): seq 0 expires, seq 1 survives.
    c.handle_timeout(ts(300_000));
    assert_eq!(c.flight_size(), 1, "the TTL-tagged packet was dropped");

    let dr = ctrl_of(&mut c, ts(300_000), CtrlType::DROPREQ).expect("a DROPREQ");
    let cif = dr.unmarshal_cif::<crate::packet::CifDropReq>().unwrap();
    assert_eq!((cif.first_seq_no, cif.last_seq_no), (0, 0));
    assert_eq!(c.stats(ts(0), false).sent_dropped, 1);
}

#[test]
fn ttl_dropped_packet_not_transmitted_from_data_queue() {
    // TTL expiry must also suppress a queued first-transmit clone. Sending it
    // after DROPREQ would resurrect data the peer was told to skip.
    let mut c = file_conn(100, 8192);
    let ttl = MsgCtrl {
        msg_ttl: Duration::from_millis(100),
        ..MsgCtrl::default()
    };
    c.write_msg_ctrl(ts(1_000), b"stale", &ttl).unwrap(); // seq 0, not yet sent
    c.write(ts(1_000), b"good").unwrap(); // seq 1
    // Deliberately do NOT flush: both clones wait in data_queue.
    c.handle_timeout(ts(300_000)); // expires + drops seq 0 from the send buffer
    assert_eq!(c.flight_size(), 1);

    // Sweep the transmit path forward manually (poll_timeout is unsafe after
    // handle_timeout — stale next_tick). Collect every emitted data sequence.
    let mut now = ts(300_000);
    let mut data_seqs = Vec::new();
    for _ in 0..50 {
        match c.poll_transmit(now) {
            Some(p) => {
                if let Some(d) = p.header.data() {
                    data_seqs.push(d.sequence_number);
                }
            }
            None => now = Timestamp(now.0 + 50_000),
        }
    }
    assert!(
        !data_seqs.contains(&0),
        "TTL-dropped packet 0 must not be sent"
    );
    assert!(data_seqs.contains(&1), "live packet 1 must still be sent");
}

#[test]
fn has_msg_ttl_gate_self_clears() {
    // Stop scanning once no TTL-tagged entries remain.
    let mut c = file_conn(100, 8192);
    let ttl = MsgCtrl {
        msg_ttl: Duration::from_millis(100),
        ..MsgCtrl::default()
    };
    c.write_msg_ctrl(ts(1_000), b"x", &ttl).unwrap();
    assert!(c.has_msg_ttl);
    c.handle_timeout(ts(300_000)); // expires the only TTL packet
    assert!(
        !c.has_msg_ttl,
        "the scan gate clears once no TTL entries remain"
    );

    // And it clears when the TTL packet is ACKed (delivered) rather than expired.
    let mut c2 = file_conn(100, 8192);
    let long = MsgCtrl {
        msg_ttl: Duration::from_secs(60),
        ..MsgCtrl::default()
    };
    c2.write_msg_ctrl(ts(0), b"y", &long).unwrap();
    assert!(c2.has_msg_ttl);
    let _ = drain(&mut c2, ts(0));
    c2.handle_packet(ts(0), full_ack(1, 100, 0)); // ack seq 0
    assert_eq!(c2.flight_size(), 0);
    c2.handle_timeout(ts(1_000));
    assert!(!c2.has_msg_ttl, "ACKed TTL packet also clears the gate");
}

#[test]
fn no_ttl_means_no_expiry_scan() {
    // Without a per-message TTL, packets are never TTL-dropped no matter how long
    // they sit (has_msg_ttl gates the scan off).
    let mut c = file_conn(100, 8192);
    c.write(ts(1_000), b"a").unwrap();
    let _ = drain(&mut c, ts(1_000));
    c.handle_timeout(ts(60_000_000)); // 60s later
    assert_eq!(c.flight_size(), 1);
    assert_eq!(c.stats(ts(0), false).sent_dropped, 0);
}

#[test]
fn read_ctrl_populates_metadata_stream() {
    // File/stream mode: metadata comes from each delivered packet.
    let mut c = recv_conn(0);
    c.handle_packet(
        ts(0),
        data_pkt_full(0, 7, crate::packet::PacketPosition::Single, b"AB"),
    );
    let (data, ctrl) = c.read_ctrl(ts(0)).expect("a message");
    assert_eq!(data, b"AB");
    assert_eq!(ctrl.pkt_seq, 0);
    assert_eq!(ctrl.msg_no, 7);
    assert_eq!(ctrl.boundary, crate::packet::PacketPosition::Single as i32);
}

#[test]
fn read_ctrl_metadata_of_reassembled_message() {
    // Reassembled messages use the last fragment's sequence and the first
    // fragment's message number and boundary.
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 7,
        recv_isn: Number::new(0),
        recv_buf_size: 64,
        send_buf_size: 64,
        congestion: CongestionType::File,
        message_api: true,
        payload_size: 100,
        ..ConnConfig::default()
    });
    c.handle_packet(
        ts(0),
        data_pkt_full(0, 9, crate::packet::PacketPosition::First, b"AB"),
    );
    c.handle_packet(
        ts(0),
        data_pkt_full(1, 9, crate::packet::PacketPosition::Last, b"CD"),
    );
    let (data, ctrl) = c.read_ctrl(ts(0)).expect("a reassembled message");
    assert_eq!(data, b"ABCD");
    assert_eq!(
        ctrl.pkt_seq, 1,
        "pkt_seq is the last fragment's seq (dedup key)"
    );
    assert_eq!(ctrl.msg_no, 9);
    assert_eq!(ctrl.boundary, crate::packet::PacketPosition::First as i32);
}

#[test]
fn sockopt_maxbw_roundtrip_and_repaces() {
    let mut c = sender_conn(1_000, 0, 100); // small MaxBW → large interval
    assert_eq!(
        c.get_option(SockOpt::MaxBw).unwrap(),
        SockOptValue::I64(1_000)
    );
    let slow = c.stats(ts(0), false).pkt_send_period_us;

    c.set_option(SockOpt::MaxBw, SockOptValue::I64(2_000_000))
        .unwrap();
    assert_eq!(
        c.get_option(SockOpt::MaxBw).unwrap(),
        SockOptValue::I64(2_000_000)
    );
    let fast = c.stats(ts(0), false).pkt_send_period_us;
    assert!(fast < slow, "raising MaxBW shortens the packet interval");
}

#[test]
fn sockopt_maxbw_zero_substitutes_default() {
    let mut c = sender_conn(50_000, 0, 100);
    c.set_option(SockOpt::MaxBw, SockOptValue::I64(0)).unwrap();
    assert_eq!(
        c.get_option(SockOpt::MaxBw).unwrap(),
        SockOptValue::I64(crate::config::DEFAULT_MAX_BW)
    );
}

#[test]
fn sockopt_writable_roundtrips() {
    let mut c = sender_conn(1_000_000, 0, 100);
    let cases: &[(SockOpt, SockOptValue)] = &[
        (SockOpt::OverheadBw, SockOptValue::I32(40)),
        (SockOpt::MinInputBw, SockOptValue::I64(123_456)),
        (SockOpt::SndDropDelay, SockOptValue::I32(250)),
        (SockOpt::LossMaxTtl, SockOptValue::I32(8)),
        (SockOpt::SndSyn, SockOptValue::Bool(false)),
        (SockOpt::RcvSyn, SockOptValue::Bool(false)),
        (
            SockOpt::Linger,
            SockOptValue::Duration(Duration::from_secs(3)),
        ),
        (
            SockOpt::SndTimeo,
            SockOptValue::Duration(Duration::from_millis(50)),
        ),
        (
            SockOpt::RcvTimeo,
            SockOptValue::Duration(Duration::from_millis(75)),
        ),
    ];
    for (opt, val) in cases {
        c.set_option(*opt, val.clone()).unwrap();
        assert_eq!(&c.get_option(*opt).unwrap(), val, "round-trip for {opt:?}");
    }
}

#[test]
fn sockopt_linger_clamped_to_max() {
    let mut c = sender_conn(1_000_000, 0, 100);
    c.set_option(
        SockOpt::Linger,
        SockOptValue::Duration(Duration::from_secs(9999)),
    )
    .unwrap();
    assert_eq!(
        c.get_option(SockOpt::Linger).unwrap(),
        SockOptValue::Duration(crate::config::MAX_LINGER)
    );
}

#[test]
fn sockopt_loss_max_ttl_set_updates_reorder_tolerance() {
    let mut c = sender_conn(1_000_000, 0, 100); // constructed with loss_max_ttl 0
    assert_eq!(c.max_reorder_tolerance, 0);
    c.set_option(SockOpt::LossMaxTtl, SockOptValue::I32(6))
        .unwrap();
    // Updating the reorder limit resets both its ceiling and current value.
    assert_eq!(c.max_reorder_tolerance, 6);
    assert_eq!(c.reorder_tolerance, 6);
}

#[test]
fn sockopt_input_bw_disables_auto_sampling() {
    // An auto-capable (live, no MaxBW) sender samples by default.
    let mut c = Connection::new(ConnConfig {
        peer_socket_id: 99,
        send_buf_size: 64,
        fc: 8192,
        payload_size: 100,
        max_bw: 0,
        congestion: CongestionType::Live,
        message_api: true,
        ..ConnConfig::default()
    });
    assert!(c.input_rate_enabled);

    c.set_option(SockOpt::InputBw, SockOptValue::I64(500_000))
        .unwrap();
    assert!(!c.input_rate_enabled, "a manual InputBW stops the sampler");
    assert_eq!(
        c.get_option(SockOpt::InputBw).unwrap(),
        SockOptValue::I64(500_000)
    );

    c.set_option(SockOpt::InputBw, SockOptValue::I64(0))
        .unwrap();
    assert!(c.input_rate_enabled, "InputBW=0 returns to auto sampling");
}

#[test]
fn sockopt_readonly_and_type_errors() {
    let mut c = sender_conn(1_000_000, 0, 100);
    assert!(matches!(
        c.set_option(SockOpt::Rtt, SockOptValue::I64(5)),
        Err(Error::ReadOnlyOption)
    ));
    // Wrong value type.
    assert!(matches!(
        c.set_option(SockOpt::MaxBw, SockOptValue::Bool(true)),
        Err(Error::InvalidOptionValue)
    ));
    // Out-of-range overhead (must be 5..=100).
    assert!(matches!(
        c.set_option(SockOpt::OverheadBw, SockOptValue::I32(200)),
        Err(Error::InvalidOptionValue)
    ));
    // Negative bandwidth.
    assert!(matches!(
        c.set_option(SockOpt::MaxBw, SockOptValue::I64(-1)),
        Err(Error::InvalidOptionValue)
    ));
}

#[test]
fn sockopt_readonly_getters() {
    let c = recv_conn(5); // file mode, recv_isn 5, payload 100
    assert_eq!(
        c.get_option(SockOpt::PeerIsn).unwrap(),
        SockOptValue::U32(5)
    );
    assert_eq!(
        c.get_option(SockOpt::Mss).unwrap(),
        SockOptValue::I32((100 + crate::packet::WIRE_HEADER_SIZE) as i32)
    );
    assert_eq!(
        c.get_option(SockOpt::Congestion).unwrap(),
        SockOptValue::Str("file".to_string())
    );
    assert_eq!(
        c.get_option(SockOpt::MessageApi).unwrap(),
        SockOptValue::Bool(false)
    );
    assert_eq!(
        c.get_option(SockOpt::Version).unwrap(),
        SockOptValue::U32(crate::handshake::SRT_VERSION)
    );
    // StreamId is an io-edge concern; the core rejects it.
    assert!(matches!(
        c.get_option(SockOpt::StreamId),
        Err(Error::InvalidOption)
    ));
}

#[test]
fn conn_state_transitions() {
    let mut c = recv_conn(0);
    assert_eq!(c.conn_state(), ConnState::Connected);
    assert_eq!(
        c.get_option(SockOpt::State).unwrap(),
        SockOptValue::State(ConnState::Connected)
    );

    c.handle_packet(ts(0), Packet::new_control(None, CtrlType::SHUTDOWN, 0, 0));
    assert_eq!(c.conn_state(), ConnState::Closed);
}

#[test]
fn conn_state_broken_on_idle_timeout() {
    let mut c = recv_conn(0);
    c.handle_packet(ts(0), data_pkt(0, b"x")); // sets last_recv_time
    // Tick repeatedly far past the idle timeout to bump exp_count past the cap.
    for _ in 0..20u32 {
        c.handle_timeout(ts(10_000_000)); // 10s; idle timeout default 5s
    }
    assert_eq!(c.conn_state(), ConnState::Broken);
}

#[test]
fn poll_events_reflect_buffers_and_error() {
    let mut c = recv_conn(0);
    // Send buffer empty-but-available → writable; nothing to read.
    assert_eq!(c.poll_events() & EVENT_OUT, EVENT_OUT);
    assert_eq!(c.poll_events() & EVENT_IN, 0);

    c.handle_packet(ts(0), data_pkt(0, b"x"));
    assert_eq!(
        c.poll_events() & EVENT_IN,
        EVENT_IN,
        "readable after a packet"
    );

    c.handle_packet(ts(0), Packet::new_control(None, CtrlType::SHUTDOWN, 0, 0));
    assert_eq!(c.poll_events(), EVENT_ERR, "terminal → ERR alone");
}

const H: u64 = crate::packet::WIRE_HEADER_SIZE as u64; // 44

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 0.01, "expected ~{b}, got {a}");
}

#[test]
fn stats_header_overhead_and_unique_split() {
    let mut c = file_conn(100, 8192);
    for _ in 0..3 {
        c.write(ts(0), b"ab").unwrap(); // 2 bytes each
    }
    let _ = drain(&mut c, ts(0));

    let s = c.stats(ts(0), false);
    assert_eq!(s.sent_packets, 3);
    assert_eq!(s.sent_bytes, 6);
    // No retransmits yet → unique == total.
    assert_eq!(s.sent_unique_packets, 3);
    assert_eq!(s.sent_unique_bytes, 6);
    // Totals add the 44-byte wire header per packet.
    assert_eq!(s.sent_total_bytes, 6 + 3 * H);
    assert_eq!(s.sent_unique_total_bytes, 6 + 3 * H);
    // Cumulative mode: the interval bitrates are zero.
    assert_eq!(s.mbps_send_rate, 0.0);
    assert_eq!(s.mbps_recv_rate, 0.0);
    // Negotiated MSS = payload + header.
    assert_eq!(s.negotiated_mss, 100 + H as i32);
}

#[test]
fn stats_loss_rates() {
    // Receiver: a skipped gap drives recv_loss_rate = dropped / (recv + dropped).
    let mut r = live_recv(0, true);
    r.handle_timeout(ts(0)); // seed base
    r.handle_packet(ts(0), data_pkt_ts(2, 0, b"c")); // gap at 0,1; seq 2 due at 0.1s
    assert_eq!(r.read(ts(150_000)), Some(b"c".to_vec())); // skips 0,1 as too-late
    let rs = r.stats(ts(150_000), false);
    assert_eq!(rs.recv_dropped, 2);
    approx(rs.recv_loss_rate, 2.0 / 3.0 * 100.0); // 2 dropped of (1 recv + 2 dropped)

    // Sender: a NAK marks loss → send_loss_rate = lost / sent.
    let mut snd = file_conn(100, 8192);
    for _ in 0..3 {
        snd.write(ts(0), b"x").unwrap();
    }
    let _ = drain(&mut snd, ts(0));
    snd.handle_packet(ts(0), make_nak(vec![0]));
    let ss = snd.stats(ts(0), false);
    assert_eq!(ss.lost_packets, 1);
    approx(ss.send_loss_rate, 1.0 / 3.0 * 100.0);
}

#[test]
fn stats_clear_interval_resets_counters_keeps_instantaneous() {
    let mut c = file_conn(100, 8192);
    // Seed start_time via an inbound packet (NOT handle_timeout, which leaves a
    // stale next_tick that makes a later drain() loop forever).
    c.handle_packet(ts(0), Packet::new_control(None, CtrlType::KEEPALIVE, 0, 0));
    for _ in 0..2 {
        c.write(ts(0), b"ab").unwrap();
    }
    let _ = drain(&mut c, ts(0));

    // First clear: baseline = everything so far.
    let _ = c.stats(ts(1_000_000), true);

    // More traffic in the next interval.
    for _ in 0..3 {
        c.write(ts(1_000_000), b"ab").unwrap();
    }
    let _ = drain(&mut c, ts(1_000_000));

    let iv = c.stats(ts(2_000_000), true);
    // Counter fields are deltas: only the 3 new packets.
    assert_eq!(iv.sent_packets, 3);
    assert_eq!(iv.sent_bytes, 6);
    // Instantaneous fields reflect the live total (5 packets buffered, none ACKed).
    assert_eq!(iv.send_buf_packets, 5);
    // Interval bitrate is now populated (3·(2+44) bytes over 1 s).
    let want_mbps = (3 * (2 + H)) as f64 * 8.0 / 1_000_000.0 / 1.0;
    approx(iv.mbps_send_rate, want_mbps);

    // A following clear with no traffic yields zero deltas.
    let iv2 = c.stats(ts(3_000_000), true);
    assert_eq!(iv2.sent_packets, 0);
    assert_eq!(iv2.send_buf_packets, 5); // instantaneous unchanged
}

#[test]
fn snd_duration_accumulates_and_drains() {
    let mut c = live_conn(100, 8192, 5);
    c.write(ts(1_000), b"hello").unwrap(); // sets snd_busy_since = 1_000

    // The pending busy span surfaces in stats.
    assert_eq!(c.stats(ts(1_500), false).snd_duration_us, 500);

    // A full ACK that drains the buffer accrues the span and goes idle.
    c.handle_packet(ts(2_000), full_ack(6, 100, 0));
    let s = c.stats(ts(5_000), false);
    assert_eq!(s.snd_duration_us, 1_000); // 2_000 − 1_000, no further pending
}

#[test]
fn belated_packet_counts_bytes() {
    // A re-delivered (duplicate) packet is belated; counted with its bytes.
    let mut c = recv_conn_ttl(0, 3);
    c.handle_packet(ts(0), data_pkt(0, b"aa"));
    c.handle_packet(ts(0), data_pkt(1, b"bb"));
    c.handle_packet(ts(0), data_pkt(1, b"bb")); // duplicate → belated

    let s = c.stats(ts(0), false);
    assert_eq!(s.recv_belated, 1);
    assert_eq!(s.recv_belated_bytes, 2);
    assert_eq!(s.recv_belated_total_bytes, 2 + H);
}

#[test]
fn belated_ewma_tracks_lateness() {
    // Live mode: a belated packet's lateness vs its TSBPD deadline feeds the EWMA.
    let mut c = live_recv(0, false);
    c.handle_timeout(ts(0)); // seed base = 0
    c.handle_packet(ts(0), data_pkt_ts(0, 0, b"z")); // due at 0.1s
    assert_eq!(c.read(ts(100_001)), Some(b"z".to_vec())); // delivered, read past 0
    // Re-deliver seq 0 well after its deadline → belated, lateness ≈ 100ms.
    c.handle_packet(ts(200_000), data_pkt_ts(0, 0, b"z"));
    let s = c.stats(ts(200_000), false);
    assert_eq!(s.recv_belated, 1);
    // delivery_time(0) = base(0) + ts(0) + 100ms = 100_000; now 200_000 → 100_000 late.
    assert_eq!(s.rcv_avg_belated_time_us, 100_000);
}

#[test]
fn recv_dropped_bytes_tracked() {
    let mut c = live_recv(0, true);
    c.handle_timeout(ts(0));
    c.handle_packet(ts(0), data_pkt_ts(2, 0, b"c")); // gap at 0,1
    assert_eq!(c.read(ts(150_000)), Some(b"c".to_vec())); // skips 0,1
    let s = c.stats(ts(150_000), false);
    assert_eq!(s.recv_dropped, 2);
    assert_eq!(s.recv_dropped_bytes, 2 * 100); // dropped × payload_size
    assert_eq!(s.recv_drop_total_bytes, 2 * 100 + 2 * H);
}

#[test]
fn sent_dropped_bytes_tracked() {
    // Per-message TTL drop accounts the dropped byte estimate (count × payload).
    let mut c = file_conn(100, 8192);
    let ttl = MsgCtrl {
        msg_ttl: Duration::from_millis(100),
        ..MsgCtrl::default()
    };
    c.write_msg_ctrl(ts(1_000), b"ttl", &ttl).unwrap();
    c.write(ts(1_000), b"keep").unwrap();
    let _ = drain(&mut c, ts(1_000));
    c.handle_timeout(ts(300_000)); // expires seq 0

    let s = c.stats(ts(300_000), false);
    assert_eq!(s.sent_dropped, 1);
    assert_eq!(s.sent_dropped_bytes, 100);
    assert_eq!(s.sent_drop_total_bytes, 100 + H);
}

#[test]
fn extended_stats_iir_and_send_rate() {
    // Non-zero time base: ts(0) is the lazy-uninit sentinel for the rate window.
    let base = 1_000_000;
    let mut c = file_conn(100, 8192);
    // Seed before recording samples: lazy initialization clears the pending
    // accumulators.
    c.handle_timeout(ts(base));
    for _ in 0..10 {
        c.write(ts(base), b"0123456789").unwrap(); // 10 bytes each
    }
    // Flush all 10 via poll_transmit so each is recorded. A manual time sweep —
    // NOT drain(), which loops forever on poll_timeout's stale next_tick after a
    // handle_timeout. Stay well within the first 100ms window.
    let mut now = base;
    let mut sent = 0;
    while sent < 10 && now < base + 90_000 {
        match c.poll_transmit(ts(now)) {
            // Count only DATA packets — handle_timeout(base) also queued control
            // (ACK/keepalive), which are not fresh sends and aren't rate-recorded.
            Some(p) if p.header.data().is_some() => sent += 1,
            Some(_) => {}
            None => now += 1_000,
        }
    }
    assert_eq!(sent, 10, "all data packets transmitted within the window");
    c.handle_timeout(ts(base + 100_001)); // crosses one 100ms window → slot completes

    let ext = c.extended_stats(ts(base + 100_001), false);
    // One completed slot of 10 pkts / 100 B over 100ms → ×10 per second.
    assert_eq!(ext.send_rate_pps, 100);
    assert_eq!(ext.send_rate_bps, 1000);
    // Ten packets buffered (unacked) → the IIR average is positive (it converges
    // slowly from the empty-buffer first sample, so don't pin an exact value).
    assert!(ext.avg_snd_buf_pkts > 0.0);
    assert!(ext.avg_snd_buf_bytes > 0.0);
    // The base stats ride along.
    assert_eq!(ext.base.sent_packets, 10);
}

#[test]
fn poll_stats_cadence_gates() {
    let mut c = live_conn(100, 8192, 0);
    c.set_stats_interval(Some(Microseconds(1_000_000))); // 1 s

    assert!(c.poll_stats(ts(0)).is_none(), "first poll only seeds");
    assert!(c.poll_stats(ts(500_000)).is_none(), "0.5s < interval");
    assert!(c.poll_stats(ts(1_000_000)).is_some(), "1s elapsed → fires");
    assert!(
        c.poll_stats(ts(1_500_000)).is_none(),
        "0.5s since last fire"
    );
    assert!(c.poll_stats(ts(2_000_000)).is_some(), "1s since last fire");

    c.set_stats_interval(None); // unregister
    assert!(
        c.poll_stats(ts(10_000_000)).is_none(),
        "unregistered → never fires"
    );
}

#[test]
fn poll_stats_default_interval_for_nonpositive() {
    let mut c = live_conn(100, 8192, 0);
    c.set_stats_interval(Some(Microseconds(0))); // → default 1 s
    assert!(c.poll_stats(ts(0)).is_none());
    assert!(
        c.poll_stats(ts(999_999)).is_none(),
        "just under the 1s default"
    );
    assert!(c.poll_stats(ts(1_000_000)).is_some());
}

#[test]
fn fec_filter_supply_and_extra_counters() {
    // One dropped source packet in a column is recovered by FEC: the receiver
    // counts the FEC control packet (rcv_filter_extra) and the recovery
    // (rcv_filter_supply); the sender counts the FEC control it emits.
    let filter = "fec,cols:5,rows:3,layout:even,arq:always";
    let mut sender = Connection::new(ConnConfig {
        peer_socket_id: 5,
        send_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        packet_filter: filter.into(),
        ..ConnConfig::default()
    });
    let count = 15;
    for i in 0..count {
        sender
            .write(ts(0), format!("msg{i:03}").as_bytes())
            .unwrap();
    }
    let pkts = drain(&mut sender, ts(0));
    assert!(
        sender.stats(ts(0), false).snd_filter_extra >= 1,
        "sender emitted FEC control"
    );

    let mut receiver = Connection::new(ConnConfig {
        socket_id: 1,
        recv_isn: Number::new(0),
        congestion: CongestionType::File,
        message_api: false,
        payload_size: 100,
        packet_filter: filter.into(),
        ..ConnConfig::default()
    });
    // Drop exactly one source packet (seq 2); FEC recovers it.
    for p in pkts {
        if p.header.data().map(|d| d.sequence_number) == Some(2)
            && p.header.data().map(|d| d.message_number) != Some(0)
        {
            continue;
        }
        receiver.handle_packet(ts(0), p);
    }
    let s = receiver.stats(ts(0), false);
    assert!(s.rcv_filter_extra >= 1, "received an FEC control packet");
    assert!(s.rcv_filter_supply >= 1, "FEC recovered the dropped packet");
}

/// Builds an HSv4 connection (live, message-mode). `peer_latency_ms` seeds the
/// peer-TSBPD delay the initiator's HSREQ declares.
fn hsv4_conn(is_initiator: bool, peer_latency_ms: i64) -> Connection {
    Connection::new(ConnConfig {
        peer_socket_id: if is_initiator { 2 } else { 1 },
        send_isn: Number::new(100),
        recv_isn: Number::new(200),
        congestion: CongestionType::Live,
        message_api: true,
        hs_version: 4,
        is_initiator,
        peer_tsbpd_delay: Microseconds(peer_latency_ms * 1000),
        ..ConnConfig::default()
    })
}

#[test]
fn hsv4_initiator_responder_negotiate_over_umsg_ext() {
    // INITIATOR (data sender) declares an 80 ms peer latency; the RESPONDER's
    // local default is 120 ms, so the negotiated latency is max(80,120)=120.
    let mut initiator = hsv4_conn(true, 80);
    let mut responder = hsv4_conn(false, 0);

    // Kickoff: the initiator queues the HSREQ.
    initiator.init_hsv4_extensions(ts(1000));
    let hsreq = initiator.poll_transmit(ts(1000)).expect("HSREQ queued");
    assert_eq!(hsreq.header.control().unwrap().sub_type, SubType::HSREQ);
    assert!(
        initiator.poll_transmit(ts(1000)).is_none(),
        "only the HSREQ (no crypto)"
    );

    // The RESPONDER adopts the parameters and replies with an HSRSP.
    responder.handle_packet(ts(2000), hsreq);
    assert!(responder.hs_ext_done);
    assert!(responder.tsbpd_enabled);
    assert!(
        responder.peer_nak_report,
        "HSREQ default flags carry PERIODIC_NAK"
    );
    assert_eq!(responder.tsbpd_delay, Microseconds(120_000));
    let hsrsp = responder.poll_transmit(ts(2000)).expect("HSRSP queued");
    assert_eq!(hsrsp.header.control().unwrap().sub_type, SubType::HSRSP);

    // The INITIATOR adopts the peer's receive delay for sender-drop timing.
    initiator.handle_packet(ts(3000), hsrsp);
    assert!(initiator.hs_ext_done);
    assert_eq!(initiator.peer_tsbpd_delay, Microseconds(120_000));
}

#[test]
fn hsv4_initiator_kickoff_sends_kmreq_when_encrypted() {
    // An encrypted HSv4 initiator announces its key after HSREQ and remains
    // SECURING until a KMRSP confirms it.
    let ctx = crate::crypto::Context::new_with_mode(16, crate::crypto::CipherMode::Ctr)
        .unwrap();
    let mut initiator = Connection::new(ConnConfig {
        peer_socket_id: 2,
        congestion: CongestionType::Live,
        message_api: true,
        hs_version: 4,
        is_initiator: true,
        crypto: Some(ctx),
        active_key: PacketEncryption::Even,
        passphrase: "secret".to_string(),
        ..ConnConfig::default()
    });
    // Construction installs the crypto context but leaves KM SECURING, not Secured.
    assert_eq!(initiator.snd_km_state, KmState::Securing);

    initiator.init_hsv4_extensions(ts(1000));
    let p1 = initiator.poll_transmit(ts(1000)).expect("HSREQ");
    assert_eq!(p1.header.control().unwrap().sub_type, SubType::HSREQ);
    let p2 = initiator.poll_transmit(ts(1000)).expect("KMREQ");
    assert_eq!(p2.header.control().unwrap().sub_type, SubType::KMREQ);
    assert_eq!(initiator.snd_km_state, KmState::Securing);
}

#[test]
fn hsv4_kickoff_noop_for_responder_and_hsv5() {
    // The kickoff only fires for the HSv4 initiator.
    let mut responder = hsv4_conn(false, 0);
    responder.init_hsv4_extensions(ts(1000));
    assert!(
        responder.poll_transmit(ts(1000)).is_none(),
        "responder sends nothing"
    );

    let mut v5 = live_conn(100, 8192, 1); // hs_version defaults to 0 (HSv5)
    v5.init_hsv4_extensions(ts(1000));
    assert!(v5.poll_transmit(ts(1000)).is_none(), "HSv5 sends nothing");
}
