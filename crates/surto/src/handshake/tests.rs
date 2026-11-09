//! Tests for handshake messages and negotiation.

use super::*;
use crate::crypto;
use crate::packet::{CtrlType, HandshakeType, PacketEncryption, SubType};

const TIME: i64 = 1_700_000_000;

fn udp(port: u16) -> Option<SocketAddr> {
    Some(SocketAddr::new(
        IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1)),
        port,
    ))
}

fn info() -> ConnInfo {
    ConnInfo {
        socket_id: 0xABCD_1234,
        isn: 1000,
        mss: 1500,
        fc: 8192,
    }
}

fn sample_km() -> CifKeyMaterial {
    let ctx = crypto::Context::new(16).unwrap();
    let mut km = CifKeyMaterial::default();
    ctx.marshal_km(&mut km, "passphrase", PacketEncryption::Even)
        .unwrap();
    km
}

fn parse_hs(p: &Packet) -> CifHandshake {
    p.unmarshal_cif().unwrap()
}

// ---- SYN cookie -----------------------------------------------------------

#[test]
fn syn_cookie_generate_and_verify() {
    let sc = SynCookie::new("127.0.0.1:6000").unwrap();
    let src = "192.168.1.100:12345";
    let cookie = sc.generate(src, TIME);
    assert!(sc.verify(src, cookie, TIME));
    assert!(!sc.verify("10.0.0.1:9999", cookie, TIME));
    assert!(!sc.verify(src, cookie.wrapping_add(1), TIME));
}

#[test]
fn syn_cookie_deterministic() {
    let sc = SynCookie::new("127.0.0.1:6000").unwrap();
    let src = "192.168.1.100:12345";
    assert_eq!(sc.generate(src, TIME), sc.generate(src, TIME));
}

#[test]
fn syn_cookie_previous_window() {
    let sc = SynCookie::new("127.0.0.1:6000").unwrap();
    let src = "192.168.1.100:12345";
    // A cookie from one window earlier still verifies.
    let cookie = sc.generate(src, TIME - 64);
    assert!(sc.verify(src, cookie, TIME));
}

// ---- Random identifiers ---------------------------------------------------

#[test]
fn generate_socket_id_nonzero_and_diverse() {
    let mut seen = std::collections::HashSet::new();
    for _ in 0..100 {
        let id = generate_socket_id().unwrap();
        assert_ne!(id, 0);
        seen.insert(id);
    }
    assert!(seen.len() > 90, "socket IDs should be diverse");
}

#[test]
fn generate_isn_is_31_bit() {
    for _ in 0..100 {
        assert_eq!(generate_isn().unwrap() & 0x8000_0000, 0);
    }
}

#[test]
fn generate_random_cookie_nonzero() {
    for _ in 0..100 {
        assert_ne!(generate_random_cookie().unwrap(), 0);
    }
}

// ---- Caller / listener builders -------------------------------------------

#[test]
fn build_induction_fields() {
    let p = build_induction(info(), udp(6000));
    assert_eq!(p.header.control_type(), Some(CtrlType::HANDSHAKE));
    assert_eq!(p.header.destination_socket_id, 0);
    let hs = parse_hs(&p);
    assert_eq!(hs.version, 4);
    assert_eq!(hs.extension_field, UDT_V4_MARKER);
    assert_eq!(hs.handshake_type, HandshakeType::INDUCTION);
    assert_eq!(hs.initial_packet_sequence_number, 1000);
    assert_eq!(hs.srt_socket_id, 0xABCD_1234);
}

#[test]
fn build_induction_nil_addr_yields_unspecified_ip() {
    let hs = parse_hs(&build_induction(info(), None));
    assert_eq!(hs.peer_ip, Some(IpAddr::V4(Ipv4Addr::UNSPECIFIED)));
}

#[test]
fn build_induction_response_fields() {
    let caller = parse_hs(&build_induction(info(), udp(6000)));
    let p = build_induction_response(&caller, 0xDEAD, udp(7000), udp(6000), 32);
    assert_eq!(p.header.destination_socket_id, 0xABCD_1234);
    let hs = parse_hs(&p);
    assert_eq!(hs.version, 5);
    assert_eq!(hs.extension_field, SRT_MAGIC);
    assert_eq!(hs.handshake_type, HandshakeType::INDUCTION);
    assert_eq!(hs.syn_cookie, 0xDEAD);
    assert_eq!(hs.encryption_field, 4); // PBKEYLEN 32 -> 4
    assert_eq!(hs.srt_socket_id, 0);
}

#[test]
fn build_induction_response_no_pbkeylen() {
    let caller = parse_hs(&build_induction(info(), udp(6000)));
    let hs = parse_hs(&build_induction_response(
        &caller,
        1,
        udp(7000),
        udp(6000),
        0,
    ));
    assert_eq!(hs.encryption_field, 0);
}

#[test]
fn build_conclusion_fields_and_defaults() {
    let ext = ConclusionExt {
        recv_latency: 120,
        send_latency: 80,
        ..Default::default()
    };
    let hs = parse_hs(&build_conclusion(info(), 0xDEAD, &ext, udp(6000)));
    assert_eq!(hs.version, 5);
    assert_eq!(hs.handshake_type, HandshakeType::CONCLUSION);
    assert_eq!(hs.syn_cookie, 0xDEAD);
    assert!(hs.is_request);
    let hsext = hs.hs.expect("HS extension");
    assert_eq!(hsext.srt_version, SRT_VERSION);
    assert_eq!(hsext.srt_flags, DEFAULT_FLAGS);
    assert_eq!(hsext.recv_tsbpd_delay, 120);
    assert_eq!(hsext.send_tsbpd_delay, 80);
    // Congestion defaults to "live".
    assert_eq!(hs.congestion.as_deref(), Some("live"));
    assert!(hs.stream_id.is_none());
}

#[test]
fn build_conclusion_custom_flags_and_stream_id() {
    let ext = ConclusionExt {
        recv_latency: 120,
        send_latency: 120,
        srt_flags: flags::TSBPD_RECV | flags::REXMIT,
        stream_id: Some("live/cam1".into()),
        congestion: Some("file".into()),
        ..Default::default()
    };
    let hs = parse_hs(&build_conclusion(info(), 1, &ext, udp(6000)));
    assert_eq!(hs.hs.unwrap().srt_flags, flags::TSBPD_RECV | flags::REXMIT);
    assert_eq!(hs.stream_id.as_deref(), Some("live/cam1"));
    assert_eq!(hs.congestion.as_deref(), Some("file"));
}

#[test]
fn build_conclusion_with_filter_group_km() {
    let ext = ConclusionExt {
        recv_latency: 120,
        send_latency: 120,
        filter: Some("fec,cols:10".into()),
        group: Some(GroupExtension {
            group_id: 0xDEAD_0001,
            group_type: 2,
            group_flags: 0,
            group_weight: 5,
        }),
        km: Some(sample_km()),
        ..Default::default()
    };
    let hs = parse_hs(&build_conclusion(info(), 1, &ext, udp(6000)));
    assert_eq!(hs.filter.as_deref(), Some("fec,cols:10"));
    assert_eq!(hs.group.unwrap().group_id, 0xDEAD_0001);
    assert!(hs.km.is_some());
}

#[test]
fn build_conclusion_response_fields() {
    let ext = ConclusionExt {
        recv_latency: 120,
        send_latency: 120,
        ..Default::default()
    };
    let p = build_conclusion_response(info(), 0xCAFE, &ext, udp(6000));
    assert_eq!(p.header.destination_socket_id, 0xCAFE);
    let hs = parse_hs(&p);
    assert!(!hs.is_request);
    assert_eq!(hs.syn_cookie, 0);
    assert_eq!(hs.srt_socket_id, 0xABCD_1234);
    assert!(hs.hs.is_some());
    assert_eq!(hs.congestion.as_deref(), Some("live"));
}

#[test]
fn build_conclusion_v4_variants() {
    let hs = parse_hs(&build_conclusion_v4(info(), 0xDEAD, udp(6000)));
    assert_eq!(hs.version, 4);
    assert_eq!(hs.handshake_type, HandshakeType::CONCLUSION);
    assert_eq!(hs.syn_cookie, 0xDEAD);

    let p = build_conclusion_response_v4(info(), 0xCAFE, udp(6000));
    assert_eq!(p.header.destination_socket_id, 0xCAFE);
    let rhs = parse_hs(&p);
    assert_eq!(rhs.version, 4);
    assert_eq!(rhs.handshake_type, HandshakeType::CONCLUSION);
    assert!(rhs.hs.is_none());
}

// ---- Rendezvous builders --------------------------------------------------

#[test]
fn build_wavehand_fields() {
    let hs = parse_hs(&build_wavehand(info(), 0xBEEF, 24, udp(6000)));
    assert_eq!(hs.version, 5);
    assert_eq!(hs.handshake_type, HandshakeType::WAVEHAND);
    assert_eq!(hs.extension_field, 0);
    assert_eq!(hs.syn_cookie, 0xBEEF);
    assert_eq!(hs.encryption_field, 3); // PBKEYLEN 24 -> 3
}

#[test]
fn build_agreement_targets_peer() {
    let p = build_agreement(info(), 0x1234_5678, udp(6000));
    assert_eq!(p.header.destination_socket_id, 0x1234_5678);
    let hs = parse_hs(&p);
    assert_eq!(hs.handshake_type, HandshakeType::AGREEMENT);
    assert_eq!(hs.syn_cookie, 0);
}

#[test]
fn build_rendezvous_conclusion_request_and_response() {
    let ext = ConclusionExt {
        recv_latency: 100,
        send_latency: 100,
        ..Default::default()
    };
    let req = parse_hs(&build_rendezvous_conclusion(
        info(),
        0x999,
        0xC00C,
        true,
        &ext,
        true,
        16,
        udp(6000),
    ));
    assert_eq!(req.handshake_type, HandshakeType::CONCLUSION);
    assert!(req.is_request);
    assert_eq!(req.encryption_field, 2); // PBKEYLEN 16 -> 2
    assert!(req.hs.is_some());
    assert_eq!(req.congestion.as_deref(), Some("live"));

    let rsp = parse_hs(&build_rendezvous_conclusion(
        info(),
        0x999,
        0xC00C,
        false,
        &ext,
        true,
        16,
        udp(6000),
    ));
    assert!(!rsp.is_request);
}

#[test]
fn build_rendezvous_conclusion_no_extensions() {
    let req = parse_hs(&build_rendezvous_conclusion(
        info(),
        0x999,
        0xC00C,
        true,
        &ConclusionExt::default(),
        false,
        16,
        udp(6000),
    ));
    assert!(req.hs.is_none());
    assert!(req.congestion.is_none());
    // PBKEYLEN is still advertised even without extensions.
    assert_eq!(req.encryption_field, 2);
}

#[test]
fn build_rendezvous_conclusion_full_extensions() {
    let ext = ConclusionExt {
        recv_latency: 100,
        send_latency: 100,
        srt_flags: flags::REXMIT,
        stream_id: Some("rv/stream".into()),
        congestion: Some("file".into()),
        filter: Some("fec,rows:5".into()),
        group: Some(GroupExtension {
            group_id: 7,
            group_type: 1,
            group_flags: 0,
            group_weight: 1,
        }),
        km: Some(sample_km()),
    };
    let hs = parse_hs(&build_rendezvous_conclusion(
        info(),
        0x999,
        1,
        true,
        &ext,
        true,
        16,
        udp(6000),
    ));
    assert_eq!(hs.stream_id.as_deref(), Some("rv/stream"));
    assert_eq!(hs.congestion.as_deref(), Some("file"));
    assert_eq!(hs.filter.as_deref(), Some("fec,rows:5"));
    assert_eq!(hs.group.unwrap().group_id, 7);
    assert!(hs.km.is_some());
    assert_eq!(hs.hs.unwrap().srt_flags, flags::REXMIT);
}

// ---- HSv4 UMSG_EXT messages -----------------------------------------------

#[test]
fn ext_hsreq_roundtrip() {
    let p = build_ext_hsreq(42, SRT_VERSION, DEFAULT_FLAGS, 120, udp(6000));
    assert_eq!(p.header.control_type(), Some(CtrlType::USER));
    assert_eq!(p.header.control().unwrap().sub_type, SubType::HSREQ);
    assert_eq!(p.header.destination_socket_id, 42);

    let (version, flags, latency) = parse_ext_hsreq(&p.data).unwrap();
    assert_eq!(version, SRT_VERSION);
    assert_eq!(flags, DEFAULT_FLAGS);
    assert_eq!(latency, 120);
}

#[test]
fn ext_hsreq_default_flags() {
    let p = build_ext_hsreq(42, SRT_VERSION, 0, 250, udp(6000));
    let (_, flags, latency) = parse_ext_hsreq(&p.data).unwrap();
    assert_eq!(flags, DEFAULT_FLAGS);
    assert_eq!(latency, 250);
}

#[test]
fn ext_hsrsp_subtype() {
    let p = build_ext_hsrsp(7, SRT_VERSION, DEFAULT_FLAGS, 100, udp(6000));
    assert_eq!(p.header.control().unwrap().sub_type, SubType::HSRSP);
}

#[test]
fn ext_kmreq_kmrsp() {
    let km = sample_km();
    let req = build_ext_kmreq(42, &km, udp(6000)).unwrap();
    assert_eq!(req.header.control().unwrap().sub_type, SubType::KMREQ);
    assert_eq!(req.header.destination_socket_id, 42);

    let rsp = build_ext_kmrsp(42, &km, udp(6000)).unwrap();
    assert_eq!(rsp.header.control().unwrap().sub_type, SubType::KMRSP);

    // The payload round-trips back to the same key material.
    let parsed: CifKeyMaterial = req.unmarshal_cif().unwrap();
    assert_eq!(parsed.cipher, km.cipher);
    assert_eq!(parsed.key_len, km.key_len);
}

#[test]
fn parse_ext_hsreq_too_short() {
    assert!(matches!(
        parse_ext_hsreq(&[0u8; 8]),
        Err(Error::HsreqTooShort(8))
    ));
}

// ---- Negotiation ----------------------------------------------------------

#[test]
fn negotiate_latency_takes_max() {
    assert_eq!(negotiate_latency(120, 80, 200, 60), (200, 80));
    assert_eq!(negotiate_latency(300, 300, 100, 100), (300, 300));
}

#[test]
fn negotiate_mss_takes_min() {
    assert_eq!(negotiate_mss(1500, 1400), 1400);
    assert_eq!(negotiate_mss(1200, 1500), 1200);
}

// ---- Full flow ------------------------------------------------------------

#[test]
fn full_handshake_flow() {
    let caller_addr = udp(6000);
    let listener_addr = udp(7000);
    let caller = ConnInfo {
        socket_id: 111,
        isn: 5000,
        mss: 1500,
        fc: 8192,
    };

    // 1. Caller INDUCTION.
    let induction = build_induction(caller, caller_addr);
    let caller_hs = parse_hs(&induction);
    assert_eq!(caller_hs.handshake_type, HandshakeType::INDUCTION);

    // 2. Listener INDUCTION response with cookie.
    let sc = SynCookie::new("127.0.0.1:7000").unwrap();
    let cookie = sc.generate("127.0.0.1:6000", TIME);
    let resp =
        build_induction_response(&caller_hs, cookie, listener_addr, caller_addr, 16);
    let resp_hs = parse_hs(&resp);
    assert_eq!(resp_hs.syn_cookie, cookie);
    assert!(sc.verify("127.0.0.1:6000", resp_hs.syn_cookie, TIME));

    // 3. Caller CONCLUSION echoing the cookie, with extensions.
    let ext = ConclusionExt {
        recv_latency: 120,
        send_latency: 120,
        stream_id: Some("live/main".into()),
        ..Default::default()
    };
    let conclusion = build_conclusion(caller, cookie, &ext, caller_addr);
    let conc_hs = parse_hs(&conclusion);
    assert_eq!(conc_hs.handshake_type, HandshakeType::CONCLUSION);
    assert_eq!(conc_hs.syn_cookie, cookie);
    assert_eq!(conc_hs.stream_id.as_deref(), Some("live/main"));

    // 4. Listener CONCLUSION response.
    let listener = ConnInfo {
        socket_id: 222,
        isn: 6000,
        mss: 1500,
        fc: 8192,
    };
    let final_resp =
        build_conclusion_response(listener, conc_hs.srt_socket_id, &ext, caller_addr);
    let final_hs = parse_hs(&final_resp);
    assert!(!final_hs.is_request);
    assert_eq!(final_hs.srt_socket_id, 222);
    assert_eq!(final_resp.header.destination_socket_id, 111);
}
