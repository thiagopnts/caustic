//! Wire-format tests and deterministic sampled property tests.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};

use bytes::Bytes;

use super::cif::{append_extension, marshal_stream_id, unmarshal_stream_id};
use super::*;

fn addr() -> Option<SocketAddr> {
    Some(SocketAddr::new(
        IpAddr::V4(Ipv4Addr::new(127, 0, 0, 1)),
        1234,
    ))
}

fn data_header(h: &Header) -> &DataHeader {
    h.data().expect("expected data packet")
}

fn control_header(h: &Header) -> &ControlHeader {
    h.control().expect("expected control packet")
}

// ---- Header ---------------------------------------------------------------

#[test]
fn header_data_packet_roundtrip() {
    let original = Header {
        addr: None,
        timestamp: 0xDEAD_BEEF,
        destination_socket_id: 0x1234_5678,
        body: HeaderBody::Data(DataHeader {
            sequence_number: 0x0012_3456,
            position: PacketPosition::Single,
            order: true,
            encryption: PacketEncryption::Even,
            retransmitted: false,
            message_number: 0x00AB_CDEF,
        }),
    };

    let mut buf = [0u8; HEADER_SIZE];
    original.marshal(&mut buf);
    let parsed = Header::unmarshal(&buf).unwrap();

    assert!(!parsed.is_control());
    let d = data_header(&parsed);
    assert_eq!(d.sequence_number, 0x0012_3456);
    assert_eq!(d.position, PacketPosition::Single);
    assert!(d.order);
    assert_eq!(d.encryption, PacketEncryption::Even);
    assert!(!d.retransmitted);
    assert_eq!(d.message_number, 0x00AB_CDEF);
    assert_eq!(parsed.timestamp, 0xDEAD_BEEF);
    assert_eq!(parsed.destination_socket_id, 0x1234_5678);
}

#[test]
fn header_control_packet_roundtrip() {
    let original = Header {
        addr: None,
        timestamp: 0x1122_3344,
        destination_socket_id: 0xAABB_CCDD,
        body: HeaderBody::Control(ControlHeader {
            control_type: CtrlType::ACK,
            sub_type: SubType::NONE,
            type_specific: 42,
        }),
    };

    let mut buf = [0u8; HEADER_SIZE];
    original.marshal(&mut buf);
    assert_ne!(buf[0] & 0x80, 0, "control bit must be set");

    let parsed = Header::unmarshal(&buf).unwrap();
    assert!(parsed.is_control());
    let c = control_header(&parsed);
    assert_eq!(c.control_type, CtrlType::ACK);
    assert_eq!(c.type_specific, 42);
}

#[test]
fn header_data_packet_bit_layout() {
    let h = Header {
        addr: None,
        timestamp: 0xFFFF_FFFF,
        destination_socket_id: 0xFFFF_FFFF,
        body: HeaderBody::Data(DataHeader {
            sequence_number: 0x7FFF_FFFF,
            position: PacketPosition::First, // 10b
            order: true,
            encryption: PacketEncryption::Odd, // 10b
            retransmitted: true,
            message_number: 0x03FF_FFFF,
        }),
    };

    let mut buf = [0u8; HEADER_SIZE];
    h.marshal(&mut buf);

    assert_eq!(get_u32(&buf, 0), 0x7FFF_FFFF, "word0");
    let expected1 =
        0x8000_0000u32 | 0x2000_0000 | 0x1000_0000 | 0x0400_0000 | 0x03FF_FFFF;
    assert_eq!(get_u32(&buf, 4), expected1, "word1");
}

#[test]
fn header_control_packet_bit_layout() {
    let h = Header {
        addr: None,
        timestamp: 1_000_000,
        destination_socket_id: 0,
        body: HeaderBody::Control(ControlHeader {
            control_type: CtrlType::HANDSHAKE,
            sub_type: SubType::NONE,
            type_specific: 0,
        }),
    };
    let mut buf = [0u8; HEADER_SIZE];
    h.marshal(&mut buf);
    assert_eq!(get_u16(&buf, 0), 0x8000);
}

#[test]
fn header_unmarshal_too_short() {
    assert!(matches!(
        Header::unmarshal(&[0, 1, 2]),
        Err(Error::HeaderTooShort(3))
    ));
}

// ---- Packet ---------------------------------------------------------------

#[test]
fn parse_data_packet() {
    let mut raw = [0u8; HEADER_SIZE + 4];
    put_u32(&mut raw, 0, 1);
    put_u32(&mut raw, 4, 0xC000_0001); // PP=11 (single), msg=1
    put_u32(&mut raw, 8, 1000);
    put_u32(&mut raw, 12, 42);
    put_u32(&mut raw, 16, 0xDEAD_BEEF);

    let p = Packet::parse(&raw, addr()).unwrap();
    assert!(!p.header.is_control());
    let d = data_header(&p.header);
    assert_eq!(d.sequence_number, 1);
    assert_eq!(d.position, PacketPosition::Single);
    assert_eq!(p.header.timestamp, 1000);
    assert_eq!(p.len(), 4);
    assert_eq!(get_u32(&p.data, 0), 0xDEAD_BEEF);
}

#[test]
fn parse_control_packet() {
    let mut raw = [0u8; HEADER_SIZE + 28];
    put_u16(&mut raw, 0, 0x8000); // control, HANDSHAKE
    put_u16(&mut raw, 2, 0);
    put_u32(&mut raw, 4, 0);
    put_u32(&mut raw, 8, 5000);
    put_u32(&mut raw, 12, 100);

    let p = Packet::parse(&raw, addr()).unwrap();
    assert!(p.header.is_control());
    assert_eq!(control_header(&p.header).control_type, CtrlType::HANDSHAKE);
    assert_eq!(p.header.timestamp, 5000);
}

#[test]
fn packet_marshal_roundtrip() {
    let payload = Bytes::from_static(b"hello SRT");
    let p = Packet::new_data(addr(), 42, 1234, 100, payload);

    let mut buf = vec![0u8; HEADER_SIZE + 9];
    let n = p.marshal(&mut buf).unwrap();

    let parsed = Packet::parse(&buf[..n], addr()).unwrap();
    assert_eq!(data_header(&parsed.header).sequence_number, 42);
    assert_eq!(parsed.header.timestamp, 1234);
    assert_eq!(&parsed.data[..], b"hello SRT");
}

#[test]
fn packet_set_data() {
    let mut p = Packet::new(None);
    p.set_data(Bytes::from_static(b"initial"));
    assert_eq!(&p.data[..], b"initial");
    p.set_data(Bytes::from_static(b"replaced"));
    assert_eq!(&p.data[..], b"replaced");
}

#[test]
fn parse_too_short() {
    assert!(matches!(
        Packet::parse(&[0, 1, 2], None),
        Err(Error::PacketTooShort(3))
    ));
}

#[test]
fn new_control() {
    let p = Packet::new_control(addr(), CtrlType::SHUTDOWN, 0xABCD, 5000);
    assert!(p.header.is_control());
    assert_eq!(control_header(&p.header).control_type, CtrlType::SHUTDOWN);
    assert_eq!(p.header.destination_socket_id, 0xABCD);
    assert_eq!(p.header.timestamp, 5000);
}

#[test]
fn marshal_to_roundtrip() {
    let payload = Bytes::from_static(b"marshalto test");
    let p = Packet::new_data(addr(), 77, 9999, 200, payload);
    let raw = p.marshal_to();
    assert_eq!(raw.len(), HEADER_SIZE + 14);

    let parsed = Packet::parse(&raw, addr()).unwrap();
    assert_eq!(data_header(&parsed.header).sequence_number, 77);
    assert_eq!(&parsed.data[..], b"marshalto test");
}

#[test]
fn marshal_buffer_too_small() {
    let p = Packet::new_data(None, 1, 100, 42, Bytes::from_static(b"hello"));
    let mut buf = [0u8; 2];
    assert!(matches!(
        p.marshal(&mut buf),
        Err(Error::BufferTooSmall { .. })
    ));
}

#[test]
fn parse_control_packet_no_payload() {
    let mut raw = [0u8; HEADER_SIZE];
    put_u16(&mut raw, 0, 0x8001); // control, KEEPALIVE
    put_u32(&mut raw, 8, 1000);
    put_u32(&mut raw, 12, 42);

    let p = Packet::parse(&raw, addr()).unwrap();
    assert!(p.header.is_control());
    assert_eq!(control_header(&p.header).control_type, CtrlType::KEEPALIVE);
    assert_eq!(p.len(), 0);
}

// ---- ACK ------------------------------------------------------------------

#[test]
fn cif_ack_roundtrip() {
    let original = CifAck {
        last_ack_packet_sequence_number: 12345,
        rtt: 50000,
        rtt_variance: 10000,
        available_buffer_size: 8192,
        packets_receiving_rate: 1000,
        estimated_link_capacity: 5000,
        receiving_rate: 1_250_000,
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 28);

    let parsed = CifAck::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed, original);
}

#[test]
fn cif_ack_lite() {
    let mut data = [0u8; 4];
    put_u32(&mut data, 0, 999);
    let ack = CifAck::unmarshal_cif(&data).unwrap();
    assert_eq!(ack.last_ack_packet_sequence_number, 999);
    assert_eq!(ack.rtt, 0);
}

#[test]
fn cif_ack_marshal_small() {
    let ack = CifAck {
        last_ack_packet_sequence_number: 500,
        rtt: 1000,
        rtt_variance: 200,
        available_buffer_size: 4096,
        packets_receiving_rate: 999,
        ..Default::default()
    };
    let data = ack.marshal_small();
    assert_eq!(data.len(), 16);
    assert_eq!(get_u32(&data, 0), 500);
    assert_eq!(get_u32(&data, 12), 4096);

    let parsed = CifAck::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.last_ack_packet_sequence_number, 500);
    assert_eq!(parsed.rtt, 1000);
    assert_eq!(parsed.packets_receiving_rate, 0);
}

#[test]
fn cif_ack_marshal_udt_base() {
    let ack = CifAck {
        last_ack_packet_sequence_number: 100,
        rtt: 5000,
        rtt_variance: 500,
        available_buffer_size: 2048,
        packets_receiving_rate: 3000,
        estimated_link_capacity: 10000,
        receiving_rate: 999999,
    };
    let data = ack.marshal_udt_base();
    assert_eq!(data.len(), 24);
    assert_eq!(get_u32(&data, 0), 100);
    assert_eq!(get_u32(&data, 16), 3000);
    assert_eq!(get_u32(&data, 20), 10000);
}

#[test]
fn cif_ack_marshal_v102() {
    let ack = CifAck {
        last_ack_packet_sequence_number: 200,
        rtt: 8000,
        rtt_variance: 800,
        available_buffer_size: 1024,
        packets_receiving_rate: 5000,
        estimated_link_capacity: 20000,
        receiving_rate: 1_250_000,
    };
    let data = ack.marshal_v102(6_580_000);
    assert_eq!(data.len(), 32);
    assert_eq!(get_u32(&data, 0), 200);
    assert_eq!(get_u32(&data, 24), 1_250_000);
    assert_eq!(get_u32(&data, 28), 6_580_000);
}

#[test]
fn cif_ack_unmarshal_small() {
    let mut data = [0u8; 16];
    put_u32(&mut data, 0, 42);
    put_u32(&mut data, 4, 1234);
    put_u32(&mut data, 8, 567);
    put_u32(&mut data, 12, 8192);
    let ack = CifAck::unmarshal_cif(&data).unwrap();
    assert_eq!(ack.last_ack_packet_sequence_number, 42);
    assert_eq!(ack.rtt, 1234);
    assert_eq!(ack.rtt_variance, 567);
    assert_eq!(ack.available_buffer_size, 8192);
    assert_eq!(ack.packets_receiving_rate, 0);
    assert_eq!(ack.estimated_link_capacity, 0);
    assert_eq!(ack.receiving_rate, 0);
}

#[test]
fn cif_ack_unmarshal_too_short() {
    assert!(matches!(
        CifAck::unmarshal_cif(&[0, 1]),
        Err(Error::AckTooShort(2))
    ));
}

// ---- NAK ------------------------------------------------------------------

#[test]
fn cif_nak_single_loss() {
    let original = CifNak {
        loss_list: vec![100, 200, 300],
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 12);
    let parsed = CifNak::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.loss_list, vec![100, 200, 300]);
}

#[test]
fn cif_nak_range() {
    let original = CifNak {
        loss_list: vec![100, 101, 102, 103, 104, 105],
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 8, "range encoding");
    let first = get_u32(&data, 0);
    assert_ne!(first & 0x8000_0000, 0, "range start bit");
    assert_eq!(first & 0x7FFF_FFFF, 100);
    assert_eq!(get_u32(&data, 4), 105);

    let parsed = CifNak::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.loss_list, vec![100, 101, 102, 103, 104, 105]);
}

#[test]
fn cif_nak_mixed() {
    let original = CifNak {
        loss_list: vec![50, 100, 101, 102, 103, 200],
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 16);
    let parsed = CifNak::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.loss_list, vec![50, 100, 101, 102, 103, 200]);
}

#[test]
fn cif_nak_empty_loss_list() {
    let nak = CifNak::default();
    let data = nak.marshal_cif().unwrap();
    assert_eq!(data.len(), 0);
}

// ---- Shutdown -------------------------------------------------------------

#[test]
fn cif_shutdown_marshal_unmarshal() {
    let data = CifShutdown.marshal_cif().unwrap();
    assert_eq!(data.len(), 0);
    CifShutdown::unmarshal_cif(&[1, 2, 3]).unwrap();
}

// ---- Drop request ---------------------------------------------------------

#[test]
fn cif_drop_req_roundtrip() {
    let original = CifDropReq {
        msg_id: 42,
        first_seq_no: 1000,
        last_seq_no: 1005,
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 12);
    let parsed = CifDropReq::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed, original);
}

#[test]
fn cif_drop_req_unmarshal_too_short() {
    assert!(matches!(
        CifDropReq::unmarshal_cif(&[0, 1, 2, 3]),
        Err(Error::DropReqTooShort(4))
    ));
}

// ---- Packet <-> CIF glue --------------------------------------------------

#[test]
fn packet_marshal_cif_shutdown() {
    let mut p = Packet::new_control(None, CtrlType::SHUTDOWN, 42, 1000);
    p.marshal_cif(&CifShutdown).unwrap();
    assert_eq!(p.len(), 0);
}

#[test]
fn packet_unmarshal_cif_drop_req() {
    let cif = CifDropReq {
        msg_id: 7,
        first_seq_no: 100,
        last_seq_no: 105,
    };
    let mut p = Packet::new_control(None, CtrlType::DROPREQ, 42, 1000);
    p.set_data(cif.marshal_cif().unwrap());
    let parsed: CifDropReq = p.unmarshal_cif().unwrap();
    assert_eq!(parsed, cif);
}

#[test]
fn packet_marshal_cif_ack() {
    let mut p = Packet::new_control(None, CtrlType::ACK, 42, 1000);
    let ack = CifAck {
        last_ack_packet_sequence_number: 500,
        rtt: 2000,
        rtt_variance: 300,
        available_buffer_size: 8192,
        packets_receiving_rate: 1000,
        estimated_link_capacity: 5000,
        receiving_rate: 1_250_000,
    };
    p.marshal_cif(&ack).unwrap();
    assert_eq!(p.len(), 28);
    let parsed: CifAck = p.unmarshal_cif().unwrap();
    assert_eq!(parsed.last_ack_packet_sequence_number, 500);
}

/// A CIF whose marshaller always fails, exercising the error path.
struct ErrCif;
impl Cif for ErrCif {
    fn marshal_cif(&self) -> Result<Bytes, Error> {
        Err(Error::Marshal("mock marshal error"))
    }
    fn unmarshal_cif(_data: &[u8]) -> Result<Self, Error> {
        Ok(ErrCif)
    }
}

#[test]
fn packet_marshal_cif_error() {
    let mut p = Packet::new_control(None, CtrlType::HANDSHAKE, 42, 1000);
    assert!(p.marshal_cif(&ErrCif).is_err());
}

// ---- Handshake ------------------------------------------------------------

fn ipv4(a: u8, b: u8, c: u8, d: u8) -> Option<IpAddr> {
    Some(IpAddr::V4(Ipv4Addr::new(a, b, c, d)))
}

fn base_conclusion() -> CifHandshake {
    CifHandshake {
        version: 5,
        initial_packet_sequence_number: 100,
        max_transmission_unit_size: 1500,
        max_flow_window_size: 8192,
        handshake_type: HandshakeType::CONCLUSION,
        srt_socket_id: 42,
        peer_ip: ipv4(127, 0, 0, 1),
        is_request: true,
        hs: Some(CifHandshakeExtension {
            srt_version: 0x0001_0401,
            srt_flags: flags::TSBPD_SEND
                | flags::TSBPD_RECV
                | flags::TLPKTDROP
                | flags::PERIODIC_NAK
                | flags::REXMIT,
            recv_tsbpd_delay: 120,
            send_tsbpd_delay: 120,
        }),
        ..Default::default()
    }
}

#[test]
fn cif_handshake_roundtrip() {
    let original = CifHandshake {
        version: 5,
        encryption_field: 0,
        initial_packet_sequence_number: 1000,
        max_transmission_unit_size: 1500,
        max_flow_window_size: 8192,
        handshake_type: HandshakeType::INDUCTION,
        srt_socket_id: 0xABCD_1234,
        syn_cookie: 0xDEAD_BEEF,
        peer_ip: ipv4(192, 168, 1, 100),
        ..Default::default()
    };
    let data = original.marshal_cif().unwrap();
    assert_eq!(data.len(), 48);

    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.version, 5);
    assert_eq!(parsed.initial_packet_sequence_number, 1000);
    assert_eq!(parsed.handshake_type, HandshakeType::INDUCTION);
    assert_eq!(parsed.srt_socket_id, 0xABCD_1234);
    assert_eq!(parsed.syn_cookie, 0xDEAD_BEEF);
    assert_eq!(parsed.peer_ip, ipv4(192, 168, 1, 100));
}

#[test]
fn cif_handshake_conclusion_with_extensions() {
    let original = CifHandshake {
        stream_id: Some("#!::r=live/stream1".to_string()),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();

    let hs = parsed.hs.expect("HasHS");
    assert_eq!(hs.srt_version, 0x0001_0401);
    assert_eq!(hs.recv_tsbpd_delay, 120);
    assert_eq!(parsed.stream_id.as_deref(), Some("#!::r=live/stream1"));
}

#[test]
fn stream_id_encoding() {
    for sid in ["test", "#!::r=live/stream1", "a", "abcdefgh"] {
        let encoded = marshal_stream_id(sid);
        assert_eq!(unmarshal_stream_id(&encoded), sid, "roundtrip {sid:?}");
    }
}

#[test]
fn cif_handshake_congestion_extension() {
    let original = CifHandshake {
        congestion: Some("live".to_string()),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.congestion.as_deref(), Some("live"));
    assert!(parsed.hs.is_some());
    assert_eq!(parsed.hs.unwrap().recv_tsbpd_delay, 120);
}

#[test]
fn cif_handshake_unknown_extension_skipped() {
    let mut data = base_conclusion().marshal_cif().unwrap().to_vec();
    // Append a fake unknown extension (type=0x00FF, length=1 word).
    let mut ext_hdr = [0u8; 4];
    put_u16(&mut ext_hdr, 0, 0x00FF);
    put_u16(&mut ext_hdr, 2, 1);
    data.extend_from_slice(&ext_hdr);
    data.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);

    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert!(parsed.hs.is_some());
    assert_eq!(parsed.hs.unwrap().recv_tsbpd_delay, 120);
}

#[test]
fn cif_handshake_extension_field_bitmask() {
    let original = CifHandshake {
        congestion: Some("live".to_string()),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let ext_field = get_u16(&data, 6);
    assert_ne!(ext_field & 1, 0, "HS bit");
    assert_ne!(ext_field & 4, 0, "config bit");

    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.congestion.as_deref(), Some("live"));
}

#[test]
fn cif_handshake_group_extension() {
    let original = CifHandshake {
        group: Some(GroupExtension {
            group_id: 0xDEAD_0001,
            group_type: 2,
            group_flags: 0,
            group_weight: 50,
        }),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    let g = parsed.group.expect("HasGroup");
    assert_eq!(g.group_id, 0xDEAD_0001);
    assert_eq!(g.group_type, 2);
    assert_eq!(g.group_weight, 50);
}

#[test]
fn cif_handshake_filter_extension() {
    let cfg = "fec,cols:10,rows:5,layout:staircase,arq:onreq";
    let original = CifHandshake {
        filter: Some(cfg.to_string()),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.filter.as_deref(), Some(cfg));
}

#[test]
fn cif_handshake_marshal_v4() {
    let hs = CifHandshake {
        version: 4,
        initial_packet_sequence_number: 500,
        max_transmission_unit_size: 1500,
        max_flow_window_size: 8192,
        handshake_type: HandshakeType::INDUCTION,
        srt_socket_id: 1,
        syn_cookie: 0x1234_5678,
        peer_ip: ipv4(10, 0, 0, 1),
        ..Default::default()
    };
    let data = hs.marshal_cif().unwrap();
    assert_eq!(data.len(), 48);
    assert_eq!(get_u16(&data, 4), 0, "v4 encryption field");
    assert_eq!(get_u16(&data, 6), 2, "v4 extension field");

    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.version, 4);
}

#[test]
fn cif_handshake_invalid_encryption_field() {
    let mut data = base_conclusion().marshal_cif().unwrap().to_vec();
    put_u16(&mut data, 4, 5); // invalid encryption field
    assert!(matches!(
        CifHandshake::unmarshal_cif(&data),
        Err(Error::InvalidEncryptionField(5))
    ));
}

#[test]
fn cif_handshake_unmarshal_too_short() {
    assert!(matches!(
        CifHandshake::unmarshal_cif(&[0u8; 20]),
        Err(Error::HandshakeTooShort(20))
    ));
}

#[test]
fn cif_handshake_non_conclusion_early_return() {
    let hs = CifHandshake {
        handshake_type: HandshakeType::DONE,
        hs: None,
        is_request: false,
        ..base_conclusion()
    };
    let data = hs.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.handshake_type, HandshakeType::DONE);
    assert!(parsed.hs.is_none());
    assert!(parsed.km.is_none());
    assert!(parsed.stream_id.is_none());
    assert!(parsed.congestion.is_none());
    assert!(parsed.filter.is_none());
    assert!(parsed.group.is_none());
}

#[test]
fn cif_handshake_conclusion_no_extensions() {
    let mut data = vec![0u8; 48];
    put_u32(&mut data, 0, 5); // version 5
    put_u32(&mut data, 20, 0xFFFF_FFFF); // CONCLUSION
    put_u32(&mut data, 24, 1);
    data[32..36].copy_from_slice(&[127, 0, 0, 1]);

    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert!(parsed.hs.is_none());
    assert!(parsed.km.is_none());
    assert!(parsed.stream_id.is_none());
}

#[test]
fn cif_handshake_truncated_extension() {
    let mut data = base_conclusion().marshal_cif().unwrap().to_vec();
    put_u16(&mut data, 6, 1); // extension field = HasHS
    let mut ext_hdr = [0u8; 4];
    put_u16(&mut ext_hdr, 0, SubType::HSREQ.value());
    put_u16(&mut ext_hdr, 2, 4); // claims 16 bytes
    data.extend_from_slice(&ext_hdr);
    data.extend_from_slice(&[0, 0, 0, 0]); // only 4

    assert!(matches!(
        CifHandshake::unmarshal_cif(&data),
        Err(Error::ExtensionTruncated { .. })
    ));
}

#[test]
fn cif_handshake_duplicate_extension() {
    let mut data = base_conclusion().marshal_cif().unwrap().to_vec();
    let mut hs_data = [0u8; 12];
    put_u32(&mut hs_data, 0, 0x0001_0401);
    put_u32(&mut hs_data, 4, flags::TSBPD_SEND);
    put_u16(&mut hs_data, 8, 100);
    put_u16(&mut hs_data, 10, 100);
    append_extension(&mut data, SubType::HSREQ, &hs_data);

    assert!(matches!(
        CifHandshake::unmarshal_cif(&data),
        Err(Error::DuplicateExtension(_))
    ));
}

#[test]
fn cif_handshake_hs_ext_wrong_length() {
    let mut data = vec![0u8; 48];
    put_u32(&mut data, 0, 5);
    put_u16(&mut data, 6, 1); // HasHS
    put_u32(&mut data, 20, 0xFFFF_FFFF); // CONCLUSION
    data[32..36].copy_from_slice(&[127, 0, 0, 1]);
    append_extension(&mut data, SubType::HSREQ, &[0u8; 8]); // wrong length

    assert!(matches!(
        CifHandshake::unmarshal_cif(&data),
        Err(Error::HsExtensionWrongLength(8))
    ));
}

#[test]
fn cif_handshake_hsrsp() {
    let original = CifHandshake {
        is_request: false,
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert!(!parsed.is_request);
    assert!(parsed.hs.is_some());
}

#[test]
fn cif_handshake_kmrsp() {
    let km = CifKeyMaterial {
        s: 0,
        version: 1,
        packet_type: 2,
        sign: 0x2029,
        key_based_encryption: PacketEncryption::Even,
        key_encryption_key_index: 0,
        cipher: 2,
        authentication: 0,
        stream_encapsulation: 2,
        salt_len: 16,
        key_len: 16,
        salt: Bytes::from(vec![0u8; 16]),
        wrap: Bytes::from(vec![0u8; 24]),
        error: 0,
    };
    let original = CifHandshake {
        is_request: false,
        km: Some(km),
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert!(!parsed.is_request);
    let km = parsed.km.expect("HasKM");
    assert_eq!(km.cipher, 2);
}

#[test]
fn cif_handshake_ipv6() {
    let ipv6: IpAddr = "2001:db8::1".parse().unwrap();
    let original = CifHandshake {
        handshake_type: HandshakeType::INDUCTION,
        peer_ip: Some(ipv6),
        hs: None,
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.peer_ip, Some(ipv6));
}

#[test]
fn cif_handshake_nil_ip() {
    let original = CifHandshake {
        handshake_type: HandshakeType::INDUCTION,
        peer_ip: None,
        hs: None,
        ..base_conclusion()
    };
    let data = original.marshal_cif().unwrap();
    let parsed = CifHandshake::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.peer_ip, ipv4(0, 0, 0, 0));
}

#[test]
fn cif_handshake_stream_id_too_long() {
    let mut data = vec![0u8; 48];
    put_u32(&mut data, 0, 5);
    put_u16(&mut data, 6, 4); // config
    put_u32(&mut data, 20, 0xFFFF_FFFF);
    data[32..36].copy_from_slice(&[127, 0, 0, 1]);
    append_extension(&mut data, SubType::SID, &[b'A'; 516]);

    assert!(matches!(
        CifHandshake::unmarshal_cif(&data),
        Err(Error::StreamIdTooLong(516))
    ));
}

#[test]
fn cif_handshake_extension_unmarshal_too_short() {
    assert!(matches!(
        CifHandshakeExtension::unmarshal_cif(&[0u8; 8]),
        Err(Error::HsExtensionTooShort(8))
    ));
}

// ---- Key material ---------------------------------------------------------

/// A valid AES-128-CTR KM buffer with one key (56 bytes).
fn valid_km_data() -> Vec<u8> {
    let mut data = vec![0u8; 56];
    data[0] = 0x12; // S=0, Version=1, PacketType=2
    put_u16(&mut data, 1, 0x2029);
    data[3] = 0x01; // KF=even
    data[8] = 2; // AES-CTR
    data[9] = 0; // auth=0
    data[10] = 2; // SE=2
    data[14] = 4; // SLen=16
    data[15] = 4; // KLen=16
    data
}

#[test]
fn cif_km_error_response() {
    let km = CifKeyMaterial {
        error: 2,
        ..Default::default()
    };
    let data = km.marshal_cif().unwrap();
    assert_eq!(data.len(), 4);
    assert_eq!(get_u32(&data, 0), 2);
    let parsed = CifKeyMaterial::unmarshal_cif(&data).unwrap();
    assert_eq!(parsed.error, 2);
}

#[test]
fn cif_km_unmarshal_too_short() {
    assert!(matches!(
        CifKeyMaterial::unmarshal_cif(&[0u8; 8]),
        Err(Error::KeyMaterialTooShort(8))
    ));
}

#[test]
fn cif_km_valid_roundtrip() {
    let km = CifKeyMaterial::unmarshal_cif(&valid_km_data()).unwrap();
    assert_eq!(km.version, 1);
    assert_eq!(km.packet_type, 2);
    assert_eq!(km.sign, 0x2029);
    assert_eq!(km.cipher, 2);
    assert_eq!(km.authentication, 0);
    assert_eq!(km.stream_encapsulation, 2);
    assert_eq!(km.salt_len, 16);
    assert_eq!(km.key_len, 16);
    assert_eq!(km.salt.len(), 16);
    assert_eq!(km.wrap.len(), 24);
}

#[test]
#[allow(clippy::type_complexity)]
fn cif_km_validation_errors() {
    let cases: Vec<(Box<dyn Fn(&mut Vec<u8>)>, &str)> = vec![
        (Box::new(|d: &mut Vec<u8>| d[0] = 0x22), "invalid version"),
        (
            Box::new(|d: &mut Vec<u8>| d[0] = 0x13),
            "invalid packet type",
        ),
        (
            Box::new(|d: &mut Vec<u8>| put_u16(d, 1, 0xBEEF)),
            "invalid signature",
        ),
        (Box::new(|d: &mut Vec<u8>| d[3] = 0x00), "no key indicated"),
        (Box::new(|d: &mut Vec<u8>| d[8] = 3), "unsupported cipher"),
        (
            Box::new(|d: &mut Vec<u8>| {
                d[8] = 4;
                d[9] = 0;
            }),
            "GCM no auth",
        ),
        (
            Box::new(|d: &mut Vec<u8>| {
                d[8] = 2;
                d[9] = 1;
            }),
            "CTR with auth",
        ),
        (Box::new(|d: &mut Vec<u8>| d[10] = 1), "invalid SE"),
        (Box::new(|d: &mut Vec<u8>| d[15] = 5), "invalid key length"),
        (Box::new(|d: &mut Vec<u8>| d[14] = 3), "invalid salt length"),
    ];
    for (mutate, label) in cases {
        let mut data = valid_km_data();
        mutate(&mut data);
        assert!(
            CifKeyMaterial::unmarshal_cif(&data).is_err(),
            "expected error for {label}"
        );
    }
}

#[test]
fn cif_km_data_too_short_for_salt() {
    let mut data = vec![0u8; 24];
    data[0] = 0x12;
    put_u16(&mut data, 1, 0x2029);
    data[3] = 0x01;
    data[8] = 2;
    data[10] = 2;
    data[14] = 4;
    data[15] = 4;
    assert!(CifKeyMaterial::unmarshal_cif(&data).is_err());
}

#[test]
fn cif_km_data_too_short_for_wrap() {
    let mut data = vec![0u8; 40];
    data[0] = 0x12;
    put_u16(&mut data, 1, 0x2029);
    data[3] = 0x01;
    data[8] = 2;
    data[10] = 2;
    data[14] = 4;
    data[15] = 4;
    assert!(CifKeyMaterial::unmarshal_cif(&data).is_err());
}

#[test]
fn cif_km_length_inconsistent() {
    let mut data = valid_km_data();
    data.extend_from_slice(&[0xFF, 0xFF, 0xFF, 0xFF]);
    assert!(matches!(
        CifKeyMaterial::unmarshal_cif(&data),
        Err(Error::KeyMaterial("length inconsistent"))
    ));
}

#[test]
fn cif_km_both_keys() {
    let mut data = vec![0u8; 72];
    data[0] = 0x12;
    put_u16(&mut data, 1, 0x2029);
    data[3] = 0x03; // both
    data[8] = 2;
    data[10] = 2;
    data[14] = 4;
    data[15] = 4;
    let km = CifKeyMaterial::unmarshal_cif(&data).unwrap();
    assert_eq!(km.key_based_encryption, PacketEncryption::Both);
    assert_eq!(km.wrap.len(), 40);
}

#[test]
fn cif_km_gcm_valid() {
    let mut data = valid_km_data();
    data[8] = 4; // GCM
    data[9] = 1; // auth
    let km = CifKeyMaterial::unmarshal_cif(&data).unwrap();
    assert_eq!(km.cipher, 4);
    assert_eq!(km.authentication, 1);
}

#[test]
fn cif_km_salt_len_zero() {
    let mut data = vec![0u8; 40];
    data[0] = 0x12;
    put_u16(&mut data, 1, 0x2029);
    data[3] = 0x01;
    data[8] = 2;
    data[10] = 2;
    data[14] = 0; // SLen=0
    data[15] = 4;
    let km = CifKeyMaterial::unmarshal_cif(&data).unwrap();
    assert_eq!(km.salt_len, 0);
    assert_eq!(km.salt.len(), 0);
}

#[test]
fn cif_km_marshal_roundtrip() {
    let km = CifKeyMaterial::unmarshal_cif(&valid_km_data()).unwrap();
    let data = km.marshal_cif().unwrap();
    assert_eq!(&data[..], &valid_km_data()[..]);
}

// ---- Display --------------------------------------------------------------

#[test]
fn handshake_type_string() {
    assert_eq!(HandshakeType::DONE.to_string(), "DONE");
    assert_eq!(HandshakeType::AGREEMENT.to_string(), "AGREEMENT");
    assert_eq!(HandshakeType::CONCLUSION.to_string(), "CONCLUSION");
    assert_eq!(HandshakeType::WAVEHAND.to_string(), "WAVEHAND");
    assert_eq!(HandshakeType::INDUCTION.to_string(), "INDUCTION");
    assert_eq!(HandshakeType(1002).to_string(), "REJECT(1002)");
}

#[test]
fn handshake_type_is_handshake() {
    for ht in [
        HandshakeType::DONE,
        HandshakeType::AGREEMENT,
        HandshakeType::CONCLUSION,
        HandshakeType::WAVEHAND,
        HandshakeType::INDUCTION,
    ] {
        assert!(ht.is_handshake());
        assert!(!ht.is_rejection());
    }
    for ht in [
        HandshakeType(1000),
        HandshakeType(1002),
        HandshakeType(1010),
    ] {
        assert!(!ht.is_handshake());
        assert!(ht.is_rejection());
    }
}

#[test]
fn ctrl_type_string() {
    assert_eq!(CtrlType::HANDSHAKE.to_string(), "HANDSHAKE");
    assert_eq!(CtrlType::KEEPALIVE.to_string(), "KEEPALIVE");
    assert_eq!(CtrlType::ACK.to_string(), "ACK");
    assert_eq!(CtrlType::NAK.to_string(), "NAK");
    assert_eq!(CtrlType::SHUTDOWN.to_string(), "SHUTDOWN");
    assert_eq!(CtrlType::ACKACK.to_string(), "ACKACK");
    assert_eq!(CtrlType::DROPREQ.to_string(), "DROPREQ");
    assert_eq!(CtrlType::USER.to_string(), "USER");
    assert_eq!(CtrlType::WARN.to_string(), "CTRL(4)");
    assert_eq!(CtrlType::PEER_ERROR.to_string(), "CTRL(8)");
    assert_eq!(CtrlType(0x1234).to_string(), "CTRL(4660)");
}

#[test]
fn sub_type_string() {
    assert_eq!(SubType::NONE.to_string(), "NONE");
    assert_eq!(SubType::HSREQ.to_string(), "HSREQ");
    assert_eq!(SubType::HSRSP.to_string(), "HSRSP");
    assert_eq!(SubType::KMREQ.to_string(), "KMREQ");
    assert_eq!(SubType::KMRSP.to_string(), "KMRSP");
    assert_eq!(SubType::SID.to_string(), "SID");
    assert_eq!(SubType::CONGESTION.to_string(), "CONGESTION");
    assert_eq!(SubType::FILTER.to_string(), "FILTER");
    assert_eq!(SubType::GROUP.to_string(), "GROUP");
    assert_eq!(SubType(99).to_string(), "EXT(99)");
}

// ---- Fuzz-derived property tests ------------------------------------------

/// Deterministic byte-pattern generator (xorshift) for fuzz-style sweeps —
/// avoids randomness while still covering varied lengths and contents.
fn pseudo_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 24) as u8
        })
        .collect()
}

#[test]
fn fuzz_parse_never_panics() {
    for seed in 0..256u64 {
        for len in [0usize, 1, 4, 15, 16, 24, 44, 64, 128] {
            let data = pseudo_bytes(seed.wrapping_mul(2_654_435_761), len);
            if let Ok(p) = Packet::parse(&data, addr()) {
                let mut buf = vec![0u8; HEADER_SIZE + p.data.len() + 64];
                let _ = p.marshal(&mut buf);
                let _ = p.clone();
            }
        }
    }
}

#[test]
fn fuzz_header_unmarshal_never_panics() {
    for seed in 0..512u64 {
        for len in [0usize, 4, 15, 16] {
            let data = pseudo_bytes(seed.wrapping_mul(40_503), len);
            if let Ok(h) = Header::unmarshal(&data) {
                let mut buf = [0u8; HEADER_SIZE];
                h.marshal(&mut buf);
            }
        }
    }
}

#[test]
fn fuzz_cifs_never_panic() {
    for seed in 0..512u64 {
        for len in [0usize, 2, 4, 8, 16, 28, 48, 56, 128] {
            let data = pseudo_bytes(seed.wrapping_mul(2_246_822_519), len);

            if let Ok(ack) = CifAck::unmarshal_cif(&data) {
                let _ = ack.marshal_cif();
            }
            if let Ok(nak) = CifNak::unmarshal_cif(&data) {
                let _ = nak.marshal_cif();
            }
            if let Ok(hs) = CifHandshake::unmarshal_cif(&data) {
                let _ = hs.marshal_cif();
            }
            if let Ok(km) = CifKeyMaterial::unmarshal_cif(&data) {
                let _ = km.marshal_cif();
            }
        }
    }
}
