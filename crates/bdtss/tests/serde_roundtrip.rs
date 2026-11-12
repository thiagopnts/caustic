//! Verifies the optional `serde` feature: every public data type round-trips
//! through JSON.
#![cfg(feature = "serde")]

use bdtss::{
    Bytes, DataKind, DemuxerData, ElementaryStream, Packet, PacketHeader, Pat,
    PatProgram, Pes, Pmt, StreamType, Timestamp,
};

fn roundtrip<T>(value: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(value).unwrap();
    let back: T = serde_json::from_str(&json).unwrap();
    assert_eq!(value, &back, "round-trip mismatch for {json}");
}

#[test]
fn data_types_round_trip() {
    roundtrip(&Timestamp(2_790_000));
    roundtrip(&StreamType::H264);
    roundtrip(&StreamType::Other(0xAB));

    roundtrip(&PacketHeader {
        pid: 0x100,
        continuity_counter: 7,
        has_adaptation_field: true,
        has_payload: true,
        payload_unit_start: false,
        transport_error: false,
        discontinuity: true,
    });

    roundtrip(&Packet {
        header: PacketHeader {
            pid: 0x1FFF,
            continuity_counter: 0,
            has_adaptation_field: false,
            has_payload: true,
            payload_unit_start: true,
            transport_error: false,
            discontinuity: false,
        },
        payload: Bytes::from_static(&[1, 2, 3, 4]),
    });

    roundtrip(&PatProgram {
        program_number: 1,
        pmt_pid: 0x1000,
    });

    let pmt = Pmt {
        program_number: 1,
        pcr_pid: 0x100,
        version: 3,
        current_next_indicator: true,
        program_info: Bytes::from_static(&[0x05, 0x04, b'C', b'U', b'E', b'I']),
        elementary_streams: vec![ElementaryStream {
            stream_type: StreamType::H264,
            pid: 0x100,
            descriptors: Bytes::from_static(&[0x59, 0x01, 0xAB]),
        }],
    };
    roundtrip(&pmt);

    roundtrip(&DemuxerData {
        pid: 0,
        kind: DataKind::Pat(Pat {
            transport_stream_id: 1,
            version: 0,
            current_next_indicator: true,
            programs: vec![PatProgram {
                program_number: 1,
                pmt_pid: 0x1000,
            }],
        }),
    });

    roundtrip(&DemuxerData {
        pid: 0x100,
        kind: DataKind::Pes(Pes {
            stream_id: 0xE0,
            pts: Some(Timestamp(90_000)),
            dts: None,
            data: Bytes::from_static(&[0xDE, 0xAD]),
            corrupt: true,
            discontinuity: false,
        }),
    });

    roundtrip(&DemuxerData {
        pid: 0x1F0,
        kind: DataKind::Section(Bytes::from_static(&[0xFC, 0x30, 0x00])),
    });
}
