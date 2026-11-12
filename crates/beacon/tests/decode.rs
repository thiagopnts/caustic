//! Strict, panic-free decoding: integrity checks, the legacy `0xFFF`
//! command length, truncation, lying lengths, cancellations, unknown
//! commands and descriptors, and 33- and 40-bit boundaries.

mod common;

use beacon::{
    BreakDuration, Error, Segmentation, SegmentationDescriptor, SegmentationType, Splice,
    SpliceCommand, SpliceDescriptor, SpliceInfoSection, SpliceInsert, SpliceTime, Upid,
};
use common::*;

const PROVIDER_AD_START: &str = "fc302700000000000000fff00506fe000dbba00011020f43554549000000017fbf0000300101ee197d02";

fn round_trip(section: &SpliceInfoSection) -> SpliceInfoSection {
    SpliceInfoSection::decode(&section.encode().unwrap()).unwrap()
}

#[test]
fn rejects_a_bad_table_id() {
    let mut data = hex(PROVIDER_AD_START);
    data[0] = 0x00;
    fix_crc(&mut data);
    assert_eq!(
        SpliceInfoSection::decode(&data),
        Err(Error::BadTableId(0x00))
    );
}

#[test]
fn rejects_a_bad_crc() {
    let mut data = hex(PROVIDER_AD_START);
    data[10] ^= 0xFF;
    assert!(matches!(
        SpliceInfoSection::decode(&data),
        Err(Error::CrcMismatch { .. })
    ));
}

#[test]
fn rejects_short_input() {
    for data in [&[0xFC, 0x00, 0x11, 0x00][..], &[]] {
        assert!(matches!(
            SpliceInfoSection::decode(data),
            Err(Error::SectionTooShort { min: 20, .. })
        ));
    }
}

#[test]
fn rejects_a_length_that_disagrees_with_section_length() {
    let data = hex(PROVIDER_AD_START);
    let mut longer = data.clone();
    longer.push(0xFF); // stuffing after the section
    assert_eq!(
        SpliceInfoSection::decode(&longer),
        Err(Error::LengthMismatch {
            declared: 42,
            actual: 43
        })
    );
    assert_eq!(
        SpliceInfoSection::decode(&data[..41]),
        Err(Error::LengthMismatch {
            declared: 42,
            actual: 41
        })
    );
}

#[test]
fn rejects_encrypted_sections() {
    let mut data = hex(PROVIDER_AD_START);
    data[4] |= 0x80; // encrypted_packet
    fix_crc(&mut data);
    assert_eq!(SpliceInfoSection::decode(&data), Err(Error::Encrypted));
}

#[test]
fn the_legacy_unspecified_length_decodes_like_an_explicit_one() {
    let explicit = hex(PROVIDER_AD_START);
    let baseline = SpliceInfoSection::decode(&explicit).unwrap();

    // splice_command_length is the low nibble of byte 11 and byte 12.
    let mut legacy = explicit.clone();
    legacy[11] |= 0x0F;
    legacy[12] = 0xFF;
    fix_crc(&mut legacy);

    let decoded = SpliceInfoSection::decode(&legacy).unwrap();
    assert_eq!(decoded, baseline);
    // Re-encoding writes the explicit length.
    assert_eq!(decoded.encode().unwrap(), explicit);
}

#[test]
fn an_unknown_command_of_unspecified_length_cannot_be_delimited() {
    let section = raw_section(0, 0xFFF, 0x07, &[0x00, 0x00, 0x00], &[]);
    assert_eq!(
        SpliceInfoSection::decode(&section),
        Err(Error::UndelimitedCommand(0x07))
    );
}

#[test]
fn a_command_running_into_the_crc_is_truncated() {
    let command = time_signal_body(Some(900_000));
    let section = raw_section(0, 40, 0x06, &command, &[]);
    assert!(matches!(
        SpliceInfoSection::decode(&section),
        Err(Error::Truncated { .. })
    ));
}

#[test]
fn a_cancelled_splice_insert_round_trips() {
    let section = SpliceInfoSection {
        command: SpliceCommand::Insert(SpliceInsert {
            event_id: 42,
            splice: None,
        }),
        ..Default::default()
    };
    let bytes = section.encode().unwrap();
    // A cancellation is the event id and the flag byte, nothing more.
    assert_eq!(&bytes[11..19], &[0xF0, 0x05, 0x05, 0, 0, 0, 42, 0xFF]);
    assert_eq!(SpliceInfoSection::decode(&bytes).unwrap(), section);
}

#[test]
fn a_cancelled_segmentation_descriptor_stays_a_cancellation() {
    // CUEI, the event id, and the flags: cancel, compliance, reserved.
    let mut body = b"CUEI".to_vec();
    body.extend_from_slice(&777u32.to_be_bytes());
    body.push(0xFF);
    let section = time_signal(900_000, &descriptor(0x02, &body));

    let decoded = SpliceInfoSection::decode(&section).unwrap();
    assert_eq!(
        decoded.descriptors,
        [SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id: 777,
            segmentation: None,
        })]
    );
    assert_eq!(decoded.encode().unwrap(), section);
}

#[test]
fn a_upid_is_kept_and_the_fields_after_it_land_right() {
    // A four-byte URI UPID; segmentation_type_id follows it, so skipping it
    // wrongly would read the wrong type.
    let mut b = Bits::new();
    b.bytes(b"CUEI");
    b.put(32, 9); // segmentation_event_id
    b.bit(false); // segmentation_event_cancel_indicator
    b.bit(true); // segmentation_event_id_compliance_indicator
    b.put(6, 0x3F);
    b.bit(true); // program_segmentation_flag
    b.bit(false); // segmentation_duration_flag
    b.bit(true); // delivery_not_restricted_flag
    b.put(5, 0x1F);
    b.put(8, 0x0F); // segmentation_upid_type: URI
    b.put(8, 4);
    b.bytes(b"test");
    b.put(8, 0x30); // Provider Advertisement Start
    b.put(8, 1);
    b.put(8, 1);
    let section = time_signal(900_000, &descriptor(0x02, &b.finish()));

    let decoded = SpliceInfoSection::decode(&section).unwrap();
    let SpliceDescriptor::Segmentation(SegmentationDescriptor {
        event_id: 9,
        segmentation: Some(segmentation),
    }) = &decoded.descriptors[0]
    else {
        panic!("expected segmentation 9, got {:?}", decoded.descriptors);
    };
    assert_eq!(segmentation.type_id, SegmentationType::ProviderAdStart);
    assert_eq!(
        segmentation.upid,
        Upid {
            upid_type: 0x0F,
            value: b"test".to_vec()
        }
    );
    assert_eq!(
        (segmentation.segment_num, segmentation.segments_expected),
        (1, 1)
    );
    assert_eq!(decoded.encode().unwrap(), section);
}

#[test]
fn a_malformed_segmentation_descriptor_is_kept_raw() {
    // Not a cancellation, but nothing follows the flags.
    let mut body = b"CUEI".to_vec();
    body.extend_from_slice(&1u32.to_be_bytes());
    body.push(0x7F);
    let section = time_signal(900_000, &descriptor(0x02, &body));

    let decoded = SpliceInfoSection::decode(&section).unwrap();
    assert_eq!(
        decoded.descriptors,
        [SpliceDescriptor::Unknown {
            tag: 0x02,
            data: body
        }]
    );
    assert_eq!(decoded.encode().unwrap(), section);
}

#[test]
fn descriptors_keep_their_count_and_order() {
    let segmentation = |event_id, type_id, segment_num| {
        SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id,
            segmentation: Some(Segmentation {
                type_id,
                segment_num,
                segments_expected: 2,
                ..Default::default()
            }),
        })
    };
    let section = SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
        descriptors: vec![
            segmentation(1, SegmentationType::ProviderAdStart, 1),
            SpliceDescriptor::Unknown {
                tag: 0x01,
                data: vec![0xDE, 0xAD, 0xBE, 0xEF],
            },
            segmentation(2, SegmentationType::ProviderAdEnd, 2),
        ],
        ..Default::default()
    };
    let decoded = round_trip(&section);
    assert_eq!(decoded, section);
    assert_eq!(decoded.descriptors[1].tag(), 0x01);
}

#[test]
fn a_lying_descriptor_loop_length_is_clamped_to_the_section() {
    let base = SpliceInfoSection {
        descriptors: vec![SpliceDescriptor::Unknown {
            tag: 0x01,
            data: vec![0xAA, 0xBB],
        }],
        ..Default::default()
    };
    let mut data = base.encode().unwrap();
    // A splice_null has no body, so descriptor_loop_length is bytes 14 and 15.
    data[14] = 0xFF;
    data[15] = 0xFF;
    fix_crc(&mut data);
    assert_eq!(SpliceInfoSection::decode(&data).unwrap(), base);
}

#[test]
fn unknown_commands_and_descriptors_are_kept_verbatim() {
    let section = SpliceInfoSection {
        tier: 0,
        command: SpliceCommand::Unknown {
            command_type: 0x07,
            data: vec![0xAA, 0xBB, 0xCC],
        },
        descriptors: vec![SpliceDescriptor::Unknown {
            tag: 0xFE,
            data: vec![0x01, 0x02, 0x03],
        }],
        ..Default::default()
    };
    let decoded = round_trip(&section);
    assert_eq!(decoded, section);
    assert_eq!(decoded.command.command_type(), 0x07);
}

#[test]
fn bodies_up_to_their_length_fields_round_trip() {
    // A descriptor body may fill its 8-bit length.
    let section = SpliceInfoSection {
        descriptors: vec![SpliceDescriptor::Unknown {
            tag: 0x01,
            data: vec![0xAB; 255],
        }],
        ..Default::default()
    };
    assert_eq!(round_trip(&section), section);

    // A command body may be large while the section fits section_length.
    let section = SpliceInfoSection {
        command: SpliceCommand::Unknown {
            command_type: 0x07,
            data: vec![0xCD; 4000],
        },
        ..Default::default()
    };
    assert_eq!(round_trip(&section), section);
}

#[test]
fn boundary_values_round_trip() {
    let max33 = (1u64 << 33) - 1;
    let max40 = (1u64 << 40) - 1;
    let section = SpliceInfoSection {
        sap_type: 0,
        pts_adjustment: max33,
        command: SpliceCommand::TimeSignal(SpliceTime::at(max33)),
        descriptors: vec![SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id: u32::MAX,
            segmentation: Some(Segmentation {
                type_id: SegmentationType::Other(0xAB),
                segment_num: 255,
                segments_expected: 255,
                duration: Some(max40),
                ..Default::default()
            }),
        })],
        ..Default::default()
    };
    assert_eq!(round_trip(&section), section);

    let insert = SpliceInfoSection {
        command: SpliceCommand::Insert(SpliceInsert {
            event_id: 1,
            splice: Some(Splice {
                break_duration: Some(BreakDuration {
                    auto_return: true,
                    duration: max33,
                }),
                ..Default::default()
            }),
        }),
        ..Default::default()
    };
    assert_eq!(round_trip(&insert), insert);
}

#[test]
fn every_sap_type_round_trips() {
    for sap_type in 0..=3 {
        let section = SpliceInfoSection {
            sap_type,
            ..Default::default()
        };
        assert_eq!(round_trip(&section).sap_type, sap_type);
    }
}

#[test]
fn a_time_signal_without_a_time_round_trips() {
    let section = SpliceInfoSection {
        pts_adjustment: 12_345,
        tier: 0xABC,
        command: SpliceCommand::TimeSignal(SpliceTime::default()),
        ..Default::default()
    };
    assert_eq!(round_trip(&section), section);
    assert_eq!(section.splice_time(), None);
}

#[test]
fn truncations_and_corruptions_never_panic() {
    let goldens = [
        PROVIDER_AD_START,
        // A legacy 0xFFF length with a section_length too small to hold it.
        "fc300500000000000000ffffff0600003c9064fb",
    ];
    for golden in goldens {
        let full = hex(golden);
        for len in 0..=full.len() {
            let _ = SpliceInfoSection::decode(&full[..len]);
        }
        for i in 0..full.len() {
            let mut data = full.clone();
            data[i] ^= 0xFF;
            let _ = SpliceInfoSection::decode(&data);
            // With a fixed CRC, the corruption reaches the field parsers.
            fix_crc(&mut data);
            let _ = SpliceInfoSection::decode(&data);
        }
    }
    for pattern in [0x00u8, 0xFF, 0xFC] {
        for len in 0..40 {
            let _ = SpliceInfoSection::decode(&vec![pattern; len]);
        }
    }
    assert!(SpliceInfoSection::decode(&hex(goldens[1])).is_err());
}
