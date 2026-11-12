//! Encoding: every modelled shape round-trips, and values that do not fit
//! their fields are errors, never truncated.

mod common;

use beacon::{
    BreakDuration, DeliveryRestrictions, EncodeError, Segmentation,
    SegmentationDescriptor, SegmentationType, Splice, SpliceCommand, SpliceDescriptor,
    SpliceInfoSection, SpliceInsert, SpliceMode, SpliceTime, SubSegment, Upid,
};
use common::crc_ok;

fn insert(mode: SpliceMode) -> SpliceInfoSection {
    SpliceInfoSection {
        command: SpliceCommand::Insert(SpliceInsert {
            event_id: 0x1234,
            splice: Some(Splice {
                out_of_network: true,
                mode,
                break_duration: Some(BreakDuration {
                    auto_return: false,
                    duration: 30 * 90_000,
                }),
                unique_program_id: 0xBEEF,
                avail_num: 1,
                avails_expected: 2,
            }),
        }),
        ..Default::default()
    }
}

fn segmentation(segmentation: Segmentation) -> SpliceInfoSection {
    SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
        descriptors: vec![SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id: 0x4800_0001,
            segmentation: Some(segmentation),
        })],
        ..Default::default()
    }
}

fn round_trips(section: &SpliceInfoSection) {
    let bytes = section.encode().unwrap();
    assert!(crc_ok(&bytes));
    assert_eq!(&SpliceInfoSection::decode(&bytes).unwrap(), section);
}

#[test]
fn every_splice_mode_round_trips() {
    let time = SpliceTime::at(1_936_310_318);
    for mode in [
        SpliceMode::ProgramImmediate,
        SpliceMode::Program(time),
        SpliceMode::Program(SpliceTime::default()),
        SpliceMode::ComponentsImmediate(vec![0x01, 0x02]),
        SpliceMode::Components(vec![(0x01, time), (0x02, SpliceTime::default())]),
        SpliceMode::Components(Vec::new()),
    ] {
        round_trips(&insert(mode));
    }
}

#[test]
fn only_whole_program_splices_have_a_splice_time() {
    let at = |mode| insert(mode).splice_time();
    assert_eq!(
        at(SpliceMode::Program(SpliceTime::at(900_000))),
        Some(900_000)
    );
    assert_eq!(at(SpliceMode::ProgramImmediate), None);
    assert_eq!(
        at(SpliceMode::Components(vec![(1, SpliceTime::at(900_000))])),
        None
    );
}

#[test]
fn the_adjustment_applies_modulo_the_33_bit_clock() {
    let section = SpliceInfoSection {
        pts_adjustment: 1_000,
        command: SpliceCommand::TimeSignal(SpliceTime::at((1 << 33) - 400)),
        ..Default::default()
    };
    assert_eq!(section.splice_time(), Some(600));
}

#[test]
fn every_segmentation_field_round_trips() {
    round_trips(&segmentation(Segmentation {
        type_id: SegmentationType::DistributorPlacementOpportunityStart,
        segment_num: 1,
        segments_expected: 4,
        sub_segment: Some(SubSegment {
            num: 2,
            expected: 3,
        }),
        duration: Some((1 << 40) - 1),
        upid: Upid {
            upid_type: 0x0F,
            value: b"urn:uuid:5e1f0b1c".to_vec(),
        },
        delivery_restrictions: Some(DeliveryRestrictions {
            web_delivery_allowed: false,
            no_regional_blackout: true,
            archive_allowed: false,
            device_restrictions: 1,
        }),
        components: Some(vec![(0x01, 0), (0x02, (1 << 33) - 1)]),
    }));
    // Component mode without components is a shape of its own.
    round_trips(&segmentation(Segmentation {
        components: Some(Vec::new()),
        ..Default::default()
    }));
}

#[test]
fn values_beyond_their_fields_are_errors() {
    let overflow = |section: SpliceInfoSection| match section.encode() {
        Err(EncodeError::Overflow { field, value, max }) => (field, value, max),
        other => panic!("expected an overflow, got {other:?}"),
    };
    let max33 = (1 << 33) - 1;
    assert_eq!(
        overflow(SpliceInfoSection {
            sap_type: 4,
            ..Default::default()
        }),
        ("sap_type", 4, 3)
    );
    assert_eq!(
        overflow(SpliceInfoSection {
            pts_adjustment: 1 << 33,
            ..Default::default()
        }),
        ("pts_adjustment", 1 << 33, max33)
    );
    assert_eq!(
        overflow(SpliceInfoSection {
            tier: 0x1000,
            ..Default::default()
        }),
        ("tier", 0x1000, 0xFFF)
    );
    assert_eq!(
        overflow(insert(SpliceMode::Program(SpliceTime::at(1 << 33)))),
        ("pts_time", 1 << 33, max33)
    );
    assert_eq!(
        overflow(insert(SpliceMode::ComponentsImmediate(vec![0; 256]))),
        ("component_count", 256, 255)
    );
    assert_eq!(
        overflow(segmentation(Segmentation {
            duration: Some(1 << 40),
            ..Default::default()
        })),
        ("segmentation_duration", 1 << 40, (1 << 40) - 1)
    );
    assert_eq!(
        overflow(segmentation(Segmentation {
            upid: Upid {
                upid_type: 0x0F,
                value: vec![b'a'; 256],
            },
            ..Default::default()
        })),
        ("segmentation_upid_length", 256, 255)
    );
    assert_eq!(
        overflow(segmentation(Segmentation {
            delivery_restrictions: Some(DeliveryRestrictions {
                web_delivery_allowed: true,
                no_regional_blackout: true,
                archive_allowed: true,
                device_restrictions: 4,
            }),
            ..Default::default()
        })),
        ("device_restrictions", 4, 3)
    );
    assert_eq!(
        overflow(SpliceInfoSection {
            descriptors: vec![SpliceDescriptor::Unknown {
                tag: 0x01,
                data: vec![0; 256],
            }],
            ..Default::default()
        }),
        ("descriptor_length", 256, 255)
    );
    // 4,077 command bytes push section_length one past its limit.
    assert_eq!(
        overflow(SpliceInfoSection {
            command: SpliceCommand::Unknown {
                command_type: 0xFF,
                data: vec![0; 4_077],
            },
            ..Default::default()
        }),
        ("section_length", 4_094, 4_093)
    );
}

#[test]
fn sub_segments_need_a_type_that_carries_them() {
    let section = segmentation(Segmentation {
        type_id: SegmentationType::BreakStart,
        sub_segment: Some(SubSegment {
            num: 1,
            expected: 1,
        }),
        ..Default::default()
    });
    let error = section.encode().unwrap_err();
    assert_eq!(error, EncodeError::SubSegment(SegmentationType::BreakStart));
    assert_eq!(
        error.to_string(),
        "Break Start (0x22) segmentation carries no sub-segments"
    );
    assert!(SegmentationType::ProviderAdStart.has_sub_segments());
    assert!(!SegmentationType::ProviderAdEnd.has_sub_segments());
}

#[test]
fn the_default_section_is_a_heartbeat() {
    let bytes = SpliceInfoSection::default().encode().unwrap();
    assert_eq!(
        bytes,
        common::raw_section(0, 0, 0x00, &[], &[]),
        "a splice_null with no SAP type and the 0xFFF tier"
    );
}
