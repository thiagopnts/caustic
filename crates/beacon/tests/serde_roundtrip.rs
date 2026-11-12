//! With the `serde` feature, every data type round-trips through JSON.

#![cfg(feature = "serde")]

use beacon::{
    BreakDuration, DeliveryRestrictions, Segmentation, SegmentationDescriptor,
    SegmentationType, Splice, SpliceCommand, SpliceDescriptor, SpliceInfoSection,
    SpliceInsert, SpliceMode, SpliceTime, SubSegment, Upid,
};

fn round_trip<T>(value: &T)
where
    T: serde::Serialize + serde::de::DeserializeOwned + PartialEq + std::fmt::Debug,
{
    let json = serde_json::to_string(value).unwrap();
    let back: T = serde_json::from_str(&json).unwrap();
    assert_eq!(value, &back, "{json}");
}

#[test]
fn data_types_round_trip() {
    round_trip(&SegmentationType::ProviderAdStart);
    round_trip(&SegmentationType::Other(0xAB));
    round_trip(&SpliceTime::at(900_000));
    round_trip(&SpliceMode::Components(vec![(1, SpliceTime::default())]));
    round_trip(&SpliceCommand::Unknown {
        command_type: 0x07,
        data: vec![1, 2, 3],
    });
    round_trip(&SpliceDescriptor::Unknown {
        tag: 0xFE,
        data: vec![0xDE, 0xAD],
    });
}

#[test]
fn whole_sections_round_trip() {
    let insert = SpliceInfoSection {
        command: SpliceCommand::Insert(SpliceInsert {
            event_id: 5,
            splice: Some(Splice {
                out_of_network: true,
                mode: SpliceMode::Program(SpliceTime::at(900_000)),
                break_duration: Some(BreakDuration {
                    auto_return: true,
                    duration: 8_100_000,
                }),
                unique_program_id: 1,
                avail_num: 1,
                avails_expected: 1,
            }),
        }),
        ..Default::default()
    };
    round_trip(&insert);

    let time_signal = SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
        descriptors: vec![
            SpliceDescriptor::Segmentation(SegmentationDescriptor {
                event_id: 1,
                segmentation: Some(Segmentation {
                    type_id: SegmentationType::ProviderPlacementOpportunityStart,
                    segment_num: 1,
                    segments_expected: 2,
                    sub_segment: Some(SubSegment {
                        num: 1,
                        expected: 4,
                    }),
                    duration: Some(2_700_000),
                    upid: Upid {
                        upid_type: 0x08,
                        value: vec![0, 0, 0, 0, 0x2C, 0xA0, 0xA1, 0x8A],
                    },
                    delivery_restrictions: Some(DeliveryRestrictions {
                        web_delivery_allowed: false,
                        no_regional_blackout: true,
                        archive_allowed: true,
                        device_restrictions: 3,
                    }),
                    components: Some(vec![(1, 0)]),
                }),
            }),
            SpliceDescriptor::Segmentation(SegmentationDescriptor {
                event_id: 2,
                segmentation: None,
            }),
        ],
        ..Default::default()
    };
    round_trip(&time_signal);
}

#[test]
fn segmentation_types_serialize_by_name() {
    let json = serde_json::to_string(&SegmentationType::ProviderAdStart).unwrap();
    assert_eq!(json, "\"ProviderAdStart\"");
}
