//! The sample messages of ANSI/SCTE 35 (section 14): real cues with
//! scheduled splices, delivery restrictions, AiringID UPIDs, and several
//! descriptors. Decoding keeps every field, so re-encoding reproduces each
//! message apart from `cw_index`, which a clear section leaves undefined.

mod common;

use beacon::{
    BreakDuration, DeliveryRestrictions, Segmentation, SegmentationDescriptor,
    SegmentationType, Splice, SpliceCommand, SpliceDescriptor, SpliceInfoSection,
    SpliceInsert, SpliceMode, SpliceTime, Upid,
};
use common::hex;

const PLACEMENT_OPPORTUNITY_START: &str = "fc3034000000000000fffff00506fe72bd0050001e021c435545494800008e7fcf0001a599b00808000000002ca0a18a3402009ac9d17e";
const SPLICE_INSERT: &str = "fc302f000000000000fffff014054800008f7feffe7369c02efe0052ccf500000000000a0008435545490000013562dba30a";
const PLACEMENT_OPPORTUNITY_END: &str = "fc302f000000000000fffff00506fe746290a000190217435545494800008e7f9f0808000000002ca0a18a350200a9cc6758";
const PROGRAM_START_END: &str = "fc3048000000000000fffff00506fe7a4d88b60032021743554549480000187f9f0808000000002ccbc344110000021743554549480000197f9f0808000000002ca4dba01000009972e343";
const PROGRAM_OVERLAP_START: &str = "fc302f000000000000fffff00506feaebfff640019021743554549480000087f9f0808000000002ca56cf5170000951db0a8";
const BLACKOUT_OVERRIDE_PROGRAM_END: &str = "fc3048000000000000fffff00506fe932e380b00320217435545494800000a7f9f0808000000002ca0a1e3180000021743554549480000097f9f0808000000002ca0a18a110000b4217eb0";
const PROGRAM_END: &str = "fc302f000000000000fffff00506feaef17c4c0019021743554549480000077f9f0808000000002ca56c97110000c4876a2e";
const PROGRAM_START_END_PLACEMENT_END: &str = "fc3061000000000000fffff00506fea8cd44ed004b021743554549480000ad7f9f0808000000002cb2d79d350200021743554549480000267f9f0808000000002cb2d79d110000021743554549480000277f9f0808000000002cb2d7b31000008a18869f";

const SAMPLES: [&str; 8] = [
    PLACEMENT_OPPORTUNITY_START,
    SPLICE_INSERT,
    PLACEMENT_OPPORTUNITY_END,
    PROGRAM_START_END,
    PROGRAM_OVERLAP_START,
    BLACKOUT_OVERRIDE_PROGRAM_END,
    PROGRAM_END,
    PROGRAM_START_END_PLACEMENT_END,
];

/// Restrictions that allow everything: web delivery, no regional
/// blackout, archiving, and no device restriction. Every sample but the
/// first carries them.
const ALL_ALLOWED: DeliveryRestrictions = DeliveryRestrictions {
    web_delivery_allowed: true,
    no_regional_blackout: true,
    archive_allowed: true,
    device_restrictions: 3,
};

fn airing_id(id: u64) -> Upid {
    Upid {
        upid_type: 0x08,
        value: id.to_be_bytes().to_vec(),
    }
}

/// The segmentation descriptors of a section, cancellations excluded.
fn segmentations(section: &SpliceInfoSection) -> Vec<(u32, &Segmentation)> {
    section
        .descriptors
        .iter()
        .filter_map(|descriptor| match descriptor {
            SpliceDescriptor::Segmentation(SegmentationDescriptor {
                event_id,
                segmentation: Some(segmentation),
            }) => Some((*event_id, segmentation)),
            _ => None,
        })
        .collect()
}

#[test]
fn every_sample_re_encodes_to_itself_but_for_cw_index() {
    for sample in SAMPLES {
        let original = hex(sample);
        let section = SpliceInfoSection::decode(&original).unwrap();
        let encoded = section.encode().unwrap();
        assert_eq!(encoded.len(), original.len(), "{sample}");
        let crc = original.len() - 4;
        assert_eq!((original[9], encoded[9]), (0xFF, 0x00), "cw_index");
        assert_eq!(encoded[..9], original[..9], "{sample}");
        assert_eq!(encoded[10..crc], original[10..crc], "{sample}");
        assert_eq!(SpliceInfoSection::decode(&encoded).unwrap(), section);
    }
}

#[test]
fn a_placement_opportunity_start_keeps_its_restrictions_duration_and_upid() {
    let section = SpliceInfoSection::decode(&hex(PLACEMENT_OPPORTUNITY_START)).unwrap();
    assert_eq!(
        section.command,
        SpliceCommand::TimeSignal(SpliceTime::at(1_924_989_008))
    );
    assert_eq!(
        segmentations(&section),
        [(
            0x4800_008E,
            &Segmentation {
                type_id: SegmentationType::ProviderPlacementOpportunityStart,
                segment_num: 2,
                segments_expected: 0,
                sub_segment: None, // this sample predates sub-segments
                duration: Some(27_630_000),
                upid: airing_id(0x2CA0_A18A),
                delivery_restrictions: Some(DeliveryRestrictions {
                    web_delivery_allowed: false,
                    ..ALL_ALLOWED
                }),
                components: None,
            }
        )]
    );
}

#[test]
fn a_scheduled_splice_insert_keeps_its_splice_time() {
    let section = SpliceInfoSection::decode(&hex(SPLICE_INSERT)).unwrap();
    assert_eq!(
        section.command,
        SpliceCommand::Insert(SpliceInsert {
            event_id: 0x4800_008F,
            splice: Some(Splice {
                out_of_network: true,
                mode: SpliceMode::Program(SpliceTime::at(1_936_310_318)),
                break_duration: Some(BreakDuration {
                    auto_return: true,
                    duration: 5_426_421,
                }),
                unique_program_id: 0,
                avail_num: 0,
                avails_expected: 0,
            }),
        })
    );
    assert_eq!(section.splice_time(), Some(1_936_310_318));
    // An avail_descriptor, kept verbatim: CUEI and provider_avail_id 0x135.
    assert_eq!(
        section.descriptors,
        [SpliceDescriptor::Unknown {
            tag: 0x00,
            data: hex("4355454900000135"),
        }]
    );
}

#[test]
fn descriptors_of_one_cue_stay_in_order() {
    let ids = |sample| {
        let section = SpliceInfoSection::decode(&hex(sample)).unwrap();
        segmentations(&section)
            .into_iter()
            .map(|(event_id, segmentation)| {
                assert_eq!(segmentation.delivery_restrictions, Some(ALL_ALLOWED));
                (event_id, segmentation.type_id, segmentation.upid.clone())
            })
            .collect::<Vec<_>>()
    };
    use SegmentationType::*;
    assert_eq!(
        ids(PLACEMENT_OPPORTUNITY_END),
        [(
            0x4800_008E,
            ProviderPlacementOpportunityEnd,
            airing_id(0x2CA0_A18A)
        )]
    );
    assert_eq!(
        ids(PROGRAM_START_END),
        [
            (0x4800_0018, ProgramEnd, airing_id(0x2CCB_C344)),
            (0x4800_0019, ProgramStart, airing_id(0x2CA4_DBA0)),
        ]
    );
    assert_eq!(
        ids(PROGRAM_OVERLAP_START),
        [(0x4800_0008, ProgramOverlapStart, airing_id(0x2CA5_6CF5))]
    );
    assert_eq!(
        ids(BLACKOUT_OVERRIDE_PROGRAM_END),
        [
            (0x4800_000A, ProgramBlackoutOverride, airing_id(0x2CA0_A1E3)),
            (0x4800_0009, ProgramEnd, airing_id(0x2CA0_A18A)),
        ]
    );
    assert_eq!(
        ids(PROGRAM_END),
        [(0x4800_0007, ProgramEnd, airing_id(0x2CA5_6C97))]
    );
    assert_eq!(
        ids(PROGRAM_START_END_PLACEMENT_END),
        [
            (
                0x4800_00AD,
                ProviderPlacementOpportunityEnd,
                airing_id(0x2CB2_D79D)
            ),
            (0x4800_0026, ProgramEnd, airing_id(0x2CB2_D79D)),
            (0x4800_0027, ProgramStart, airing_id(0x2CB2_D7B3)),
        ]
    );
}
