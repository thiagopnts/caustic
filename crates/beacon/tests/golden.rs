//! Byte-exact golden vectors from the test suite of a Go SCTE-35 library.
//! Each scenario encodes to its reference bytes, and the reference bytes
//! decode back to the scenario.

mod common;

use beacon::{
    BreakDuration, Segmentation, SegmentationDescriptor, SegmentationType, Splice,
    SpliceCommand, SpliceDescriptor, SpliceInfoSection, SpliceInsert, SpliceMode,
    SpliceTime,
};
use common::{hex, to_hex};

/// A `time_signal` at 10 s with one segmentation descriptor.
fn time_signal(
    event_id: u32,
    type_id: SegmentationType,
    duration: Option<u64>,
    segment_num: u8,
    segments_expected: u8,
) -> SpliceInfoSection {
    SpliceInfoSection {
        command: SpliceCommand::TimeSignal(SpliceTime::at(900_000)),
        descriptors: vec![SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id,
            segmentation: Some(Segmentation {
                type_id,
                segment_num,
                segments_expected,
                duration,
                ..Default::default()
            }),
        })],
        ..Default::default()
    }
}

/// An immediate `splice_insert` with one segmentation descriptor. The
/// reference encoder writes immediate splices in component mode with no
/// components.
fn insert(
    event_id: u32,
    out_of_network: bool,
    break_duration: Option<BreakDuration>,
    type_id: SegmentationType,
) -> SpliceInfoSection {
    SpliceInfoSection {
        command: SpliceCommand::Insert(SpliceInsert {
            event_id,
            splice: Some(Splice {
                out_of_network,
                mode: SpliceMode::ComponentsImmediate(Vec::new()),
                break_duration,
                unique_program_id: 1,
                avail_num: 1,
                avails_expected: 1,
            }),
        }),
        descriptors: vec![SpliceDescriptor::Segmentation(SegmentationDescriptor {
            event_id,
            segmentation: Some(Segmentation {
                type_id,
                segment_num: 1,
                segments_expected: 1,
                ..Default::default()
            }),
        })],
        ..Default::default()
    }
}

fn scenarios() -> Vec<(&'static str, &'static str, SpliceInfoSection)> {
    use SegmentationType::*;
    vec![
        (
            "ProviderAdStart",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000017fbf0000300101ee197d02",
            time_signal(1, ProviderAdStart, None, 1, 1),
        ),
        (
            "DistributorAdStart",
            "fc302c00000000000000fff00506fe000dbba00016021443554549000000027fff00002932e000003201031233f909",
            time_signal(2, DistributorAdStart, Some(30 * 90_000), 1, 3),
        ),
        (
            "DistributorAdEnd",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000037fbf000033010352b10a71",
            time_signal(3, DistributorAdEnd, None, 1, 3),
        ),
        (
            "ProviderAdEnd",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000047fbf0000310101de2663d0",
            time_signal(4, ProviderAdEnd, None, 1, 1),
        ),
        (
            "SpliceInsertOut",
            "fc303200000000000000fff01005000000057fbf00fe007b98a0000101010011020f43554549000000057fbf00002201017f1add87",
            insert(
                5,
                true,
                Some(BreakDuration {
                    auto_return: true,
                    duration: 90 * 90_000,
                }),
                BreakStart,
            ),
        ),
        (
            "SpliceInsertIn",
            "fc302d00000000000000fff00b05000000067f1f00000101010011020f43554549000000067fbf0000230101c2262974",
            insert(6, false, None, BreakEnd),
        ),
        (
            "ProgramStart",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000077fbf0000100000ded1e682",
            time_signal(7, ProgramStart, None, 0, 0),
        ),
        (
            "ContentID",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000087fbf000001000090ab548a",
            time_signal(8, ContentIdentification, None, 0, 0),
        ),
        (
            "ChapterStart",
            "fc302c00000000000000fff00506fe000dbba00016021443554549000000097fff00019bfcc00000200105bb3c1919",
            time_signal(9, ChapterStart, Some(300 * 90_000), 1, 5),
        ),
        (
            "ChapterEnd",
            "fc302700000000000000fff00506fe000dbba00011020f435545490000000a7fbf0000210105d921d749",
            time_signal(10, ChapterEnd, None, 1, 5),
        ),
        (
            "NetworkStart",
            "fc302700000000000000fff00506fe000dbba00011020f435545490000000b7fbf0000500000163074e3",
            time_signal(11, NetworkStart, None, 0, 0),
        ),
        (
            "ProgramEnd",
            "fc302700000000000000fff00506fe000dbba00011020f435545490000000c7fbf0000110000e767f265",
            time_signal(12, ProgramEnd, None, 0, 0),
        ),
        (
            "UnscheduledEventStart",
            "fc302700000000000000fff00506fe000dbba00011020f435545490000000d7fbf0000400000d6bf6b98",
            time_signal(13, UnscheduledEventStart, None, 0, 0),
        ),
        (
            "UnscheduledEventEnd",
            "fc302700000000000000fff00506fe000dbba00011020f435545490000000e7fbf00004100003b85a241",
            time_signal(14, UnscheduledEventEnd, None, 0, 0),
        ),
        (
            "ProviderPOStart",
            "fc302c00000000000000fff00506fe000dbba000160214435545490000000f7fff00005265c0000034010288c9acbd",
            time_signal(
                15,
                ProviderPlacementOpportunityStart,
                Some(60 * 90_000),
                1,
                2,
            ),
        ),
        (
            "ProviderPOEnd",
            "fc302700000000000000fff00506fe000dbba00011020f43554549000000107fbf000035010213993e41",
            time_signal(16, ProviderPlacementOpportunityEnd, None, 1, 2),
        ),
    ]
}

#[test]
fn scenarios_encode_to_the_golden_bytes() {
    for (name, want, section) in scenarios() {
        let got = section.encode().unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(to_hex(&got), want, "{name}");
    }
}

#[test]
fn golden_bytes_decode_to_the_scenarios() {
    for (name, golden, section) in scenarios() {
        let decoded = SpliceInfoSection::decode(&hex(golden))
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(decoded, section, "{name}");
    }
}
