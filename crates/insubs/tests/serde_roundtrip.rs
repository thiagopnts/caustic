//! Smoke test for the optional `serde` feature: the public data types should
//! round-trip through JSON. Only compiled when the feature is enabled.
#![cfg(feature = "serde")]

use insubs::{
    CaptionFrame, CaptionRegion, CaptionRow, CaptionSpan, Color, EdgeType, PenSize,
    smallvec,
};

#[test]
fn caption_frame_roundtrips_through_json() {
    let frame = CaptionFrame {
        pts: 12_345,
        channel: 1,
        regions: vec![CaptionRegion {
            rows: vec![CaptionRow {
                row: 0,
                spans: smallvec![CaptionSpan {
                    text: "Café ♪".into(),
                    fg: Color::YELLOW,
                    pen_size: PenSize::Large,
                    edge_type: EdgeType::Uniform,
                    italic: true,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        }],
        ..Default::default()
    };

    let json = serde_json::to_string(&frame).expect("serialize");
    let back: CaptionFrame = serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, frame);

    // Enums serialize by name, which is stable and human-readable.
    assert!(json.contains("\"pen_size\":\"Large\""));
    assert!(json.contains("\"edge_type\":\"Uniform\""));
}
