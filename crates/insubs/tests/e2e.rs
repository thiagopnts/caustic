//! End-to-end tests that decode the real H.264/H.265 bitstream fixtures in
//! `testdata/` and check the decoded text, structure, and styling against
//! known-good expectations. Every case runs for both codecs, and any produced
//! regions are round-tripped through the binary codec.

use insubs::{
    CaptionFrame, CaptionRegion, Cea608Decoder, Cea708Decoder, Color, EdgeType, FontTag,
    Justification, Opacity, PenSize, extract_captions, extract_captions_hevc,
    is_h264_sei, is_hevc_sei, nal_units,
};

fn fixture_path(codec: &str, name: &str) -> String {
    format!(
        "{}/testdata/{}_{}.{}",
        env!("CARGO_MANIFEST_DIR"),
        codec,
        name,
        codec
    )
}

fn decode_608(name: &str, codec: &str) -> (Cea608Decoder, Vec<String>) {
    let data = std::fs::read(fixture_path(codec, name)).expect("read fixture");
    let mut dec = Cea608Decoder::new();
    let mut texts = Vec::new();
    for nal in nal_units(&data) {
        if nal.is_empty() {
            continue;
        }
        let cd = if codec == "h264" {
            if !is_h264_sei(nal[0]) {
                continue;
            }
            extract_captions(nal)
        } else {
            if nal.len() < 2 || !is_hevc_sei(nal[0]) {
                continue;
            }
            extract_captions_hevc(nal)
        };
        let Some(cd) = cd else { continue };
        for pair in &cd.cc608_pairs {
            if let Some(text) = dec.decode(pair.data[0], pair.data[1]) {
                texts.push(text);
            }
        }
    }
    (dec, texts)
}

fn decode_708(name: &str, codec: &str) -> (Cea708Decoder, Vec<String>) {
    let data = std::fs::read(fixture_path(codec, name)).expect("read fixture");
    let mut dec = Cea708Decoder::new();
    let mut texts = Vec::new();
    for nal in nal_units(&data) {
        if nal.is_empty() {
            continue;
        }
        let cd = if codec == "h264" {
            if !is_h264_sei(nal[0]) {
                continue;
            }
            extract_captions(nal)
        } else {
            if nal.len() < 2 || !is_hevc_sei(nal[0]) {
                continue;
            }
            extract_captions_hevc(nal)
        };
        let Some(cd) = cd else { continue };
        for pair in &cd.dtvcc {
            if let Some(text) = dec.add_pair(*pair) {
                texts.push(text);
            }
        }
    }
    (dec, texts)
}

fn last_text(texts: &[String]) -> &str {
    texts.last().map(String::as_str).unwrap_or("")
}

fn count_rows(regions: &[CaptionRegion]) -> usize {
    regions.iter().map(|r| r.rows.len()).sum()
}

fn region_text(regions: &[CaptionRegion]) -> String {
    let mut lines = Vec::new();
    for r in regions {
        for row in &r.rows {
            lines.push(
                row.spans
                    .iter()
                    .map(|s| s.text.as_str())
                    .collect::<String>(),
            );
        }
    }
    lines.join("\n")
}

/// Serializes the regions, reads them back, and checks the plain text survives.
fn round_trip(regions: &[CaptionRegion]) {
    let frame = CaptionFrame {
        channel: 1,
        regions: regions.to_vec(),
        ..Default::default()
    };
    let decoded =
        CaptionFrame::deserialize(&frame.serialize()).expect("round-trip deserialize");
    assert_eq!(
        decoded.plain_text(),
        region_text(regions),
        "round-trip text"
    );
}

/// A 608 expectation. `check` runs additional structural/style assertions.
struct E2e608 {
    name: &'static str,
    want_text: &'static str,
    want_rows: usize,
    check: Option<fn(&[CaptionRegion])>,
}

/// A 708 expectation.
struct E2e708 {
    name: &'static str,
    want_text: &'static str,
    want_rows: usize,
    check: Option<fn(&[CaptionRegion])>,
}

fn cases_608() -> Vec<E2e608> {
    vec![
        E2e608 {
            name: "608_rollup2",
            want_text: "L1\nL2",
            want_rows: 2,
            check: None,
        },
        E2e608 {
            name: "608_rollup3",
            want_text: "AA\nBB\nCC",
            want_rows: 3,
            check: None,
        },
        E2e608 {
            name: "608_rollup4",
            want_text: "R1\nR2\nR3\nR4",
            want_rows: 4,
            check: None,
        },
        E2e608 {
            name: "608_popon",
            want_text: "Top\nBot",
            want_rows: 2,
            check: None,
        },
        E2e608 {
            name: "608_painton",
            want_text: "Two",
            want_rows: 1,
            check: Some(|regions| assert!(region_text(regions).contains("Two"))),
        },
        E2e608 {
            name: "608_mode_switch",
            want_text: "Nw",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_special_chars",
            want_text: "\u{00ae}\u{00b0}\u{00bd}\u{00bf}\u{2122}\u{00a2}\u{00a3}\u{266a}\u{00e0} \u{00e8}\u{00e2}\u{00ea}\u{00ee}\u{00f4}\u{00fb}",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_extended_spanish",
            want_text: "\u{00c1}\u{00c9}\u{00d3}\u{00da}\u{00dc}\u{00fc}\u{2018}\u{00a1}*\u{2019}\u{2014}\u{00a9}\u{2120}\u{2022}\u{201c}\u{201d}\u{00c0}\u{00c2}\u{00c7}\u{00c8}\u{00ca}\u{00cb}\u{00eb}\u{00ce}\u{00cf}\u{00ef}\u{00d4}\u{00d9}\u{00f9}\u{00db}\u{00ab}\u{00bb}",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_extended_portuguese",
            want_text: "\u{00c3}\u{00e3}\u{00cd}\u{00cc}\u{00ec}\u{00d2}\u{00f2}\u{00d5}\u{00f5}{}\\^_|~\u{00c4}\u{00e4}\u{00d6}\u{00f6}\u{00df}\u{00a5}\u{00a4}\u{2502}\u{00c5}\u{00e5}\u{00d8}\u{00f8}\u{250c}\u{2510}\u{2514}\u{2518}",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_g0_overrides",
            want_text: "\u{2019}\u{00e1}\u{00e9}\u{00ed}\u{00f3}\u{00fa}\u{00e7}\u{00f7}\u{00d1}\u{00f1}\u{2588}",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_backspace",
            want_text: "ABX",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_tab_offsets",
            want_text: "A B  C   D",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_erase_displayed",
            want_text: "",
            want_rows: 0,
            check: None,
        },
        E2e608 {
            name: "608_erase_nondisplayed",
            want_text: "",
            want_rows: 0,
            check: None,
        },
        E2e608 {
            name: "608_pac_colors",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let want = [
                    Color::WHITE,
                    Color::GREEN,
                    Color::BLUE,
                    Color::CYAN,
                    Color::RED,
                    Color::YELLOW,
                    Color::MAGENTA,
                ];
                assert!(count_rows(regions) >= want.len());
                let mut idx = 0;
                for r in regions {
                    for row in &r.rows {
                        if idx >= want.len() {
                            break;
                        }
                        if row.spans.is_empty() {
                            continue;
                        }
                        assert_eq!(row.spans[0].fg, want[idx], "row {idx} color");
                        idx += 1;
                    }
                }
            }),
        },
        E2e608 {
            name: "608_pac_indent",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let text = region_text(regions);
                assert!(text.contains("I4"), "indent-4 not found: {text:?}");
                assert!(text.contains("IC"), "indent-12 not found: {text:?}");
            }),
        },
        E2e608 {
            name: "608_pac_underline",
            want_text: "UL",
            want_rows: 0,
            check: Some(|regions| assert!(regions[0].rows[0].spans[0].underline)),
        },
        E2e608 {
            name: "608_pac_italic",
            want_text: "IT",
            want_rows: 0,
            check: Some(|regions| assert!(regions[0].rows[0].spans[0].italic)),
        },
        E2e608 {
            name: "608_midrow_colors",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let spans = &regions[0].rows[0].spans;
                assert!(spans.len() >= 2, "expected multiple spans");
                let colors: std::collections::HashSet<_> =
                    spans.iter().map(|s| s.fg).collect();
                assert!(
                    colors.len() >= 3,
                    "expected distinct colors, got {}",
                    colors.len()
                );
            }),
        },
        E2e608 {
            name: "608_midrow_italic_underline",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let spans = &regions[0].rows[0].spans;
                assert!(spans.iter().any(|s| s.italic), "expected an italic span");
                assert!(
                    spans.iter().any(|s| s.underline),
                    "expected an underline span"
                );
            }),
        },
        E2e608 {
            name: "608_background_colors",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let spans = &regions[0].rows[0].spans;
                let bgs: std::collections::HashSet<_> =
                    spans.iter().map(|s| s.bg).collect();
                assert!(
                    bgs.len() >= 4,
                    "expected distinct bg colors, got {}",
                    bgs.len()
                );
            }),
        },
        E2e608 {
            name: "608_flash",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let spans = &regions[0].rows[0].spans;
                assert!(spans.iter().any(|s| s.flash), "expected a flash span");
                assert!(spans.iter().any(|s| !s.flash), "expected a non-flash span");
            }),
        },
        E2e608 {
            name: "608_pac_row_positioning",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(count_rows(regions) >= 3);
                let text = region_text(regions);
                assert!(
                    text.contains("R0") && text.contains("R3") && text.contains("R7")
                );
            }),
        },
        E2e608 {
            name: "608_rollup_pac_relocate",
            want_text: "MV",
            want_rows: 1,
            check: None,
        },
        E2e608 {
            name: "608_column_overflow",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(region_text(regions).chars().count() <= 32);
            }),
        },
        E2e608 {
            name: "608_delete_to_end",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let text = region_text(regions);
                assert!(
                    !text.contains('E') && !text.contains('F'),
                    "DER kept chars: {text:?}"
                );
                assert!(text.contains('A'), "DER dropped preserved chars: {text:?}");
            }),
        },
    ]
}

fn cases_708() -> Vec<E2e708> {
    vec![
        E2e708 {
            name: "708_g0_music_note",
            want_text: "\u{266a}",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_g1_latin1",
            want_text: "\u{00c0}\u{00c9}\u{00d1}\u{00e9}\u{00fc}",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_g2_full",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let text = region_text(regions);
                assert!(text.contains('\u{2026}'), "missing ellipsis");
                assert!(text.contains('\u{215b}'), "missing 1/8 fraction");
                assert!(text.contains('\u{250c}'), "missing box-drawing");
                assert!(text.chars().count() >= 20, "expected 20+ G2 chars");
            }),
        },
        E2e708 {
            name: "708_g3_icon",
            want_text: "\u{1F4AC}",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_p16",
            want_text: "A",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_multiwindow",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(
                    regions.len() >= 2,
                    "expected 2 regions, got {}",
                    regions.len()
                );
                let text = region_text(regions);
                assert!(text.contains("W0") && text.contains("W1"));
            }),
        },
        E2e708 {
            name: "708_hide_show",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| assert!(region_text(regions).contains('!'))),
        },
        E2e708 {
            name: "708_toggle",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| assert!(regions.is_empty(), "window should be hidden")),
        },
        E2e708 {
            name: "708_delete_window",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(regions.is_empty(), "window should be deleted")
            }),
        },
        E2e708 {
            name: "708_clear_window",
            want_text: "Nw",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_reset",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(regions.is_empty(), "all windows should be reset")
            }),
        },
        E2e708 {
            name: "708_spa_full",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let s = &regions[0].rows[0].spans[0];
                assert!(s.italic, "expected italic from SPA");
                assert!(s.underline, "expected underline from SPA");
                assert_eq!(s.pen_size, PenSize::Large);
                assert_eq!(s.font, FontTag::MonoSans);
                assert_eq!(s.edge_type, EdgeType::Depressed);
            }),
        },
        E2e708 {
            name: "708_spc_full",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let s = &regions[0].rows[0].spans[0];
                assert_eq!(s.fg, Color::RED);
                assert_eq!(s.fg_opacity, Opacity::Solid);
                assert_eq!(s.edge_color, Color::WHITE);
            }),
        },
        E2e708 {
            name: "708_swa_full",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                let r = &regions[0];
                assert_eq!(r.justify, Justification::Center);
                assert!(r.word_wrap);
                assert_eq!(r.fill_color, Color::RED);
                assert_eq!(r.fill_opacity, Opacity::Translucent);
            }),
        },
        E2e708 {
            name: "708_predefined_pen_styles",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(regions.len() >= 7, "expected 7 regions");
                let want = [
                    FontTag::Default,
                    FontTag::MonoSerif,
                    FontTag::PropSerif,
                    FontTag::MonoSans,
                    FontTag::PropSans,
                    FontTag::MonoSans,
                    FontTag::PropSans,
                ];
                for (i, w) in want.iter().enumerate() {
                    assert_eq!(
                        regions[i].rows[0].spans[0].font,
                        *w,
                        "pen style {}",
                        i + 1
                    );
                }
            }),
        },
        E2e708 {
            name: "708_predefined_window_styles",
            want_text: "",
            want_rows: 0,
            check: Some(|regions| {
                assert!(regions.len() >= 7, "expected 7 regions");
                assert_eq!(regions[0].justify, Justification::Left);
                assert_eq!(regions[1].justify, Justification::Center);
                assert!(regions[2].word_wrap);
            }),
        },
        E2e708 {
            name: "708_backspace",
            want_text: "ABX",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_carriage_return",
            want_text: "L1\nL2\nL3",
            want_rows: 3,
            check: None,
        },
        E2e708 {
            name: "708_formfeed",
            want_text: "New",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_hcr",
            want_text: "New",
            want_rows: 0,
            check: None,
        },
        E2e708 {
            name: "708_etx",
            want_text: "AB",
            want_rows: 0,
            check: None,
        },
    ]
}

#[test]
fn e2e_608_comprehensive() {
    for tc in cases_608() {
        for codec in ["h264", "h265"] {
            let (dec, texts) = decode_608(tc.name, codec);
            let regions = dec.styled_regions();

            if !tc.want_text.is_empty() {
                assert_eq!(last_text(&texts), tc.want_text, "{}/{codec} text", tc.name);
            }
            if tc.want_rows > 0 {
                assert_eq!(
                    count_rows(&regions),
                    tc.want_rows,
                    "{}/{codec} rows",
                    tc.name
                );
            }
            if let Some(check) = tc.check {
                check(&regions);
            }
            if !regions.is_empty() {
                round_trip(&regions);
            }
        }
    }
}

#[test]
fn e2e_708_comprehensive() {
    for tc in cases_708() {
        for codec in ["h264", "h265"] {
            let (dec, texts) = decode_708(tc.name, codec);
            let regions = dec.styled_regions();

            if !tc.want_text.is_empty() {
                assert_eq!(last_text(&texts), tc.want_text, "{}/{codec} text", tc.name);
            }
            if tc.want_rows > 0 {
                assert_eq!(
                    count_rows(&regions),
                    tc.want_rows,
                    "{}/{codec} rows",
                    tc.name
                );
            }
            if let Some(check) = tc.check {
                check(&regions);
            }
            if !regions.is_empty() {
                round_trip(&regions);
            }
        }
    }
}

#[test]
fn e2e_real_bitstream_h264() {
    let (_, texts) = decode_608("caption_sei", "h264");
    assert_eq!(last_text(&texts), "Hello!");
}

#[test]
fn e2e_real_bitstream_h265() {
    let (_, texts) = decode_608("caption_sei", "h265");
    assert_eq!(last_text(&texts), "World!");
}
