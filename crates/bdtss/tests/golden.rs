//! Golden-vector test against a real transport stream.
//!
//! Checks video/audio PES sizes and timestamps from `testdata/bbb_clip.ts`, a
//! packet-aligned prefix of `BigBuckBunny_256x144-24fps.ts`. Set
//! `BDTSS_GOLDEN_TS` to validate against the full stream instead.

use bdtss::{DataKind, Demuxer, StreamType};

struct Video {
    data_len: usize,
    pts: i64,
    dts: i64,
    has_dts: bool,
}

struct Audio {
    data_len: usize,
    pts: i64,
}

fn load() -> Vec<u8> {
    let path = std::env::var_os("BDTSS_GOLDEN_TS")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("testdata/bbb_clip.ts")
        });
    std::fs::read(&path).unwrap_or_else(|error| {
        panic!("failed to read golden fixture {}: {error}", path.display())
    })
}

#[test]
fn golden_vectors() {
    let data = load();

    let expected_video = [
        Video {
            data_len: 1302,
            pts: 133500,
            dts: 126000,
            has_dts: true,
        },
        Video {
            data_len: 118,
            pts: 148500,
            dts: 129750,
            has_dts: true,
        },
        Video {
            data_len: 116,
            pts: 141000,
            dts: 133500,
            has_dts: true,
        },
        Video {
            data_len: 116,
            pts: 137250,
            dts: 0,
            has_dts: false,
        },
        Video {
            data_len: 3739,
            pts: 144750,
            dts: 141000,
            has_dts: true,
        },
        Video {
            data_len: 26077,
            pts: 163500,
            dts: 144750,
            has_dts: true,
        },
        Video {
            data_len: 26078,
            pts: 156000,
            dts: 148500,
            has_dts: true,
        },
        Video {
            data_len: 26078,
            pts: 152250,
            dts: 0,
            has_dts: false,
        },
        Video {
            data_len: 26077,
            pts: 159750,
            dts: 156000,
            has_dts: true,
        },
        Video {
            data_len: 26078,
            pts: 178500,
            dts: 159750,
            has_dts: true,
        },
    ];
    let expected_audio = [
        Audio {
            data_len: 2847,
            pts: 131580,
        },
        Audio {
            data_len: 2725,
            pts: 148860,
        },
        Audio {
            data_len: 2763,
            pts: 164220,
        },
        Audio {
            data_len: 2810,
            pts: 179580,
        },
        Audio {
            data_len: 2790,
            pts: 194940,
        },
        Audio {
            data_len: 2774,
            pts: 210300,
        },
        Audio {
            data_len: 2800,
            pts: 225660,
        },
        Audio {
            data_len: 2773,
            pts: 241020,
        },
        Audio {
            data_len: 2766,
            pts: 256380,
        },
        Audio {
            data_len: 2808,
            pts: 271740,
        },
    ];

    let (mut video_pid, mut audio_pid) = (0u16, 0u16);
    let mut pmt_seen = false;
    let mut video = Vec::new();
    let mut audio = Vec::new();
    let mut collected_all = false;

    for unit in Demuxer::new(data.as_slice()) {
        let unit = unit.expect("io error");
        match &unit.kind {
            DataKind::Pmt(pmt) if !pmt_seen => {
                pmt_seen = true;
                for es in &pmt.elementary_streams {
                    if es.stream_type == StreamType::H264 && video_pid == 0 {
                        video_pid = es.pid;
                    }
                    if es.stream_type == StreamType::AdtsAac && audio_pid == 0 {
                        audio_pid = es.pid;
                    }
                }
                assert_eq!(video_pid, 256, "video PID");
                assert_eq!(audio_pid, 257, "audio PID");
            }
            DataKind::Pes(pes) => {
                if unit.pid == video_pid && video.len() < expected_video.len() {
                    video.push(Video {
                        data_len: pes.data.len(),
                        pts: pes.pts.map_or(0, |t| t.ticks()),
                        dts: pes.dts.map_or(0, |t| t.ticks()),
                        has_dts: pes.dts.is_some(),
                    });
                } else if unit.pid == audio_pid && audio.len() < expected_audio.len() {
                    audio.push(Audio {
                        data_len: pes.data.len(),
                        pts: pes.pts.map_or(0, |t| t.ticks()),
                    });
                }
                if video.len() >= expected_video.len()
                    && audio.len() >= expected_audio.len()
                {
                    collected_all = true;
                    break;
                }
            }
            _ => {}
        }
    }

    assert!(pmt_seen, "PMT not found");

    // When the input ends before we have all 20 units (the small checked-in
    // clip), the final unit per stream was flushed at EOF and may be a truncated
    // PES. Drop it only if it is genuinely short (a complete trailing unit — one
    // followed by a later PUSI within the clip — must still be validated, not
    // silently discarded). The full-file path breaks early with all complete.
    if !collected_all {
        let video_truncated = video
            .last()
            .is_some_and(|l| l.data_len < expected_video[video.len() - 1].data_len);
        if video_truncated {
            video.pop();
        }
        let audio_truncated = audio
            .last()
            .is_some_and(|l| l.data_len < expected_audio[audio.len() - 1].data_len);
        if audio_truncated {
            audio.pop();
        }
    }

    // Validate every unit the input actually contained against the expected
    // values (the checked-in clip holds a prefix; the full file holds all 20).
    for (i, (got, want)) in video.iter().zip(&expected_video).enumerate() {
        assert_eq!(got.data_len, want.data_len, "video[{i}] data_len");
        assert_eq!(got.pts, want.pts, "video[{i}] pts");
        assert_eq!(got.has_dts, want.has_dts, "video[{i}] has_dts");
        if want.has_dts {
            assert_eq!(got.dts, want.dts, "video[{i}] dts");
        }
    }
    for (i, (got, want)) in audio.iter().zip(&expected_audio).enumerate() {
        assert_eq!(got.data_len, want.data_len, "audio[{i}] data_len");
        assert_eq!(got.pts, want.pts, "audio[{i}] pts");
    }

    // Ensure the input was substantial enough to be a meaningful check. The
    // checked-in clip yields all 10 video vectors and the first 2 audio; the
    // full file yields all 20.
    assert!(
        video.len() >= 9,
        "expected >= 9 video units, got {}",
        video.len()
    );
    assert!(
        audio.len() >= 2,
        "expected >= 2 audio units, got {}",
        audio.len()
    );
}
