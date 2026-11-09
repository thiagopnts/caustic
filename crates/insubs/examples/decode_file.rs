//! Decode captions from an H.264 or H.265 Annex B bitstream file.
//!
//! ```text
//! RUST_LOG=info cargo run -p insubs --example decode_file -- path/to/stream.h264
//! ```
//!
//! The codec is chosen from the file extension (`.h265`/`.hevc` → HEVC,
//! otherwise H.264). Decoded caption text is logged at INFO.

mod support;

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use insubs::{
    CaptionData, Cea608Decoder, Cea708Decoder, extract_captions, extract_captions_hevc,
    is_h264_sei, is_hevc_sei, nal_units,
};

#[derive(Debug, thiserror::Error)]
#[error("failed to read {}: {source}", path.display())]
struct InputError {
    path: PathBuf,
    #[source]
    source: std::io::Error,
}

fn main() -> ExitCode {
    support::init_logging();

    let Some(path) = std::env::args_os().nth(1) else {
        log::error!("usage: decode_file <stream.h264|stream.h265>");
        return ExitCode::from(2);
    };

    match decode_file(Path::new(&path)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn decode_file(path: &Path) -> Result<(), InputError> {
    let data = std::fs::read(path).map_err(|source| InputError {
        path: path.to_owned(),
        source,
    })?;
    let hevc = matches!(
        path.extension().and_then(|ext| ext.to_str()),
        Some("h265" | "hevc")
    );
    log::info!(
        "decoding caption stream: path={} hevc={hevc} bytes={}",
        path.display(),
        data.len()
    );

    let mut dec608 = Cea608Decoder::new();
    let mut dec708 = Cea708Decoder::new();

    for nal in nal_units(&data) {
        if nal.is_empty() {
            continue;
        }
        let cd: Option<CaptionData> = if hevc {
            if nal.len() < 2 || !is_hevc_sei(nal[0]) {
                continue;
            }
            extract_captions_hevc(nal)
        } else {
            if !is_h264_sei(nal[0]) {
                continue;
            }
            extract_captions(nal)
        };
        let Some(cd) = cd else { continue };

        for pair in &cd.cc608_pairs {
            if let Some(text) = dec608.decode(pair.data[0], pair.data[1]) {
                log::info!("CEA-608 caption: channel={} text={text:?}", pair.channel);
            }
        }
        for pair in &cd.dtvcc {
            if let Some(text) = dec708.add_pair(*pair) {
                log::info!("CEA-708 caption: text={text:?}");
            }
        }
    }

    Ok(())
}
