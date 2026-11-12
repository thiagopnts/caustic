//! Decode a hex-encoded SCTE-35 `splice_info_section` and log its fields.
//!
//! ```text
//! RUST_LOG=info cargo run -p beacon --example decode -- \
//!   fc302f000000000000fffff014054800008f7feffe7369c02efe0052ccf500000000000a0008435545490000013562dba30a
//! ```

mod support;

use std::num::ParseIntError;
use std::process::ExitCode;

use beacon::{SpliceCommand, SpliceDescriptor, SpliceInfoSection};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
enum ExampleError {
    #[error("the hex input has an odd number of digits")]
    OddLength,
    #[error("invalid hex digits {digits:?}: {source}")]
    Hex {
        digits: String,
        #[source]
        source: ParseIntError,
    },
    #[error("not a splice_info_section: {0}")]
    Decode(#[from] beacon::Error),
}

fn main() -> ExitCode {
    support::init_logging();

    let Some(input) = std::env::args().nth(1) else {
        log::error!("usage: decode <hex-encoded splice_info_section>");
        return ExitCode::from(2);
    };
    match decode(&input) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn decode(input: &str) -> Result<(), ExampleError> {
    let section = SpliceInfoSection::decode(&parse_hex(input)?)?;
    log::info!(
        "splice_info_section: sap_type={} pts_adjustment={} tier={:#05x}",
        section.sap_type,
        section.pts_adjustment,
        section.tier
    );

    match &section.command {
        SpliceCommand::Null => log::info!("splice_null"),
        SpliceCommand::TimeSignal(time) => {
            log::info!("time_signal: pts_time={:?}", time.pts_time);
        }
        SpliceCommand::Insert(insert) => match &insert.splice {
            None => log::info!("splice_insert: cancels event {}", insert.event_id),
            Some(splice) => log::info!(
                "splice_insert: event={} out_of_network={} mode={:?} break_duration={:?} \
                 unique_program_id={} avail={}/{}",
                insert.event_id,
                splice.out_of_network,
                splice.mode,
                splice.break_duration,
                splice.unique_program_id,
                splice.avail_num,
                splice.avails_expected
            ),
        },
        SpliceCommand::Unknown { command_type, data } => {
            log::info!("command {command_type:#04x}: {} bytes", data.len());
        }
        other => log::info!("{other:?}"),
    }
    if let Some(time) = section.splice_time() {
        log::info!(
            "splices at {time} on the program clock ({:.3} s)",
            time as f64 / 90_000.0
        );
    }

    for descriptor in &section.descriptors {
        match descriptor {
            SpliceDescriptor::Segmentation(descriptor) => {
                match &descriptor.segmentation {
                    None => {
                        log::info!("segmentation: cancels event {}", descriptor.event_id)
                    }
                    Some(segmentation) => log::info!(
                        "segmentation: event={} type={} ({:#04x}) segment={}/{} sub_segment={:?} \
                     duration={:?} upid_type={:#04x} upid={} restrictions={:?} components={:?}",
                        descriptor.event_id,
                        segmentation.type_id,
                        segmentation.type_id.raw(),
                        segmentation.segment_num,
                        segmentation.segments_expected,
                        segmentation.sub_segment,
                        segmentation.duration,
                        segmentation.upid.upid_type,
                        to_hex(&segmentation.upid.value),
                        segmentation.delivery_restrictions,
                        segmentation.components
                    ),
                }
            }
            SpliceDescriptor::Unknown { tag, data } => {
                log::info!("descriptor {tag:#04x}: {}", to_hex(data));
            }
            other => log::info!("{other:?}"),
        }
    }
    Ok(())
}

fn parse_hex(input: &str) -> Result<Vec<u8>, ExampleError> {
    let digits: String = input
        .trim()
        .trim_start_matches("0x")
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if !digits.len().is_multiple_of(2) {
        return Err(ExampleError::OddLength);
    }
    let (pairs, _) = digits.as_bytes().as_chunks::<2>();
    pairs
        .iter()
        .map(|pair| {
            // Lossy, so a pair that splits a multibyte character fails to
            // parse instead of panicking.
            let pair = String::from_utf8_lossy(pair);
            u8::from_str_radix(&pair, 16).map_err(|source| ExampleError::Hex {
                digits: pair.into_owned(),
                source,
            })
        })
        .collect()
}

fn to_hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}
