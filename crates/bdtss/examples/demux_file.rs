//! Demux an MPEG-TS file and log a summary of its PAT, PMT, and PES units.
//!
//! ```text
//! RUST_LOG=info cargo run -p bdtss --example demux_file -- path/to/stream.ts
//! ```
//!
//! Auto-detects 188/192/204-byte framing from the file's leading bytes.

mod support;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bdtss::{DataKind, Demuxer, PacketSize, detect_packet_size};

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
enum ExampleError {
    #[error("failed to read {}: {source}", path.display())]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to demux {}: {source}", path.display())]
    Demux {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

fn main() -> ExitCode {
    support::init_logging();

    let Some(path) = std::env::args_os().nth(1) else {
        log::error!("usage: demux_file <stream.ts>");
        return ExitCode::from(2);
    };

    match demux_file(Path::new(&path)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            log::error!("{error}");
            ExitCode::FAILURE
        }
    }
}

fn demux_file(path: &Path) -> Result<(), ExampleError> {
    let data = std::fs::read(path).map_err(|source| ExampleError::Read {
        path: path.to_owned(),
        source,
    })?;
    let size =
        detect_packet_size(&data[..data.len().min(8192)]).unwrap_or(PacketSize::Ts);
    log::info!("detected framing: {size:?}, stride={}", size.stride());

    let mut pes_count: HashMap<u16, u64> = HashMap::new();
    let mut first_pts: HashMap<u16, i64> = HashMap::new();

    for unit in Demuxer::with_packet_size(data.as_slice(), size) {
        let unit = unit.map_err(|source| ExampleError::Demux {
            path: path.to_owned(),
            source,
        })?;
        match unit.kind {
            DataKind::Pat(pat) => {
                for p in &pat.programs {
                    log::info!("PAT: program={} pmt_pid={}", p.program_number, p.pmt_pid);
                }
            }
            DataKind::Pmt(pmt) => {
                log::info!(
                    "PMT: program={} pcr_pid={}",
                    pmt.program_number,
                    pmt.pcr_pid
                );
                for es in &pmt.elementary_streams {
                    log::info!(
                        "elementary stream: pid={} stream_type={:?} descriptor_bytes={}",
                        es.pid,
                        es.stream_type,
                        es.descriptors.len()
                    );
                }
            }
            DataKind::Pes(pes) => {
                *pes_count.entry(unit.pid).or_default() += 1;
                if let Some(pts) = pes.pts {
                    first_pts.entry(unit.pid).or_insert(pts.as_millis());
                }
            }
            _ => {}
        }
    }

    log::info!("PES summary");
    let mut pids: Vec<_> = pes_count.keys().copied().collect();
    pids.sort_unstable();
    for pid in pids {
        let count = pes_count[&pid];
        match first_pts.get(&pid) {
            Some(ms) => {
                log::info!("PES pid summary: pid={pid} packets={count} first_pts_ms={ms}")
            }
            None => log::info!("PES pid summary: pid={pid} packets={count}, no PTS"),
        }
    }

    Ok(())
}
