# bdtss

A safe Rust MPEG-TS demuxer with PAT/PMT discovery, PES reassembly, and PTS/DTS
extraction. Supports 188-byte TS, 192-byte M2TS, and 204-byte DVB framing.

## Usage

```rust
use bdtss::{DataKind, Demuxer};

fn demux() -> std::io::Result<()> {
    let file = std::fs::File::open("stream.ts")?;
    for unit in Demuxer::new(file) {
        let unit = unit?;
        if let DataKind::Pes(pes) = unit.kind {
            log::debug!("PID {}: {} PES bytes", unit.pid, pes.data.len());
        }
    }
    Ok(())
}
```

Run the file example with `RUST_LOG=info cargo run -p bdtss --example demux_file -- stream.ts`.

## Features

All features are opt-in:

- `serde`: serialization for public data types.
- `tracing`: metadata-only spans around parsing and reassembly hot paths.

Diagnostics use `log`; applications configure the logger. The example uses a
tracing subscriber, defaults to `warn`, and honors `RUST_LOG`. To debug parsing:

```sh
RUST_LOG=warn,bdtss=trace cargo run -p bdtss --features tracing --example demux_file -- stream.ts
```

## Development

Run `cargo test -p bdtss --all-features`, or `make check` for workspace formatting,
feature tests, and Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
The bundled video fixture has separate [attribution and license](testdata/NOTICE).
