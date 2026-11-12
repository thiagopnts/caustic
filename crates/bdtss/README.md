# bdtss

A safe Rust MPEG-TS demuxer with PAT/PMT discovery, PES reassembly, private
sections such as SCTE-35 cues, and PTS/DTS extraction. Supports 188-byte TS,
192-byte M2TS, and 204-byte DVB framing.

## Usage

`PushDemuxer`: push chunks as they arrive, from a
socket or a file, and units come out of a callback.

```rust
use bdtss::{Bytes, DataKind, PushDemuxer};

fn demux(chunks: impl IntoIterator<Item = Bytes>) {
    let mut demuxer = PushDemuxer::new();
    let mut on_unit = |unit: bdtss::DemuxerData| match unit.kind {
        DataKind::Pes(pes) => log::debug!("PID {}: {} PES bytes", unit.pid, pes.data.len()),
        DataKind::Section(cue) => log::debug!("PID {}: a {}-byte section", unit.pid, cue.len()),
        _ => {}
    };
    for chunk in chunks {
        demuxer.push(chunk, &mut on_unit); // any size, any alignment
    }
    demuxer.flush(&mut on_unit);
}
```

`Demuxer` wraps it as an iterator over any `Read`:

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

- Packets are zero-copy slices of the input, so a unit that fits in one
  packet is never copied, and one that spans packets is joined once.
- After garbage or lost bytes, the demuxer finds the packet boundaries
  again. A PES whose continuity counters skip still comes out, marked
  `corrupt`, and one whose packet set the `discontinuity_indicator` is
  marked `discontinuity`.
- A PES that declares its length comes out as soon as its bytes arrive;
  others, such as video, when the next one on their PID starts. When a PMT
  version drops a PID, or changes its stream type, the PID's last PES comes
  out before the PMT.
- `reset` forgets the packet state, as a reconnect requires, and keeps what
  the tables declared.

With the `lumen` feature, `framing::TsDemux` turns transport stream bytes
into the track events of one program, with cleave's parsers per stream:

```rust,ignore
let mut demux = TsDemux::new().extract(Extract::TIMECODE | Extract::CAPTIONS);
demux.push(bytes, &mut events); // TrackEvent: Added, Removed, Frame, Discontinuity
demux.reconnect();               // before a new session's bytes
```

The PMT is authoritative: each version goes through a `TrackTable`, so
streams join as soon as a version declares them and leave as soon as one
drops them. H.264, H.265, AV1 (in AOM's TS carriage), AAC, and SCTE-35 are
parsed; anything else passes through as `Opaque`, with its stream type and
descriptors.

Run the file example with `RUST_LOG=info cargo run -p bdtss --example demux_file -- stream.ts`.

## Features

All features are opt-in:

- `lumen`: the `framing` module, from TS bytes to lumen track events.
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
