# bdtss

A safe Rust MPEG-TS demuxer with PAT/PMT discovery, PES reassembly, private
sections such as SCTE-35 cues, and PTS/DTS extraction. Supports 188-byte TS,
192-byte M2TS, and 204-byte DVB framing. It writes transport streams too:
tables, PES packets, and the PCR, with a mux over lumen track events.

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

Writing goes the other way: `Pat::to_section` and `Pmt::to_section` encode
tables, and a `Packetizer` cuts sections and PES packets into packets, with
a continuity counter per PID and adaptation fields for the PCR, random
access points, and stuffing.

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

`framing::TsMux` is the stage back, from the track events of one program,
in decode order, to TS bytes:

```rust,ignore
let mut remux = TsDemux::new().then(TsMux::new()); // a remux, frame for frame
remux.push(bytes, &mut chunks);                     // whole packets per event
```

- Tracks keep their PIDs: a TS source's, or the first free ones from
  `0x100`. Track changes produce a new PMT version before the next frame,
  and the PAT and PMT repeat every 100 ms of media time. A declared track
  is listed before its configuration is known, so a remux lists what the
  source PMT did, silent PIDs included.
- H.264 and H.265 access units get start codes and, when they lack one, an
  access unit delimiter; keyframes without parameter sets get the ones
  their configuration record lists. AV1 follows AOM's carriage, AAC gets ADTS headers
  from its configuration, SCTE-35 sections go out as they are, with `CUEI`
  registered for the program, and opaque streams keep their stream type
  and descriptors.
- The PCR rides on the first video track, or the first audio track, and
  moves in a new PMT version when that track leaves. It runs 700 ms behind
  the latest decode time (`pcr_delay`), every 40 ms of media time, in
  packets of its own when its track is silent, and never goes back, late
  frames included, but across a jump in the input's time base, which it
  marks with a `discontinuity_indicator`.

With the `waveguide` feature, `waveguide::Paced` wraps any input of the
waveguide runtime and releases its transport stream at the pace of its
PCRs, so a recording plays out as the live feed it came from:

```rust,ignore
runtime.read("files/cam1", Paced::new(FileInput::new("cam1.ts")), demux, &hub);
```

- Each PCR falls due as long after the first as the clock between them
  says, and the bytes from one PCR up to the next wait for it. Chunks are
  cut at PCR packets, never copied.
- The pace follows the first PID that carries PCRs, and another once that
  one stops.
- A PCR flagged as a discontinuity, or one more than a second off the last,
  starts a new timeline where the last left off, and the 33-bit wrap
  passes unnoticed.
- A stream that falls more than a second behind, behind a slow lossless
  output say, takes the clock up from there rather than rushing.
- A stream without PCRs goes as fast as it is read. The clock is Tokio's,
  so tests on its paused clock play out at once, in order.

Run the file example with `RUST_LOG=info cargo run -p bdtss --example demux_file -- stream.ts`.

## Features

All features are opt-in:

- `lumen`: the `framing` module, from TS bytes to lumen track events and
  back.
- `serde`: serialization for public data types.
- `tracing`: metadata-only spans around parsing and reassembly hot paths.
- `waveguide`: `waveguide::Paced`, TS inputs of the waveguide runtime
  released at the pace of their PCRs. Implies `lumen`.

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
