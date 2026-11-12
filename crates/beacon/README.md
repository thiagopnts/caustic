# beacon

SCTE-35 cues used in caustic.

## Usage

```rust
use beacon::{SegmentationDescriptor, SpliceDescriptor, SpliceInfoSection};

fn inspect(section: &[u8]) -> Result<(), beacon::Error> {
    let cue = SpliceInfoSection::decode(section)?;
    let _when = cue.splice_time(); // pts_time plus pts_adjustment, mod 2^33
    for descriptor in &cue.descriptors {
        if let SpliceDescriptor::Segmentation(SegmentationDescriptor {
            segmentation: Some(segmentation),
            ..
        }) = descriptor
        {
            let _what = segmentation.type_id; // Provider Advertisement Start, ...
            let _id = &segmentation.upid; // the content identifier, raw
        }
    }
    Ok(())
}

fn shift(section: &mut [u8], ticks: i64) -> Result<(), beacon::Error> {
    beacon::retime(section, ticks) // pts_adjustment += ticks, and a new CRC
}
```

- `splice_null`, `splice_insert`, `time_signal`, and the
  `segmentation_descriptor` are modelled field for field: scheduled and
  component splices, cancellations, UPIDs, delivery restrictions, and
  sub-segments. Other commands and descriptors are kept verbatim, so
  decoding and re-encoding a section loses nothing.
- Decoding checks the section length and CRC and never panics. Encoding
  returns an error for a value that does not fit its field.
- `retime` moves a section's splice times in place, as shifting a stream's
  timestamps requires. It changes only `pts_adjustment` and the CRC, so it
  works on encrypted sections too.
- With the `lumen` feature, `framing::retime` is the SCTE-35 hook for
  lumen's rebase stage, `Rebase::new(config).retime::<Scte35>(beacon::framing::retime)`,
  and `framing::splice_time` places a cue's splice on its frame's timeline.

## Features

All features are opt-in:

- `lumen`: the `framing` module.
- `serde`: `Serialize` and `Deserialize` for the data types.
- `tracing`: metadata-only spans around decoding, encoding, and retiming.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p beacon --all-features`, or `make check` for workspace
formatting, feature tests, and Clippy. To decode a section from the command
line:

```text
RUST_LOG=info cargo run -p beacon --example decode -- fc302f000000000000fffff014054800008f7feffe7369c02efe0052ccf500000000000a0008435545490000013562dba30a
```

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
