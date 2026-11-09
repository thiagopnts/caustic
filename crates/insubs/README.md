# insubs

Decode CEA-608/708 closed captions from H.264 and H.265/HEVC video, and DVB
teletext subtitles, in safe Rust. Produces styled caption regions with a compact
binary codec for serialization.

## Usage

```rust
use insubs::Cea608Decoder;

let mut decoder = Cea608Decoder::new();
decoder.decode(0x14, 0x25); // CEA-608 RU2: two-row roll-up mode.
assert_eq!(decoder.decode(b'H', b'i').as_deref(), Some("Hi"));
let regions = decoder.styled_regions();
```

`nal_units` splits Annex B streams; `extract_captions` and `extract_captions_hevc`
extract caption pairs for the decoders. `teletext::TeletextDecoder` accepts DVB
PES payloads or raw teletext packets.

Run the file example with
`RUST_LOG=info cargo run -p insubs --example decode_file -- stream.h264`.

## Features

All features are opt-in:

- `serde`: serialization for public data types.
- `tracing`: metadata-only spans around extraction, decoding, and the binary codec.

Diagnostics use `log`; applications configure the logger. The example uses a
tracing subscriber, defaults to `warn`, and honors `RUST_LOG`. To debug decoding:

```sh
RUST_LOG=warn,insubs=trace cargo run -p insubs --features tracing --example decode_file -- stream.h264
```

Library spans exclude caption text and payloads. The example displays decoded
captions at `info` level.

## Development

Run `cargo test -p insubs --all-features`, or `make check` for workspace formatting,
feature tests, and Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
See also [third-party notices](THIRD_PARTY.md).
