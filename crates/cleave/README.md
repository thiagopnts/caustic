# cleave

Codec parsers used in caustic.

## Usage

```rust
use bytes::Bytes;
use cleave::framing::{Chunk, Extract, H264Parser};
use lumen::meta::CaptionData;
use lumen::stage::Stage;
use lumen::timecode::Timecode;

fn frames(pes_payloads: Vec<Bytes>) {
    let mut parser = H264Parser::new().extract(Extract::TIMECODE | Extract::CAPTIONS);
    let mut frames = Vec::new();
    for payload in pes_payloads {
        parser.push(Chunk::new(payload), &mut frames);
    }
    parser.flush(&mut frames);
    for frame in &frames {
        let _key = frame.is_key(); // IDR, or I slice with a recovery point
        let _config = &frame.config; // avcC and picture size when they change
        let _timecode = frame.meta.get::<Timecode>(); // from pic_timing SEI
        let _captions = frame.meta.get::<CaptionData>(); // A/53 cc_data
    }
}
```

- With the `lumen` feature, `H264Parser`, `H265Parser`, `Av1Parser`, and
  `AdtsParser` turn elementary-stream chunks, such as PES payloads, into
  typed frames, flagged as keyframes and carrying their configuration.
- A chunk's timestamps go to the first frame that begins in it. Other frames
  are placed on the exact frame-rate grid (1501.5 ticks apart at 59.94 fps)
  or by sample count, counted from the last stamped frame, so rounding never
  accumulates.
- Timecode from H.264 `pic_timing` SEI, H.265 `time_code` SEI, and AV1
  timecode metadata, plus A/53 captions from SEI or AV1 ITU-T T.35 metadata,
  become frame metadata on request. The bitstream keeps them.
- Payloads are zero-copy slices of the input. Only a unit that spans chunks
  is copied, once.
- `av1::from_start_codes` and `av1::to_start_codes` convert between the
  low-overhead format and the start code format of AV1's MPEG-2 TS
  carriage, and `aac::AdtsHeader::from_audio_specific_config` builds the
  ADTS header that carries raw AAC frames back into TS.
- `config` builds avcC, hvcC, and av1C records, and
  `config::avc_parameter_sets` and `config::hevc_parameter_sets` read a
  record's parameter sets back.
- The SPS parsers give the reorder depth a stream declares, H.264's VUI
  `max_num_reorder_frames` and H.265's `sps_max_num_reorder_pics`, which
  decode times can be rebuilt from when a container carries presentation
  times only.

## Features

All features are opt-in:

- `lumen`: the `framing` stages.
- `tracing`: metadata-only spans around parameter-set parsing and the
  framing parsers.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p cleave --all-features`, or `make check` for workspace
formatting, feature tests, and Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
