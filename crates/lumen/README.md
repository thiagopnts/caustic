# lumen

The media vocabulary used in caustic.

## Usage

```rust
use lumen::codec::{Aac, AacConfig};
use lumen::frame::Frame;
use lumen::stage::Stage;
use lumen::time::{Timescale, Timestamp};
use lumen::timeline::{Rebase, RebaseConfig};
use lumen::track::{TrackEvent, TrackId, TrackInfo};

fn rebase(config: AacConfig) -> Vec<TrackEvent> {
    let audio = TrackId(0x101);
    let mut timeline = Rebase::new(RebaseConfig::default());
    let mut out = Vec::new();
    timeline.push(TrackEvent::Added(TrackInfo::new::<Aac>(audio, config, Timescale::MPEG)), &mut out);
    let frame = Frame::<Aac>::new(Timestamp::new(3_240_000_000, Timescale::MPEG), bytes::Bytes::new());
    timeline.push(TrackEvent::frame(audio, frame.key()), &mut out);
    out // the frame now sits 1 s into the broadcast's timeline
}
```

- `time`: `Timestamp`s compare exactly across timescales, and `FrameRate` keeps
  NTSC rates such as 30000/1001 exact.
- `timecode`: drop-frame counting; labels it skips cannot be represented.
- `codec` and `frame`: `Frame<H264>`, `Frame<Aac>`, and the dynamic `AnyFrame`
  and `CodecParams` a multiplexed stream needs. Streams without a codec of
  their own pass through as `Opaque`.
- `meta`: timecode, captions, and opaque SEI ride inside their frame.
- `picture`: `Picture<M>` carries its memory in its type, so a GPU picture
  cannot reach a CPU stage without an explicit copy.
- `track`: `TrackEvent`, and `TrackTable`, which turns each version of a PMT or
  catalog into track additions and removals.
- `stage`: `Stage::then` fuses, and `isolate` moves heavy work to its own
  thread. `drive` accepts only `Inline` chains. Three stages work per track:
  - `map_codec` rewrites a codec's tracks in place;
  - `transcode` re-codes the tracks it takes into another codec, as a GPU
    decode and encode does;
  - `derive` extracts tracks of their own.

  `retain` keeps only the tracks it accepts, and `drop_late` sheds what
  falls behind the wall clock in live pipelines. An `Option` of a stage is a
  stage too, which passes its inputs on as they came when it is `None`: a
  step a pipeline may leave out.
- `timeline`: `Rebase` gives every track of a broadcast one continuous
  timeline across discontinuities and reconnects; a source that reconnects
  emits `TrackEvent::Discontinuity`, and the timeline splices at the next
  frame of any track, a frame after the media's latest, decoded and
  presented, so no frame of the new session overlaps one of the old. `Rebase::retime` moves times that payloads carry with
  their frames, such as SCTE-35 splice times.

## Features

All features are opt-in:

- `tracing`: metadata-only spans around rebasing, wire-form building, track
  tables, isolated workers, and driven chains.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p lumen --all-features`, or `make check` for workspace formatting,
feature tests, and Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
