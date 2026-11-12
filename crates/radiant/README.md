# radiant

Typed fan-out used in caustic.

## Usage

```rust
use lumen::codec::{Aac, H264};
use lumen::stage::Emit;
use lumen::track::TrackEvent;
use radiant::{BroadcastWriter, Config, Lag, TrackError, TrackReader, broadcast};

fn fan_out(events: Vec<TrackEvent>) -> Result<(BroadcastWriter, TrackReader<H264>), TrackError> {
    let (mut writer, reader) = broadcast(Config::default());
    for event in events {
        writer.emit(event); // a demuxer's events go straight in
    }
    let (video, _audio): (TrackReader<H264>, Vec<TrackReader<Aac>>) = reader.select_with(Lag::Live)?;
    Ok((writer, video))
}
```

- A broadcast is a set of tracks; each track is a ring of groups (a GOP, or a
  run of audio frames), each a sequence of frames every reader shares. This
  is the model `moq-net` uses on the wire.
- The writer never blocks. A reader that falls behind skips whole groups, a
  late joiner starts at the newest group, and no reader ever receives a group
  with a hole.
- `Lag::Live` keeps latency bounded; `Lag::Sequential` drains everything
  retained. `Lag::Lossless` never skips: its track keeps what the reader has
  not read, and `BroadcastWriter::ready` waits for it, so a source that
  waits before each read, as a file does, never outruns it.
- Tracks change only through `TrackEvent`s; nothing times out. Outputs follow
  the catalog through `BroadcastReader::tracks`, which reports every
  addition, update, and removal, even ones the catalog coalesced. A
  configuration a frame carries, such as the first parameter sets,
  describes its track from then on.
- `BroadcastReader::interleave` merges every track into one stream of track
  events in decode order, following the catalog: what a muxer such as a TS
  output consumes. A track that leaves is removed once its frames are out;
  the tracks of a broadcast that ends are removed together, once every
  frame is out. A track with nothing to deliver, as a PID a PMT declares
  can be, holds the others back only until they are `max_delay` ahead of it
  in media time.
- `select` destructures the catalog into typed readers: tuples, `Option`,
  `Vec`, arrays, and selectors of your own.
- A `Hub` names broadcasts for the sessions that publish them. A
  `Publisher` owns nothing that outlives its session: the broadcast and its
  timeline belong to the hub, so under `Disconnect::Keep` a reconnecting
  source takes its broadcast back with its readers still connected.
  `Publish::Reject` and `Publish::Replace` decide who may publish a name
  already taken, and `Hub::watch` reports broadcasts as they start and end.
  `Hub::subscribe` opens a broadcast before its first publisher, so a
  lossless output can hold it from its first frame.

## Features

All features are opt-in:

- `tracing`: metadata-only spans around writes, reads, and track
  announcements.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p radiant --all-features`, or `make check` for workspace
formatting, feature tests, and Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
