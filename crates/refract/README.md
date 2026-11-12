# refract

MoQ for caustic: a hub's broadcasts published as hang broadcasts over
[moq-dev](https://github.com/moq-dev/moq)'s crates, and hang broadcasts read
back into a hub.

## Usage

Serve a hub over MoQ, and pull a relay's broadcasts into it, in a waveguide
runtime:

```rust
use radiant::{Hub, HubConfig};
use refract::moq_tokio;
use waveguide::{Shutdown, Supervisor};

async fn run(shutdown: Shutdown) -> Result<(), Box<dyn std::error::Error>> {
    let hub = Hub::new(HubConfig::default());
    let mut runtime = Supervisor::new(shutdown);
    // Viewers get every broadcast of the hub, and publishers bring theirs
    // in, over QUIC on UDP 4443.
    let mut listen = moq_tokio::listen::Config::default();
    listen.bind = Some("[::]:4443".parse()?);
    listen.tls.cert = vec!["cert.pem".into()];
    listen.tls.key = vec!["key.pem".into()];
    refract::waveguide::serve(&mut runtime, listen.init(Default::default())?, &hub);
    // A relay's broadcasts under /anon come in too.
    let client = moq_tokio::connect::Config::default().init(Default::default())?;
    let relay = "https://relay.example.com/anon".parse()?;
    refract::waveguide::pull(&mut runtime, client, relay, &hub);
    runtime.run().await?;
    Ok(())
}
```

`refract::serve` and `refract::ingest` do the same between a hub and an
in-process `moq_net` origin, for an application that runs its own
sessions; `publish` and `subscribe` do it for a single broadcast.

- **Out.** Each track becomes a rendition of the broadcast's hang
  catalog, on a MoQ track named after its order and codec, such as
  `0.avc1` and `1.aac`, in hang's Legacy container. H.264 and H.265 go out
  length-prefixed, with their configuration records as descriptions, AV1
  with its av1C, and AAC with its `AudioSpecificConfig`. The broadcast's
  groups are the MoQ tracks' groups. Broadcasts are named after the hub's,
  plus `.hang`.
- **TS identities.** moq-mux's `mpegts` catalog section lists each track's
  PID and language, and carries SCTE-35 and other TS streams verbatim, so
  a broadcast that came from TS keeps its PIDs through MoQ, and moq-mux's
  TS export turns it back into TS.
- **The first catalog is whole.** It goes out once the broadcast's first
  tracks are all configured, or ten seconds after the first was declared,
  so it lists them together, as moq-mux's own TS import does: moq-mux's
  TS export lays its program out from the first catalog it reads.
- **In.** A hang catalog goes through a `TrackTable`, as a PMT does, so a
  MoQ source's tracks come and go as a TS source's do, and keep their
  identities across a reconnect. Group starts are keyframes, audio and
  data frames are all sync points, and moq-mux's discontinuities flag the
  next frame `DISCONTINUITY`.
- **Decode times.** The Legacy container carries presentation times only.
  Video decode times are rebuilt as a decoder holding the reorder depth the
  SPS declares would decode the frames, which gives back the encoder's own
  decode times for a stream that keeps to its depth; a stream that reorders
  less than it declares decodes up to that depth earlier. Without a declared
  depth, the depth the catalog's `jitter` spans stands in, and deeper
  reordering raises it. The publisher raises `jitter` to each video
  rendition's largest PTS − DTS, by moq-mux's convention.
- **Lifecycle.** A track that leaves the broadcast leaves the catalog, and
  a broadcast that ends finishes its catalog with every track it still
  had, so readers see the end rather than each track leaving. A
  discontinuity closes the MoQ group, and the track's next sync point opens
  the next, so audio after a reconnect goes straight through. A
  broadcast whose announcement is withdrawn is read to its end, so none of
  what it holds is lost.
- **Runtime.** With the `waveguide` feature, `refract::waveguide` runs a
  moq-tokio server, which serves a hub's broadcasts and takes publishers'
  into it, and clients that push a hub's broadcasts to a relay or pull a
  relay's into it, as waveguide inputs and outputs with its ordered
  shutdown. moq-tokio's configurations set the sockets, versions, and TLS,
  such as a pinned certificate fingerprint.

moq-dev's crates are pinned to exact versions: `moq-net` 0.3.23, `hang`
0.21.24, `moq-mux` 0.10.24, and `moq-tokio` 0.19.36. They are re-exported
as `refract::moq_net`, `refract::hang`, `refract::moq_mux`, and, with the
`waveguide` feature, `refract::moq_tokio`.

## Features

All features are opt-in:

- `waveguide`: moq-tokio servers and clients for the waveguide runtime, over
  QUIC with its `noq` backend and `aws-lc-rs`.
- `tracing`: spans from the caustic crates underneath.

Diagnostics use `log`; applications configure the logger. Nothing here
installs a logger or a TLS crypto provider.

## Development

Run `cargo test -p refract --all-features`. The tests run the clip through
an in-process origin and back, through moq-mux's own TS import and export,
and over QUIC on the loopback. `make check` formats and tests the workspace
and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
