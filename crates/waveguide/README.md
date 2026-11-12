# waveguide

The caustic runtime: inputs that publish broadcasts into a hub, each on a
reactor of its own, under a supervisor that shuts them down in order.

## Usage

```rust
use bdtss::framing::TsDemux;
use radiant::{Disconnect, Hub, HubConfig, Publish, Publisher};
use surto::waveguide::{SrtCaller, SrtListener};
use waveguide::{Backoff, FileInput, Shutdown, Supervisor, route};

async fn serve(shutdown: Shutdown) -> Result<(), Box<dyn std::error::Error>> {
    // An encoder that reconnects takes its broadcast back, readers and all.
    let hub = Hub::new(HubConfig {
        publish: Publish::Replace,
        disconnect: Disconnect::Keep,
        ..HubConfig::default()
    });
    // Each session gets a fresh demux, which continues its broadcast's tracks.
    let demux = |publisher: &Publisher| TsDemux::new().continuing(publisher.tracks());

    let mut runtime = Supervisor::new(shutdown);
    // Callers publish by stream id: `#!::r=live/cam1,m=publish` is `live/cam1`.
    runtime.ingest(
        SrtListener::bind("[::]:6000".parse()?, surto::default_config()),
        route::stream_id("live/"),
        demux,
        &hub,
    );
    // A remote listener's stream, dialed again whenever its session ends.
    let mut request = surto::default_config();
    request.stream_id = "#!::r=cam2,m=request".into();
    runtime.pull(
        "pull/cam2",
        SrtCaller::new("192.0.2.7:6000".parse()?, request),
        Backoff::default(),
        demux,
        &hub,
    );
    runtime.read("files/clip", FileInput::new("clip.ts"), demux, &hub);
    // Runs until `shutdown` is triggered, or an input fails.
    runtime.run().await?;
    Ok(())
}
```

- Inputs come in three shapes: a `Listener` whose callers open sessions
  (`ingest`), a `Dialer` that opens its own and dials again after a
  `Backoff` (`pull`), and a single `Input`, such as a file (`read`). SRT
  listeners and callers come from the `waveguide` features of `surto` and
  `libsrt-rs`, whose APIs match.
- Each input runs on a reactor of its own: a thread with a single-threaded
  Tokio runtime, where its sockets, its sessions, and their chains share a
  core, with no wakeups across threads per packet.
- A session's bytes go through a chain built for that session, and the
  track events that come out go to its `Publisher`, which rebases them onto
  its broadcast's timeline. `TsDemux::continuing` matches the session's
  first PMT against the tracks the broadcast already lists, so a reconnect
  keeps their readers.
- The hub's policies decide who publishes. `Publish::Reject` refuses a
  second publisher for a name and `Publish::Replace` hands the name to the
  newest; `Disconnect::End` ends a broadcast with its session and
  `Disconnect::Keep` holds it for the next one. A session that takes a
  broadcast over continues its timeline, and each track's first frame after
  the takeover is flagged `DISCONTINUITY`.
- Failures stay where they happen: a session that no route or policy
  accepts is closed, a panicking session ends only itself, and a pull dials
  again. An input that fails, such as a listener whose socket closes or a
  file that is missing, shuts the runtime down, and `run` returns its error.
- `Shutdown::trigger`, from a signal handler say, stops the runtime:
  listeners stop accepting and pulls stop dialing, sessions flush their
  chains and close their inputs, and then the hubs close, ending every
  broadcast. A runtime whose inputs all end by themselves, as files do,
  leaves its hubs open.
- Files are read as fast as the disk allows; nothing paces them to their
  clock yet.

## Features

All features are opt-in:

- `tracing`: spans around accept loops, pulls, and sessions, with the
  broadcast name.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p waveguide --all-features`. The SRT adapters run over
loopback with `cargo test -p surto --features waveguide` and
`cargo test -p libsrt-rs --features waveguide`. `make check` formats and
tests the workspace and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
