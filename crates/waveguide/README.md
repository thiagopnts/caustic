# waveguide

The caustic runtime: inputs that publish broadcasts into a hub, each on a
reactor of its own, outputs that write them out, and a supervisor that
shuts them down in order.

## Usage

```rust
use bdtss::framing::{TsDemux, TsMux};
use radiant::{Disconnect, Hub, HubConfig, Publish, Publisher};
use surto::waveguide::{SrtCaller, SrtListener};
use waveguide::{Backoff, FileInput, FileOutput, Shutdown, Supervisor, route};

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

    // Players ask for broadcasts by stream id: `#!::r=live/cam1,m=request`.
    runtime.serve(
        SrtListener::bind("[::]:7000".parse()?, surto::default_config()),
        route::stream_id("live/"),
        TsMux::new,
        &hub,
    );
    // `live/cam1` goes on to a remote listener whenever it is live...
    let mut publish = surto::default_config();
    publish.stream_id = "#!::r=cam1,m=publish".into();
    runtime.push(
        "live/cam1",
        SrtCaller::new("192.0.2.9:6000".parse()?, publish),
        Backoff::default(),
        TsMux::new,
        &hub,
    );
    // ...and is recorded, every frame of it.
    runtime.write("live/cam1", FileOutput::create("cam1.ts"), TsMux::new, &hub);
    // Runs until `shutdown` is triggered, or an input or output fails.
    runtime.run().await?;
    Ok(())
}
```

- Inputs come in three shapes: a `Listener` whose callers open sessions
  (`ingest`), a `Dialer` that opens its own and dials again after a
  `Backoff` (`pull`), and a single `Input`, such as a file (`read`). SRT
  listeners and callers come from the `waveguide` features of `surto` and
  `libsrt-rs`, whose APIs match.
- Outputs mirror them: a `Listener` whose callers receive the broadcasts
  they ask for (`serve`), a `Dialer` that pushes a broadcast whenever it is
  live and dials again after a `Backoff` (`push`), and a single `Output`,
  such as a file (`write`). An SRT connection is both an input and an
  output.
- Tasks that publish into a hub or read it by themselves, such as
  `refract`'s MoQ server and clients, go in through `input` and `output` on
  the same terms: an input task on a reactor of its own, ending soon after
  shutdown, and an output task on the runtime that runs `run`, started
  before the inputs and ending once its hub closes.
- `process` runs a stage between hubs. It reads a broadcast of one hub in
  decode order and publishes what the stage makes of it as a broadcast of
  another, such as a transcode built from `lumen::stage::transcode`.
  - The stage is built once on its own reactor, so it need not be `Send`;
    a GPU stage there runs as on a device worker.
  - `Lag::Lossless` takes every frame and ends with its source, as a file
    job does. Any other lag is live: it skips ahead when the stage falls
    behind, and follows its source from broadcast to broadcast.
  - Frames lose their discontinuities on the way out, since the source's
    timeline is continuous already. The target hub's rebase should only
    shift, with a `max_step` longer than any skip.
  - The source hub stays apart from outputs that serve every broadcast,
    as MoQ servers do.
- Each input runs on a reactor of its own: a thread with a single-threaded
  Tokio runtime, where its sockets, its sessions, and their chains share a
  core, with no wakeups across threads per packet. Outputs run on the
  runtime that runs `run`.
- A session's bytes go through a chain built for that session, and the
  track events that come out go to its `Publisher`, which rebases them onto
  its broadcast's timeline. `TsDemux::continuing` matches the session's
  first PMT against the tracks the broadcast already lists, so a reconnect
  keeps their readers.
- An output session reads its broadcast through an interleave, in decode
  order, and writes it through a mux of its own, such as `TsMux`. Served
  and pushed sessions read live, from the newest groups. A `write` reads
  losslessly: it holds its broadcast from the first frame, and a `read`
  input waits for it before each read, so a file written from a file is a
  copy, frame for frame. Behind a live input, which never waits, a slow
  file holds an ever longer backlog.
- The hub's policies decide who publishes. `Publish::Reject` refuses a
  second publisher for a name and `Publish::Replace` hands the name to the
  newest; `Disconnect::End` ends a broadcast with its session and
  `Disconnect::Keep` holds it for the next one. A session that takes a
  broadcast over continues its timeline, and each track's first frame after
  the takeover is flagged `DISCONTINUITY`.
- Failures stay where they happen: a session that no route, policy, or live
  broadcast accepts is closed, a panicking session ends only itself, and a
  pull or push dials again. An input or output that fails, such as a
  listener whose socket closes, a file that is missing, or one that cannot
  be written, shuts the runtime down, and `run` returns its error.
- `Shutdown::trigger`, from a signal handler say, stops the runtime:
  listeners stop accepting and pulls and pushes stop dialing, sessions flush
  their chains and close their inputs, and then the hubs close, ending
  every broadcast; outputs write out what their broadcasts hold and close.
  A runtime whose inputs and outputs all end by themselves, as a file job's
  do, leaves its hubs open. A `write` of a broadcast kept under
  `Disconnect::Keep` ends only with the hub.
- Files are read as fast as the disk allows, and as their lossless outputs
  take them. To play one out live, as an encoder would send it, wrap it in
  `bdtss::waveguide::Paced`, which releases a transport stream at the pace
  of its PCRs.

## Features

All features are opt-in:

- `tracing`: spans around accept loops, pulls, pushes, and sessions,
  with the broadcast name.

Diagnostics use `log`; applications configure the logger.

## Development

Run `cargo test -p waveguide --all-features`. The SRT adapters run over
loopback with `cargo test -p surto --features waveguide` and
`cargo test -p libsrt-rs --features waveguide`, and the MoQ ones over QUIC
with `cargo test -p refract --features waveguide`. `make check` formats and
tests the workspace and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
