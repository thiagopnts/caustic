# surto

A pure-Rust implementation of [SRT (Secure Reliable Transport)](https://github.com/Haivision/srt), with a sans-I/O protocol core and an optional Tokio runtime.

## Usage

Send to an SRT listener on `127.0.0.1:6000`:

```rust
use surto::{default_config, dial};
use tokio::net::UdpSocket;

async fn send() -> Result<(), Box<dyn std::error::Error>> {
    let socket = UdpSocket::bind("0.0.0.0:0").await?;
    let peer = "127.0.0.1:6000".parse()?;
    let connection = dial(socket, peer, &default_config()).await?;
    connection.write(b"live data").await?;
    connection.close().await;
    Ok(())
}
```

For a complete caller and listener, run `cargo run -p surto --example loopback`.

## Features

- `runtime` (default): async connections, listeners, servers, and socket groups.
- `tracing` (opt-in): structured spans around protocol and I/O hot paths.
- `waveguide` (opt-in): `waveguide::SrtListener` and `waveguide::SrtCaller`
  for the waveguide runtime: a listener whose callers publish into a hub or
  receive its broadcasts, and a caller that pulls from a remote listener or
  pushes to one. Outgoing messages carry whole transport packets, seven to a
  message by default.
- `io-uring-bench`: enables the Linux io_uring benchmark example.

Use `default-features = false` for the protocol core without Tokio.

## Diagnostics

Surto emits diagnostics through `log`; applications configure the logger.
Examples use a tracing subscriber that defaults to `warn` and honors `RUST_LOG`.
Enable detailed logs and timed spans with:

```sh
RUST_LOG=warn,surto=trace cargo run -p surto --features tracing --example loopback
```

Spans record packet metadata, never payloads or encryption keys.

## Tests

```sh
cargo test -p surto
cargo test -p surto --no-default-features
```

## License

LGPL-3.0-only. See [LICENSE](LICENSE), the incorporated [GPL v3 terms](COPYING),
and [third-party notices](THIRD_PARTY.md).
