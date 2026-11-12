# libsrt-rs

Native [libsrt](https://github.com/Haivision/srt) bindings with surto-compatible
Tokio connections, listeners, and servers. Configuration, message metadata,
socket-option types, and statistics are shared with `surto`.

## Usage

Switch an existing surto application by changing its dependency:

```toml
[dependencies]
surto = { package = "libsrt-rs", version = "0.1" }
```

Existing networking imports such as `use surto::{default_config, dial, Listener}`
keep working. Connections use native libsrt; no Rust transport fallback runs.

Build prerequisites are a C compiler, `pkg-config`, and libsrt 1.5 or newer with
development headers. On Ubuntu: `apt install build-essential pkg-config libsrt-openssl-dev`.
Use `PKG_CONFIG_PATH` for a custom libsrt installation.

```sh
RUST_LOG=info cargo run -p libsrt-rs --example loopback
```

## Compatibility limits

- The sans-I/O engine, custom `PacketTransport`, `Mux`, and `Conn::start` are outside
  the native networking API.
- Group types and signatures are available, but bonded-group operations return
  an unsupported-operation error. Existing connections cannot be attached to
  native groups through libsrt's public API.
- Arbitrary peer-error transmission is unavailable. `send_peer_error` reports
  this through `log`; `try_send_peer_error` returns an unsupported-operation error.
- Native build capabilities determine support for options such as AES-GCM and
  retransmission bandwidth limits. AES-GCM also requires TSBPD/live mode.
  Unsupported requests fail explicitly.
- Statistics expose available native measurements. Fields without native
  equivalents, including send-rate estimates, negotiated flow control, and
  received retransmission bytes, remain zero. Unsupported socket-option queries
  return errors.
- Received message boundaries are reported as `Single`; native libsrt returns
  complete messages without exposing their original fragment boundaries.
  Byte-stream packet and message numbers are unavailable and reported as zero.
- File mode rejects custom source timestamps; byte streams also reject
  per-message time-to-live settings.

## Features and diagnostics

- `runtime` (default): Tokio networking.
- `tracing` (opt-in): spans with connection metadata, excluding payloads and secrets.
- `waveguide` (opt-in): `waveguide::SrtListener` and `waveguide::SrtCaller`,
  inputs and outputs for the waveguide runtime with the same API as
  surto's.
- `interop-tests`: enables comparisons and wire tests against surto's Rust runtime.

Diagnostics use `log`; applications configure the logger. The example uses a
tracing subscriber with a `warn` default and `RUST_LOG` overrides:

```sh
RUST_LOG=warn,libsrt_rs=trace cargo run -p libsrt-rs --features tracing --example loopback
```

## Development

`cargo test -p libsrt-rs --all-features` runs native and interoperability tests.
`make check` formats and tests the workspace and runs Clippy.

## License

LGPL-3.0-only. See [LICENSE](LICENSE), [COPYING](COPYING), and [NOTICE](NOTICE).
The system libsrt library is distributed under its own license.
