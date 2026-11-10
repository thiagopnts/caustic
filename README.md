# Caustic

Personal crates for multimedia and other stuff.

## Development

`make check` automatically formats the workspace, runs the tests across feature
combinations, and checks Clippy. The full check requires Linux for the optional
io_uring benchmark.

The [libsrt-rs](crates/libsrt-rs/README.md) backend requires a C compiler,
`pkg-config`, and libsrt development headers (version 1.5 or newer).

```sh
make check
make fmt
make fmt-check
```

GitHub Actions runs `make ci` on pushes and pull requests. It checks formatting,
builds all targets and features, then runs the same tests and Clippy checks.

