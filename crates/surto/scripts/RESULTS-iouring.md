# surto runtime and io_uring measurements

Recorded Linux loopback measurements. These results have not been rerun for the
current revision.

- Platform: Linux 7.0.7 (Fedora), x86_64, 24 cores.
- Method: separate sender and receiver processes over `127.0.0.1`, 10 seconds
  per run, five runs per configuration, median reported.
- Settings: latency 120 ms, FC 25600, buffers 8192, MaxBW 10 Gbps, payload
  1316 bytes in live mode and 1456 bytes in file mode.
- CPU and context switches: GNU `time -v`.

## Tokio runtime

The standard benchmark uses the UDP multiplexer, connection driver, and message
channels. `BENCH_RT` selects its runtime.

| Config | Offered (Mbps) | CPU total (s) | recv ctx-sw | **CPU-s / Gbit** |
|---|--:|--:|--:|--:|
| `multi_thread` live   | 1119 | 23.95 | 1,181,688 | 2.14 |
| **`current_thread` live** | **1475** | **14.63** | 598,715 | **0.99** |
| `multi_thread` file   | 1191 | 23.89 | 1,423,981 | 2.01 |
| **`current_thread` file** | **1631** | **14.37** | 683,280 | **0.88** |
| *libsrt live (ref)*   | *1301* | *11.5* | — | *0.89* |
| *libsrt file (ref)*   | *1590* | *12.0* | — | *0.75* |

## Datagram backend

The inline benchmark uses one sans-I/O connection on one thread, without the
multiplexer or message channels. `poll` uses UDP readiness; `uring` uses batched
io_uring submissions and completions.

| Config | Offered (Mbps) | CPU total (s) | recv ctx-sw | **CPU-s / Gbit** |
|---|--:|--:|--:|--:|
| poll (readiness) live  | 1212 | 7.62 | 550,990 | 0.63 |
| **uring (io_uring) live** | **1543** | 15.51 | **25,728** | 1.01 |
| poll (readiness) file  | 1266 | 7.16 | 519,337 | 0.57 |
| **uring (io_uring) file** | **1412** | 16.03 | **39,251** | 1.13 |

The measured io_uring configurations used 64 receive buffers in live mode and
128 in file mode. Larger batches can delay acknowledgements while the receiver
processes queued datagrams.

## Run

```sh
cargo build --release -p surto --example bench
cargo build --release -p surto --features io-uring-bench --example bench_iouring
bash crates/surto/scripts/benchmark-iouring.sh
```

`BENCH_RT=multi|current|multi:N` selects the Tokio runtime.
`BENCH_RECV_RING` controls the receive buffer count.
`BENCH_URING_DBG=1 RUST_LOG=bench_iouring=debug` enables submission and completion
diagnostics.

## Limits

The inline and full-runtime benchmarks have different architectures; compare
`poll` with `uring` and compare the Tokio runtimes separately. The inline
benchmark skips the handshake with fixed socket IDs and sequence numbers.
All measurements use one machine's loopback interface, so they do not establish
performance on a physical network or across many connections.
