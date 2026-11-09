# surto and libsrt measurements

Recorded Linux loopback measurements against libsrt v1.5.5. These results have
not been rerun for the current revision.

- Platform: Linux 7.0.7 (Fedora), x86_64, 24 cores.
- Builds: Rust release profile; libsrt CMake Release, static, OpenSSL 3.5.5.
- Settings: MaxBW 10 Gbps, latency 120 ms, FC 25600, send and receive buffers
  of 8192 slots, no encryption.
- Method: separate sender and receiver processes over `127.0.0.1`, 10 seconds
  per run, six runs per configuration with the first discarded as warmup.
- Payload: 1316 bytes in live mode and 1456 bytes in file mode.
- Resources: GNU `time -v` for CPU and peak RSS.

## Same-implementation results

| Mode | surto (median) | libsrt (median) | Winner | CPU (surto/libsrt) | Peak RSS (surto/libsrt) | Efficiency (Mbps/CPU-s) |
|------|--------------:|----------------:|--------|:----------------:|:----------------------:|:-----------------------:|
| **Live** | **1142 Mbps** | **1301 Mbps** | libsrt **1.14×** | 24.0 s / 11.5 s (**2.08×**) | 54.0 / 21.1 MB (**2.56×**) | 48 vs 113 (**0.42×**) |
| **File** | **1194 Mbps** | **1590 Mbps** | libsrt **1.33×** | 23.8 s / 12.0 s (**1.99×**) | 8.7 / 18.9 MB (**0.46×**) | 50 vs 133 (**0.38×**) |

## Live mode

Rates are Mbps; offered rates measure sender input and delivered rates measure
received bytes over the fixed duration.

| Config | offered mean | median | std | min | max | delivered |
|--------|-------------:|-------:|----:|----:|----:|----------:|
| surto ↔ surto     | 1141 | 1142 |  9 | 1126 | 1150 | 1129 |
| libsrt ↔ libsrt | 1300 | 1301 |  5 | 1293 | 1305 | 1284 |
| surto → libsrt   |   67 |   92 | 40 |   20 |   98 |   46 |
| libsrt → surto   | 1504 | 1471 | 96 | 1428 | 1663 | 1480 |

## File mode

| Config | offered mean | median | std | min | max | delivered |
|--------|-------------:|-------:|----:|----:|----:|----------:|
| surto ↔ surto     | 1195 | 1194 |   6 | 1189 | 1201 | 1195 |
| libsrt ↔ libsrt | 1577 | 1590 |  40 | 1531 | 1624 | 1577 |
| surto → libsrt   | 1246 | 1251 |  12 | 1225 | 1253 | 1246 |
| libsrt → surto   | 1118 | 1672 | 771 |  148 | 1683 | 1115 |

The libsrt-to-surto file runs included a 148 Mbps outlier; the median was
1672 Mbps. The surto-to-libsrt live runs showed substantial loss and lower
throughput than the same-implementation runs.

## Run

Supply a compatible libsrt benchmark source and build it:

```sh
CBENCH_SRC=/path/to/cbench.c bash crates/surto/scripts/build-cbench.sh
bash crates/surto/scripts/benchmark-libsrt.sh
```

Alternatively, set `CBENCH_BIN` to an existing benchmark executable. It must
accept `-mode sender|receiver`, `-addr`, `-duration` in seconds, and `-type
live|file`, and emit the JSON fields consumed by `report-libsrt.py`.
`SRT_SRC` selects the libsrt checkout when building from source.

## Limits

CPU includes user and system time for both processes. RSS is the larger peak
of the two processes. Both implementations use graceful connection shutdown.
The Tokio runtime uses its default worker count; its thread stacks contribute
to RSS. Loss counters are implementation-specific and should not be compared
directly. Loopback results do not establish behavior under network latency,
jitter, or loss.
