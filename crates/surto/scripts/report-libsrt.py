#!/usr/bin/env python3
"""Aggregate surto-vs-libsrt benchmark runs into a comparison report.

Reads the per-run JSON + GNU `time -v` files written by benchmark-libsrt.sh
and prints throughput / resource /
efficiency tables with cross-run statistics, plus a machine-readable
report.json. libsrt here is the Haivision reference C implementation.
"""
import json, os, re, statistics, platform

R = os.environ.get("RESULTS_DIR", "/tmp/surto-libsrt-results")
DURATION = os.environ.get("DURATION", "?")
DUR_S = float(os.environ.get("DURATION", "10") or "10")
RUNS = int(os.environ.get("RUNS", "1"))
MODES = os.environ.get("MODES", "live file").split()
SKIP_CROSS = os.environ.get("SKIP_CROSS", "false") == "true"
WARMUP = 1 if RUNS > 2 else 0
FIRST = 1 + WARMUP

CONFIGS = [
    ("surto_sep", "surto ↔ surto", "surto", "surto"),
    ("cpp_sep",  "libsrt ↔ libsrt", "cpp", "cpp"),
]
if not SKIP_CROSS:
    CONFIGS += [
        ("surto2cpp", "surto → libsrt", "surto", "cpp"),
        ("cpp2surto", "libsrt → surto", "cpp", "surto"),
    ]


def load_json(path):
    try:
        return json.load(open(path))
    except Exception:
        return {}


def parse_time(path):
    try:
        t = open(path).read()
    except Exception:
        return {"user": 0.0, "sys": 0.0, "cpu": 0.0, "rss": 0.0}
    def grab(pat, cast=float, dflt=0.0):
        m = re.search(pat, t)
        return cast(m.group(1)) if m else dflt
    user = grab(r"User time \(seconds\):\s*([\d.]+)")
    sys = grab(r"System time \(seconds\):\s*([\d.]+)")
    rss_kb = grab(r"Maximum resident set size \(kbytes\):\s*(\d+)", int, 0)
    return {"user": user, "sys": sys, "cpu": user + sys, "rss": rss_kb / 1024.0}


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"mean": 0, "median": 0, "std": 0, "min": 0, "max": 0, "n": 0}
    return {
        "mean": statistics.mean(xs),
        "median": statistics.median(xs),
        "std": statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "min": min(xs),
        "max": max(xs),
        "n": len(xs),
    }


# ── Gather per-config, per-mode results ─────────────────────────
data = {}
for mode in MODES:
    data[mode] = {}
    for key, _label, _stool, _rtool in CONFIGS:
        send_mbps, recv_mbps = [], []
        cpu_tot, rss_peak = [], []
        retrans, loss_send = [], []
        fails = 0
        for idx in range(FIRST, RUNS + 1):
            base = f"{R}/{key}_{mode}_{idx}"
            sj = load_json(f"{base}_send.json")
            rj = load_json(f"{base}_recv.json")
            st = parse_time(f"{base}_send.time")
            rt = parse_time(f"{base}_recv.time")
            sval = float(sj.get("mbps_send", 0)) if sj else 0.0
            rval = float(rj.get("bytes", 0)) * 8.0 / 1e6 / DUR_S if rj else 0.0
            if (not sj or sval == 0.0) and rval == 0.0:
                fails += 1
                continue
            if sj:
                send_mbps.append(sval)
                retrans.append(int(sj.get("retransmits", 0)))
                loss_send.append(float(sj.get("loss_pct", 0)))
            if rj:
                recv_mbps.append(rval)
            if st["cpu"] or rt["cpu"]:
                cpu_tot.append(st["cpu"] + rt["cpu"])
                rss_peak.append(max(st["rss"], rt["rss"]))
        data[mode][key] = {
            "send": stats(send_mbps),
            "recv": stats(recv_mbps),
            "cpu": stats(cpu_tot),
            "rss": stats(rss_peak),
            "retrans": stats(retrans),
            "loss": stats(loss_send),
            "send_runs": send_mbps,
            "fails": fails,
        }

# ── Print report ────────────────────────────────────────────────
W = 92
print()
print("=" * W)
print("  SRT PERFORMANCE BENCHMARK — surto (Rust) vs libsrt (Haivision C reference)")
print(f"  {platform.platform()} | {os.cpu_count()} cores | "
      f"{DURATION}s/test | {RUNS} runs/config")
print("=" * W)

for mode in MODES:
    print(f"\n  {mode.upper()} MODE — Throughput, Mbps  "
          f"(offered = sender buffer-fill rate; delivered = recv bytes / {DUR_S:g}s)")
    print(f"  {'-'*84}")
    print(f"  {'Config':<18} {'off mean':>9} {'off med':>9} {'std':>7} "
          f"{'min':>7} {'max':>7} {'deliv':>8} {'fail':>5}")
    print(f"  {'-'*84}")
    for key, label, _s, _r in CONFIGS:
        d = data[mode][key]
        s, rc = d["send"], d["recv"]
        print(f"  {label:<18} {s['mean']:>9.0f} {s['median']:>9.0f} {s['std']:>7.0f} "
              f"{s['min']:>7.0f} {s['max']:>7.0f} {rc['mean']:>8.0f} {d['fails']:>5}")

    print(f"\n  {mode.upper()} MODE — Resources (sender + receiver) & efficiency")
    print(f"  {'-'*84}")
    print(f"  {'Config':<18} {'CPU tot':>9} {'peak RSS':>10} {'retrans':>9} "
          f"{'loss%':>7} {'Mbps/CPUs':>11}")
    print(f"  {'-'*84}")
    for key, label, _s, _r in CONFIGS:
        d = data[mode][key]
        cpu, rss = d["cpu"]["mean"], d["rss"]["mean"]
        eff = (d["send"]["mean"] / cpu) if cpu > 0 else 0
        print(f"  {label:<18} {cpu:>8.2f}s {rss:>8.1f}MB {d['retrans']['mean']:>9.0f} "
              f"{d['loss']['mean']:>6.2f}% {eff:>11.0f}")

# ── Head-to-head ────────────────────────────────────────────────
print(f"\n  HEAD-TO-HEAD — surto ↔ surto vs libsrt ↔ libsrt (same-impl, separate procs)")
print(f"  (throughput verdict uses the MEDIAN offered rate — robust to outliers)")
print(f"  {'-'*84}")
for mode in MODES:
    surto = data[mode]["surto_sep"]
    cpp = data[mode]["cpp_sep"]
    sm, gm = surto["send"]["median"], cpp["send"]["median"]
    sc, gc = surto["cpu"]["mean"], cpp["cpu"]["mean"]
    sr, gr = surto["rss"]["mean"], cpp["rss"]["mean"]
    print(f"  {mode.upper()}:")
    if sm > 0 and gm > 0:
        if gm >= sm:
            print(f"    Throughput: libsrt {gm/sm:.2f}x FASTER  (surto {sm:.0f} vs libsrt {gm:.0f} Mbps, median)")
        else:
            print(f"    Throughput: surto {sm/gm:.2f}x FASTER  (surto {sm:.0f} vs libsrt {gm:.0f} Mbps, median)")
    if sc > 0 and gc > 0:
        print(f"    CPU total:  surto {sc/gc:.2f}x of libsrt  ({sc:.2f}s vs {gc:.2f}s)")
    if sr > 0 and gr > 0:
        print(f"    Peak RSS:   surto {sr/gr:.2f}x of libsrt  ({sr:.1f} vs {gr:.1f} MB)")
    se = sm / sc if sc > 0 else 0
    ge = gm / gc if gc > 0 else 0
    if se > 0 and ge > 0:
        print(f"    Efficiency: surto {se:.0f} vs libsrt {ge:.0f} Mbps per CPU-second "
              f"({se/ge:.2f}x)")

if not SKIP_CROSS:
    print(f"\n  CROSS-INTEROP (diagnostic — isolates one surto path against the reference)")
    print(f"  {'-'*84}")
    for mode in MODES:
        s2c = data[mode]["surto2cpp"]
        c2s = data[mode]["cpp2surto"]
        def fmt(d, who_off, who_del):
            if d["fails"] and d["send"]["n"] == 0:
                return f"FAILED all {d['fails']} runs"
            return (f"{who_off} offered {d['send']['mean']:.0f} Mbps, "
                    f"{who_del} delivered {d['recv']['mean']:.0f} Mbps"
                    + (f"  [{d['fails']} failed]" if d["fails"] else ""))
        print(f"  {mode.upper()}:")
        print(f"    surto→libsrt: {fmt(s2c, 'surto', 'libsrt')}  (surto SEND path)")
        print(f"    libsrt→surto: {fmt(c2s, 'libsrt', 'surto')}  (surto RECV path)")

print(f"\n  CAVEATS (fairness notes)")
print(f"  {'-'*84}")
print("  - Throughput headline = sender offered rate (buffer-fill); 'delivered' = recv")
print("    bytes / duration is the on-wire goodput cross-check.")
print("  - CPU is user+sys via `time -v`; RSS is peak of sender/receiver. Both tools")
print("    use the same SRT config and a graceful close (surto SHUTDOWN; libsrt linger).")
print("  - libsrt is the Haivision reference (~/src/srt v1.5.5), built Release, static.")
print("  - Loss% uses each implementation's native counters; not directly cross-comparable.")
print("  - First run discarded as warmup." if WARMUP else "  - No warmup discard (RUNS<=2).")
print(f"\n{'='*W}")
with open(f"{R}/report.json", "w") as f:
    json.dump(data, f, indent=2)
print(f"  Raw data: {R}/report.json\n")
