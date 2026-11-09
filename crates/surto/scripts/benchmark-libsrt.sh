#!/usr/bin/env bash
#
# benchmark-libsrt.sh — SRT performance comparison: surto (Rust) vs libsrt (the
# Haivision reference C implementation, ~/src/srt).
#
# Both sides use benchmark tools with identical SRT config
# (MaxBW=10Gbps, Latency=120ms, FC=25600,
# bufs=8192*~1500B), in-memory data, a tight send/recv loop, separate OS
# processes over 127.0.0.1, and GNU `time -v` for CPU/RSS.
#
#   surto  bench: crates/surto/examples/bench.rs   (flags: -mode= -addr= -duration=Ns -type=)
#   libsrt bench: supplied via CBENCH_BIN (flags: -mode -addr -duration N -type)
#
# Configurations (each run N times, in live and file modes):
#   1. surto   ↔ surto    — surto baseline
#   2. libsrt ↔ libsrt  — reference baseline
#   3. surto   → libsrt  (diagnostic) — isolates surto SEND path vs the reference
#   4. libsrt → surto    (diagnostic) — isolates surto RECV path vs the reference
#
# Build the libsrt bench first with build-cbench.sh and an explicit CBENCH_SRC,
# or set CBENCH_BIN to an existing compatible executable.
#
# Usage:
#   bash crates/surto/scripts/benchmark-libsrt.sh                 # full suite
#   bash crates/surto/scripts/benchmark-libsrt.sh --duration=10 --runs=6
#   bash crates/surto/scripts/benchmark-libsrt.sh --mode=live
#   bash crates/surto/scripts/benchmark-libsrt.sh --skip-cross    # baselines only
set -euo pipefail

export RUST_LOG="${RUST_LOG:-warn},surto::bench::ready=info"

# ── Defaults ────────────────────────────────────────────────────
DURATION=10
RUNS=6
PORT=9401
COOLDOWN=1
MODES="live file"
SKIP_CROSS=false

CAUSTIC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
RESULTS_DIR=/tmp/surto-libsrt-results
SURTO_BIN="$CAUSTIC_DIR/target/release/examples/bench"
CBENCH_BIN="${CBENCH_BIN:-/tmp/srt-cbench}"
TIME_BIN=/usr/bin/time

# ── Parse flags ─────────────────────────────────────────────────
for arg in "$@"; do
    case "$arg" in
        --duration=*) DURATION="${arg#*=}" ;;
        --runs=*)     RUNS="${arg#*=}" ;;
        --mode=*)     MODES="${arg#*=}" ;;
        --port=*)     PORT="${arg#*=}" ;;
        --skip-cross) SKIP_CROSS=true ;;
        --help|-h)
            echo "Usage: $0 [--duration=N] [--runs=N] [--mode=live|file] [--skip-cross] [--port=N]"
            exit 0 ;;
    esac
done

rm -rf "$RESULTS_DIR"
mkdir -p "$RESULTS_DIR"

# ── Helpers ─────────────────────────────────────────────────────
CYAN='\033[0;36m'; GREEN='\033[0;32m'; YELLOW='\033[0;33m'; BOLD='\033[1m'; NC='\033[0m'
log()  { echo -e "${CYAN}==> $1${NC}" >&2; }
ok()   { echo -e "${GREEN}    $1${NC}" >&2; }
warn() { echo -e "${YELLOW}    $1${NC}" >&2; }

kill_port() {
    if command -v fuser >/dev/null 2>&1; then
        fuser -k "${1}/udp" 2>/dev/null || true
    fi
    sleep 0.3
}

mbps_send_from_json() { python3 -c "import json;print(json.load(open('$1')).get('mbps_send',0))" 2>/dev/null || echo 0; }
mbps_recv_from_json() { python3 -c "import json;print(json.load(open('$1')).get('mbps_recv',0))" 2>/dev/null || echo 0; }

wait_for_listener() {
    local errfile="$1" timeout=15
    for _ in $(seq 1 $((timeout * 10))); do
        if [ -f "$errfile" ] && grep -q -e "READY" -e "Accepted" "$errfile" 2>/dev/null; then
            return 0
        fi
        sleep 0.1
    done
    sleep 2
}

# Wait for a pid, but no longer than $2 seconds; then force the port closed so a
# stuck receiver (e.g. a cross config whose sender died in handshake) cannot hang
# the suite for its full idle deadline.
wait_or_kill() {
    local pid=$1 max=$2 waited=0
    while kill -0 "$pid" 2>/dev/null; do
        sleep 0.2; waited=$((waited + 1))
        if [ "$waited" -ge $((max * 5)) ]; then
            kill_port "$PORT"
            break
        fi
    done
    wait "$pid" 2>/dev/null || true
}

# Command builders. $1=tool (surto|cpp), $2=mode.
recv_cmd() {
    local tool=$1 mode=$2
    if [ "$tool" = "surto" ]; then
        echo "$SURTO_BIN -mode=receiver -addr=127.0.0.1:$PORT -duration=${DURATION}s -type=$mode"
    else
        echo "$CBENCH_BIN -mode receiver -addr 127.0.0.1:$PORT -duration $DURATION -type $mode"
    fi
}
send_cmd() {
    local tool=$1 mode=$2
    if [ "$tool" = "surto" ]; then
        echo "$SURTO_BIN -mode=sender -addr=127.0.0.1:$PORT -duration=${DURATION}s -type=$mode"
    else
        echo "$CBENCH_BIN -mode sender -addr 127.0.0.1:$PORT -duration $DURATION -type $mode"
    fi
}

# run_pair <label> <send_tool> <recv_tool> <mode> <run_idx>
run_pair() {
    local label=$1 stool=$2 rtool=$3 mode=$4 idx=$5
    local base="$RESULTS_DIR/${label}_${mode}_${idx}"
    kill_port "$PORT"

    $TIME_BIN -v -o "${base}_recv.time" $(recv_cmd "$rtool" "$mode") \
        > "${base}_recv.json" 2> "${base}_recv.err" &
    local rpid=$!
    wait_for_listener "${base}_recv.err"

    $TIME_BIN -v -o "${base}_send.time" $(send_cmd "$stool" "$mode") \
        > "${base}_send.json" 2> "${base}_send.err" || true

    # Bounded wait: working pairs exit within ~2s of the sender's graceful close;
    # a broken cross pair gets force-closed instead of hanging dur+30s.
    wait_or_kill "$rpid" $((DURATION + 8))
    kill_port "$PORT"

    local sm rm
    sm=$(mbps_send_from_json "${base}_send.json")
    rm=$(mbps_recv_from_json "${base}_recv.json")
    if [ "${sm%.*}" -eq 0 ] 2>/dev/null && [ "${rm%.*}" -eq 0 ] 2>/dev/null; then
        warn "$label ($mode) run $idx: FAILED (send=${sm} recv=${rm}) — see ${base}_send.err"
    else
        ok "$label ($mode) run $idx: send=${sm} Mbps  recv=${rm} Mbps"
    fi
    sleep "$COOLDOWN"
}

generate_report() {
    log "Generating report..."
    DURATION="$DURATION" RUNS="$RUNS" MODES="$MODES" SKIP_CROSS="$SKIP_CROSS" \
    RESULTS_DIR="$RESULTS_DIR" python3 "$CAUSTIC_DIR/crates/surto/scripts/report-libsrt.py"
}

# ── Main ────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}SRT Performance Benchmark — surto (Rust) vs libsrt (Haivision C reference)${NC}"
echo -e "  Duration: ${DURATION}s/test | Runs: ${RUNS} | Modes: ${MODES} | $(uname -m), $(nproc) cores"
echo ""

log "Building surto bench (release)..."
( cd "$CAUSTIC_DIR" && cargo build --release --example bench -p surto ) >/dev/null 2>&1
ok "Built $SURTO_BIN"

if [ ! -x "$CBENCH_BIN" ]; then
    echo -e "${YELLOW}cbench not found at $CBENCH_BIN — set CBENCH_BIN or run build-cbench.sh with CBENCH_SRC${NC}" >&2
    exit 1
fi
ok "Using libsrt bench $CBENCH_BIN ($("$CBENCH_BIN" --help >/dev/null 2>&1 && echo ok))"
echo ""

kill_port "$PORT"

for mode in $MODES; do
    for idx in $(seq 1 "$RUNS"); do
        run_pair "surto_sep" surto surto "$mode" "$idx"
        run_pair "cpp_sep"  cpp  cpp  "$mode" "$idx"
        if [ "$SKIP_CROSS" = false ]; then
            run_pair "surto2cpp" surto cpp  "$mode" "$idx"
            run_pair "cpp2surto" cpp  surto "$mode" "$idx"
        fi
    done
done

generate_report
echo -e "${GREEN}${BOLD}Benchmark complete.${NC} Raw data: $RESULTS_DIR"
