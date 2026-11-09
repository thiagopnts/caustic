#!/usr/bin/env bash
# Final matrix with medians. Two families:
#  (A) PRODUCTION full-arch bench (Mux+channels): tokio multi_thread vs current_thread
#  (B) INLINE micro-bench (no Mux/channels): readiness(poll) vs io_uring, tuned RR
set -u

export RUST_LOG="${RUST_LOG:-warn},surto::bench::ready=info"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
B=$ROOT/target/release/examples/bench
BU=$ROOT/target/release/examples/bench_iouring
TIME=/usr/bin/time
N=${N:-5}
P=11000

( cd "$ROOT" && cargo build --release -p surto --example bench >/dev/null 2>&1 \
  && cargo build --release -p surto --features io-uring-bench --example bench_iouring >/dev/null 2>&1 ) || exit 1

med() { printf '%s\n' "$@" | sort -n | awk '{a[NR]=$0} END{print (NR%2)?a[(NR+1)/2]:(a[NR/2]+a[NR/2+1])/2}'; }

# run_pair <label> <bin> <extra-env> <recvRR-or-empty> <tt> -> echoes "off cpu rctx"
run_pair() {
  local bin=$1 env1=$2 rr=$3 tt=$4 p=$5
  local rrenv=""; [ -n "$rr" ] && rrenv="BENCH_RECV_RING=$rr"
  local bea=""; [ "$bin" = "$BU" ] && bea="-backend ${env1#BACKEND=}"
  local renv="$rrenv"; local senv="$rrenv"
  if [ "$bin" = "$B" ]; then renv="$env1"; senv="$env1"; fi
  env $renv $TIME -v -o /tmp/f-r.time $bin -mode receiver $bea -addr 127.0.0.1:$p -duration 10s -type $tt >/tmp/f-r.json 2>/tmp/f-r.err &
  local RP=$!; for _ in $(seq 1 60); do grep -q READY /tmp/f-r.err 2>/dev/null && break; sleep 0.1; done
  env $senv $TIME -v -o /tmp/f-s.time $bin -mode sender $bea -addr 127.0.0.1:$p -duration 10s -type $tt >/tmp/f-s.json 2>/dev/null &
  local SP=$!; wait $SP; for _ in $(seq 1 50); do kill -0 $RP 2>/dev/null || break; sleep 0.3; done; kill $RP 2>/dev/null; wait $RP 2>/dev/null
  local off ss su rs ru rc
  off=$(grep -oE 'mbps_send": [0-9.]+' /tmp/f-s.json|grep -oE '[0-9.]+')
  su=$(grep 'User time' /tmp/f-s.time|grep -oE '[0-9.]+'); ss=$(grep 'System time' /tmp/f-s.time|grep -oE '[0-9.]+')
  ru=$(grep 'User time' /tmp/f-r.time|grep -oE '[0-9.]+'); rs=$(grep 'System time' /tmp/f-r.time|grep -oE '[0-9.]+')
  rc=$(grep 'Voluntary' /tmp/f-r.time|grep -oE '[0-9]+')
  local cpu=$(awk "BEGIN{print $su+$ss+$ru+$rs}")
  echo "${off:-0} ${cpu:-0} ${rc:-0}"
}

declare -A LABELS
run_config() { # label  bin env rr tt
  local label=$1 bin=$2 env1=$3 rr=$4 tt=$5
  local offs=() cpus=() rcs=()
  for i in $(seq 1 $N); do
    read off cpu rc < <(run_pair "$bin" "$env1" "$rr" "$tt" $P); P=$((P+2))
    offs+=("$off"); cpus+=("$cpu"); rcs+=("$rc")
  done
  printf "%-28s off_med=%-7s cpu_med=%-6s rctx_med=%-9s  [off: %s]\n" \
    "$label" "$(med "${offs[@]}")" "$(med "${cpus[@]}")" "$(med "${rcs[@]}")" "${offs[*]}"
}

echo "########## $N runs/config, separate processes, 10s ##########"
echo "=== (A) PRODUCTION full-arch (Mux + channels) ==="
run_config "multi_thread  live"   "$B"  "BENCH_RT=multi"   ""   live
run_config "current_thread live"  "$B"  "BENCH_RT=current" ""   live
run_config "multi_thread  file"   "$B"  "BENCH_RT=multi"   ""   file
run_config "current_thread file"  "$B"  "BENCH_RT=current" ""   file
echo "=== (B) INLINE micro-bench (no Mux/channels) ==="
run_config "poll(readiness) live"  "$BU" "BACKEND=poll"  64  live
run_config "uring(io_uring) live"  "$BU" "BACKEND=uring" 64  live
run_config "poll(readiness) file"  "$BU" "BACKEND=poll"  128 file
run_config "uring(io_uring) file"  "$BU" "BACKEND=uring" 128 file
echo DONE
