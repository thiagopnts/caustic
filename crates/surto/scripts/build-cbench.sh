#!/usr/bin/env bash
#
# build-cbench.sh — build the libsrt reference benchmark tool (/tmp/srt-cbench).
#
# Builds libsrt from SRT_SRC and links a supplied benchmark source against its
# static library. Used by benchmark-libsrt.sh.
#
# Usage: CBENCH_SRC=/path/to/cbench.c bash crates/surto/scripts/build-cbench.sh
set -euo pipefail

SRT_SRC="${SRT_SRC:-$HOME/src/srt}"
: "${CBENCH_SRC:?Set CBENCH_SRC to the path of a compatible libsrt benchmark C source file}"
PREFIX="${PREFIX:-/tmp/srt-prefix}"
OUT="${OUT:-/tmp/srt-cbench}"

if [ ! -f "$CBENCH_SRC" ]; then
    printf 'Benchmark source file not found: %s\n' "$CBENCH_SRC" >&2
    exit 1
fi

echo "==> Building libsrt (Release) from $SRT_SRC"
cmake -S "$SRT_SRC" -B "$SRT_SRC/build" \
    -DCMAKE_BUILD_TYPE=Release -DENABLE_APPS=OFF \
    -DENABLE_STATIC=ON -DENABLE_SHARED=ON -DENABLE_ENCRYPTION=ON >/dev/null
cmake --build "$SRT_SRC/build" --target srt_static -j"$(nproc)" >/dev/null
cmake --install "$SRT_SRC/build" --prefix "$PREFIX" >/dev/null
echo "    libsrt $(cat "$SRT_SRC/srtcore/version.h" 2>/dev/null | grep -oP 'SRT_VERSION_PATCH\s+\K\d+' >/dev/null 2>&1 && echo)installed to $PREFIX"

echo "==> Building cbench from $CBENCH_SRC -> $OUT"
cc -O2 -o "$OUT" "$CBENCH_SRC" \
    -I"$PREFIX/include" \
    "$PREFIX/lib64/libsrt.a" \
    $(pkg-config --libs --static openssl libcrypto) -lstdc++ -lpthread -lm -latomic

echo "==> Done: $OUT"
"$OUT" --help 2>&1 | head -1
