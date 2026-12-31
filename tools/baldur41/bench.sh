#!/bin/bash
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/tmp" RUSTUP_TOOLCHAIN=1.98.0 CARGO_NET_OFFLINE=true CARGO_INCREMENTAL=0
mkdir -p tmp/benchobj
make -j3 -f tools/bench.mk probe SRC=tools/bench.mm >logs/bench-$1.build 2>&1
tmp/benchobj/probe 20 >logs/bench-$1.csv 2>logs/bench-$1.err
tail -4 logs/bench-$1.csv
