#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."; ulimit -c 0
name=$1;bin=tmp/benchobj/probe
"$bin" 12000 >logs/$name-profile.csv 2>logs/$name-profile.err &
pid=$!
sleep .25
sample "$pid" 2 1 -file logs/$name.sample >logs/$name-sample.log 2>&1
wait "$pid"
grep 'PM4 ' logs/$name-profile.err
sed -n '/Sort by top of stack/,+18p' logs/$name.sample|cut -c1-143
