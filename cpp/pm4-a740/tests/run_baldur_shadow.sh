#!/bin/bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# From a release workspace: bash ../r41/heavy.sh bash NativeMetal/cpp/pm4-a740/tests/run_baldur_shadow.sh
set -eu
ulimit -c 0
mt="$PWD/NativeMetal"; p="$mt/cpp/pm4-a740"
mkdir -p "$PWD/tmp"; export TMPDIR="$PWD/tmp"
o=$(mktemp -d "$PWD/tmp/pass-shadow.XXXXXXXX")
printf 'build: %s\n' "$o"
flags=(-std=c++20 -DNM_V2_HOST_TEST=1 -DNM_V2_TEST_IPAD_CAPS=1 -Wall -Wextra
       -Wno-missing-field-initializers -Werror -I"$mt/schema/include" -I"$p/include"
       -I"$p/third_party/mesa-registers/generated" -I"$p/tests" -I"$p/src"
       -fsanitize=address,undefined -fno-omit-frame-pointer)
export UBSAN_OPTIONS=halt_on_error=1
unset BALDUR_A840_ROUTE NATIVE_METAL_DISABLE_PASS_SHADOW
objs=()
pids=()
for name in descriptors_a740 gmem_a740 ib_writer sysmem_3d ubwc_a740 emitter; do
    clang++ "${flags[@]}" -c "$p/src/$name.cpp" -o "$o/$name.o" &
    pids+=($!)
    if [[ "$name" != emitter ]]; then objs+=("$o/$name.o"); fi
    if [[ ${#pids[@]} -eq 3 ]];then
        for pid in "${pids[@]}";do wait "$pid";done
        pids=()
    fi
done
clang++ "${flags[@]}" -c "$p/tests/baldur_pass_shadow_test.cpp" -o "$o/test.o"
clang++ "${flags[@]}" "$o/test.o" "$o/emitter.o" "${objs[@]}" -o "$o/test"
"$o/test"
NATIVE_METAL_DISABLE_PASS_SHADOW=1 "$o/test" off
for n in SpringBoard iconservicesagent backboardd;do
    cp -c "$o/test" "$o/$n"
    BALDUR_A840_ROUTE=3 "$o/$n" fixed
done
# A bad draw threshold must fail a real 5-draw batch through the advisory path.
cp -c "$p/src/emitter.cpp" "$o/emitter.cpp"
sed -e 's/r.draws < 5 \&\& area/r.draws <= 5 \&\& area/' "$p/src/BaldurPassShadow.inc" >"$o/BaldurPassShadow.inc"
grep -q 'r.draws <= 5' "$o/BaldurPassShadow.inc"
clang++ "${flags[@]}" "$o/test.o" "$o/emitter.cpp" "${objs[@]}" -o "$o/wrong"
python3 -I - "$o/wrong" <<'PY'
import signal,subprocess,sys
p=subprocess.run([sys.argv[1]],capture_output=True)
assert p.returncode == -signal.SIGABRT and b'after.hints[hint]' in p.stderr, (p.returncode,p.stderr)
print('PASS: deliberate <5 to <=5 threshold mutation rejected by the assertion on advice')
PY
