set -e;ulimit -c 0; python3 tools/count.py
make -f tmp/count.mk -j3 probe SRC=tools/bench.mm >logs/count.build 2>&1
tmp/benchobj/count 1 >logs/count.csv 2>logs/count.err
grep ^BUNDLE logs/count.err|sort|uniq -c|head -10
