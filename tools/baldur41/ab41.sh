set -eu
n=0
for pair in 'pre post' 'post pre' 'pre post' 'post pre' 'pre post' 'post pre'; do
 n=$((n+1))
 for v in $pair; do
  tmp/probe-$v 1000 >logs/ab-$n-$v.csv 2>logs/ab-$n-$v.err
  grep -q '2000 draws' logs/ab-$n-$v.err
 done
done
