#!/bin/bash
# usage: tools/run_robust.sh tag name1 name2 ...
tag=$1; shift
mkdir -p out/robust
for n in "$@"; do
  python run.py --object data/robust/$n.stl --out out/robust/${n}_$tag.ply --work out/robust/work_${n}_$tag > out/robust/${n}_$tag.log 2>&1
  python judge/score.py data/robust/$n.stl out/robust/${n}_$tag.ply > out/robust/${n}_$tag.score 2>&1
  echo "== $n" >> out/robust/summary_$tag.txt
  grep -E "collision|sim time|mission|\[run\]" out/robust/${n}_$tag.log | tail -4 >> out/robust/summary_$tag.txt
  tail -12 out/robust/${n}_$tag.score >> out/robust/summary_$tag.txt
done
echo ALLDONE >> out/robust/summary_$tag.txt
