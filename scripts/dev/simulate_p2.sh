#!/bin/bash
# scripts/p2.py with stand-ins for all programs it starts, in tmp/p2sim: normal end, no single version, a job that always fails
ROOT=$(pwd); PY=${PY:-python3}; export PATH=$ROOT/tmp/p2sim/bin:$PATH; rm -rf tmp/p2sim; mkdir -p tmp/p2sim/bin; ln -s $(command -v $PY) tmp/p2sim/bin/python
for t in ${@:-normal undecided failing incomplete}; do
  W=$ROOT/tmp/p2sim/$t; mkdir -p $W/p2code/code $W/results/diag $W/runs $W/logs; cp -r scripts configs $W/p2code/; cd $W
  cat > p2code/code/train_c.py <<PY
import json, sys, time; c = json.load(open(sys.argv[sys.argv.index("--config") + 1])); assert c["steps"] == 461500 and c["index"] == "idx_full.npy"; time.sleep(1)
open("runs/" + c["name"] + ".pt", "w").write("x")
PY
  cat > p2code/code/pepbench_eval.py <<PY
import csv, fcntl, os, sys
if sys.argv[1] == "table": sys.exit()
g = lambda k: sys.argv[sys.argv.index(k) + 1]
assert os.path.exists(g("--ckpt")) and (("--unk-nonmacro" in sys.argv) == g("--tag").startswith(("A0", "A7")))
if "$t" == "failing" and g("--sets") == "bbp" and g("--tag").startswith("A6"): sys.exit(1)
with open("results/pepbench_long.csv", "a", newline="") as f:
    fcntl.flock(f, fcntl.LOCK_EX); w = csv.writer(f)
    if f.seek(0, 2) == 0: w.writerow("model_tag input_mode dataset run_seed protocol".split())
    [w.writerow([g("--tag"), g("--mode"), g("--sets"), s, "exact"]) for s in range(42, 47)]
PY
  cat > p2code/code/diag_eval.py <<PY
import sys; g = lambda k: sys.argv[sys.argv.index(k) + 1]; open("results/diag/e3__" + g("--tag") + "__" + g("--mode") + ".json", "w").write("{}")
PY
  echo "import json; json.dump(dict(version=None if '$t' == 'undecided' else 'A6'), open('results/P1b_choice.json', 'w'))" > p2code/code/summary_b.py
  echo "print('report')" > p2code/code/summary_p2.py
  (sleep 2; echo "{\"not_finished\": $([ $t = incomplete ] && echo '["eval_x"]' || echo '[]'), \"halted\": false}" > results/P1B_DONE) &
  sed -i 's/time.sleep(3)/time.sleep(0.05)/; s/time.sleep(5)/time.sleep(0.5)/' p2code/scripts/p2.py
  timeout 100 python p2code/scripts/p2.py; echo "== $t: exit $?"; grep -E "version|STOP|FAILED|start:|P2 finished|report" logs/p2/scheduler.log | cut -c1-230; ls runs; cat results/STOP_P2 2>/dev/null
  $PY -c "import csv,collections; print(dict(collections.Counter((r['model_tag'],r['input_mode']) for r in csv.DictReader(open('results/pepbench_long.csv')))))"; cat results/P2_DONE; echo; cd $ROOT
done
