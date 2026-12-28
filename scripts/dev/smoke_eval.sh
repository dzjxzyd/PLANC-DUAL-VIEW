#!/bin/bash
# every evaluation path once, with a random model and 1 epoch (protocol "tuned", separate output file)
source /workspace/planc/scripts/env.sh; export HF_HUB_OFFLINE=1; rm -rf tmp/smoke; mkdir -p tmp/smoke
python - <<'PY'
import sys, torch; sys.path.insert(0, "code")
import dual_view as V, fastdata as D
m = V.DualViewEncoder(len(D.VOCAB), D.PAD, 76, 532); torch.save({"model": m.state_dict(), "arch": dict(d=320, n=6, h=8, ff=640)}, "tmp/smoke/x_s0.pt")
PY
E="python code/pepbench_eval.py run --data data/PepBenchData/PepBenchData-50 --helmbert third_party/HELM-BERT --pepbench third_party/PepBenchmark --ckpt tmp/smoke/x_s0.pt --epochs 1 --out tmp/smoke/long.csv --tmp /dev/shm/planc_smoke"
G="python code/diag_eval.py --ckpt tmp/smoke/x_s0.pt --tag x_s0 --out tmp/smoke/diag --jobs 4"
t() { n=$1; shift; s=$(date +%s); "$@" > tmp/smoke/$n.log 2>&1; echo "$n exit $? $(( $(date +%s) - s )) s"; }
t letters $E --tag x_s0 --mode letters --sets toxicity & t mixed $E --tag x_s0 --mode mixed --sets nc-cpp_pampa & t mixed_unk $E --tag u_s0 --mode mixed --sets nc-antibacterial --unk-nonmacro & t full $E --tag x_s0 --mode smiles_full --sets hemolytic_hc50 &
t e3 $G e3 --mode mixed & t e3unk python code/diag_eval.py e3 --ckpt tmp/smoke/x_s0.pt --tag u_s0 --out tmp/smoke/diag --jobs 4 --unk-nonmacro & t e4 $G e4 & t fkt $G fkt & wait
python - <<'PY'
import pandas as pd; d = pd.read_csv("tmp/smoke/long.csv"); print(d[d.metric.isin(["roc-auc", "mae"])].groupby(["model_tag", "input_mode", "dataset", "protocol", "precision"]).agg(runs=("value", "size"), mean=("value", "mean"), longest=("max_len_tokens", "max"), n_test=("n_test", "first")).to_string()); print(d.code_commit.unique(), d.truncated_frac.unique())
PY
grep -h "__x_s0\|__u_s0" tmp/smoke/*.log | cut -c1-300
