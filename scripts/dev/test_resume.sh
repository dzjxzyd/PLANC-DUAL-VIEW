#!/bin/bash
# interrupted run = uninterrupted run (same batches, weights continue), and the over-fitting rule halves the modified quota
source /workspace/planc/scripts/env.sh; rm -rf runs/T1* runs/T2*
python - <<'PY'
import json
c = json.load(open("configs/A3_s0.json")); c.update(steps=800, warmup=100, log_every=50, valid_every=200)
for n in ("T1", "T2"): json.dump(dict(c, name=n), open(f"tmp/{n}.json", "w"))
PY
python code/train_c.py --config tmp/T1.json --workers 3 > tmp/T1.log 2>&1 &
python code/train_c.py --config tmp/T2.json --workers 3 > tmp/T2.log 2>&1 & p=$!
until [ -s runs/T2/valid.jsonl ] && [ "$(wc -l < runs/T2/valid.jsonl)" -ge 3 ] && [ -e runs/T2/resume.pt ]; do sleep 0.3; done; sleep 1; pkill -9 -P $p; kill -9 $p; sleep 1
python - <<'PY'
import torch
c = torch.load("runs/T2/resume.pt", weights_only=False); print("resume at step", c["state"]["step"])
c["state"]["valid_mod"], c["state"]["train_avg"] = [0.0, 0.1, 0.2], [99.0, 98.0, 97.0]; torch.save(c, "runs/T2/resume.pt")
PY
python code/train_c.py --config tmp/T2.json --workers 3 >> tmp/T2.log 2>&1; wait
python - <<'PY'
import json, torch
r = {n: {x["step"]: x for x in map(json.loads, open(f"runs/{n}/log.jsonl")) if "total" in x} for n in ("T1", "T2")}
print("total loss at 600, 650, 700, 800:", *[(s, r["T1"][s]["total"], r["T2"][s]["total"]) for s in (600, 650, 700, 800)])
print([x for x in map(json.loads, open("runs/T2/valid.jsonl")) if "event" in x]); print(json.load(open("runs/T2/finished.json")))
c = torch.load("runs/T2.pt"); print(c["arch"], len(c["model"]), "resume file removed:", not __import__("os").path.exists("runs/T2/resume.pt"))
PY
tail -n 1 tmp/T1.log tmp/T2.log; rm -rf runs/T1* runs/T2*
