#!/bin/bash
# full-scale settings of train_c.py on the GPU box, run in p2code, outside the multi-process service (a crash must not touch the running round):
# full natural pool, weights in between, interrupted run = uninterrupted run, over-fitting rule with blocks
source /workspace/planc/scripts/env.sh; export CUDA_MPS_PIPE_DIRECTORY=/tmp/no-mps; C=p2code/code; rm -rf runs/T3* runs/T4*
python - <<'PY'
import json, random, sys
sys.path.insert(0, "p2code/code"); sys.path.insert(0, "p2code/scripts")
import make_configs_p2 as K, train_c as T
c = json.load(open("configs/A6_s0.json")); c.update(K.CHANGES, warmup=50, log_every=50, valid_every=100, keep_every=200, steps=300, rule_window=1)
for n in ("T3", "T4"): json.dump(dict(c, name=n), open(f"tmp/{n}.json", "w"))
# the rule: old expression for k=1; blocks for k=15; how often would noise alone trigger it in 461 validations?
rnd = random.Random(0)
for _ in range(3000):
    n = rnd.randint(1, 9); m, t = [rnd.random() for _ in range(n)], [rnd.random() for _ in range(n)]; since = rnd.choice((2000, 3000, 4000, 9000))
    assert T.overfits(m, t, since, 1000) == (len(m) > 3 and since > 3000 and m[-1] > m[-2] > m[-3] > m[-4] and t[-1] < t[-4])
up = [i // 15 * 0.1 for i in range(60)]; down = [9 - i // 15 for i in range(60)]
assert T.overfits(up, down, 60000, 1000, 15) and not T.overfits(up[:59], down[:59], 59000, 1000, 15) and not T.overfits(up, down, 45000, 1000, 15) and not T.overfits(up, up, 60000, 1000, 15)
for k in (1, 15):
    hits = []
    for _ in range(100):
        m, t, last, h = [], [], 0, 0
        for i in range(1, 462):
            m.append(5.0 - i * 0.0005 + rnd.gauss(0, 0.01)); t.append(5.0 - i * 0.0005 + rnd.gauss(0, 0.01))        # both still falling: the rule should stay quiet
            if T.overfits(m, t, i * 1000 - last, 1000, k): h += 1; last = i * 1000
        hits.append(h)
    print(f"rule with blocks of {k}: {sum(hits) / 100:.1f} false alarms per full run on a falling curve with noise")
PY
python $C/train_c.py --config tmp/T3.json --workers 3 > tmp/T3.log 2>&1 &
python $C/train_c.py --config tmp/T4.json --workers 3 > tmp/T4.log 2>&1 & p=$!
until [ -s runs/T4/valid.jsonl ] && [ -e runs/T4/resume.pt ]; do kill -0 $p 2>/dev/null || break; sleep 0.3; done; sleep 1; pkill -9 -P $p; kill -9 $p; sleep 1
python $C/train_c.py --config tmp/T4.json --workers 3 >> tmp/T4.log 2>&1; wait
python - <<'PY'
import json, sys, torch
sys.path.insert(0, "p2code/code")
r = {n: {x["step"]: x for x in map(json.loads, open(f"runs/{n}/log.jsonl")) if "total" in x} for n in ("T3", "T4")}
print("total loss, uninterrupted against interrupted:", *[(s, r["T3"][s]["total"], r["T4"][s]["total"]) for s in (150, 200, 250, 300)])
print("config:", {k: v for k, v in json.load(open("runs/T3/config.json")).items() if k in ("quota", "natural_pool", "n_modified", "monomers", "parameters", "index")})
a, b = torch.load("runs/T3.pt"), torch.load("runs/T3/step_200.pt")
print("final:", len(a["model"]), "tensors, chem_scale", "chem_scale" in a, "| step 200 kept:", b["model"].keys() == a["model"].keys(), "| resume file removed:", not __import__("os").path.exists("runs/T4/resume.pt"))
import chem_input as CI, hybrid_peptide_tokenizer as H, dual_view as V
tk = H.HybridPeptideTokenizer.load("p2code/code/plan_c_vocab.json", "third_party/HELM-BERT/data/monomer_library/helm_monomer_library.csv")
mk, enc = CI.load("runs/T4.pt", tk); vb = mk(tk, n_variants=1); v = vb.build(V.slots_from_helm(tk, "PEPTIDE1{A.[dF].[Nle].K}$$$$")); m = enc(vb)
print("evaluation code reads it:", m(*V.collate([v], tk.vocab["<pad>"]))[0].shape, "new layer in use:", bool(m.chem_in.weight.abs().sum() > 0))
PY
tail -n 1 tmp/T3.log tmp/T4.log; rm -rf runs/T3* runs/T4*
