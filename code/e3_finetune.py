"""EXPLORATORY, not part of any criterion: the ten splits of E3 (test peptides contain monomers that occur in no training peptide), but the encoder is fine-tuned
as in PepBenchmark instead of being frozen in front of a forest. The forest cannot use mixed (dense) vectors well (e3_where.py), fine-tuning does not have that limit.

    python e3_finetune.py --ckpt runs/A6_s0.pt --tag A6_s0 --mode mixed [--unk-nonmacro] [--splits 0,1]     -> one line per split in results/diag_extra/e3_finetune.csv

Settings of the "exact" protocol; a random tenth of the training peptides is the validation set for early stopping (the split file has none), the same for all versions.
References on the same splits, fitted on all training peptides: Morgan counts + forest 0.450, chemistry numbers + forest 0.486.
"""
import argparse
import csv
import fcntl
import os
import random
import shutil
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chem_input as CI
import diag_eval as E
import dual_view as V
import hybrid_peptide_tokenizer as H
import pepbench_eval as P

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True)
p.add_argument("--tag", required=True)
p.add_argument("--mode", default="mixed", choices=["mixed", "smiles_full"])
p.add_argument("--unk-nonmacro", dest="unk", action="store_true")
p.add_argument("--splits", default="0,1,2,3,4,5,6,7,8,9")
p.add_argument("--helmbert", default="third_party/HELM-BERT")
p.add_argument("--pepbench", default="third_party/PepBenchmark")
p.add_argument("--tmp", default="/dev/shm/planc_e3ft")
p.add_argument("--out", default="results/diag_extra/e3_finetune.csv")
a = p.parse_args()
a.epochs, a.lr, a.bf16 = 50, 5e-5, False
from transformers import EarlyStoppingCallback, Trainer

tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv")
builder, make = CI.load(a.ckpt, tk)
vb = builder(tk, n_variants=1)
d, cols, _ = E.splits()
y, enc = d.PAMPA.to_numpy(dtype=np.float64), P.encode(vb, [V.slots_from_helm(tk, h) for h in d.HELM], a.mode, a.unk)
caps, col = [vb.v[t] for t in ("<N_H>", "<C_OH>", "<chain>")], P.make_collator(vb.v["<pad>"], True)
have = {(r["tag"], r["mode"], r["split"]) for r in csv.DictReader(open(a.out))} if os.path.exists(a.out) else set()
for k in a.splits.split(","):
    if (a.tag, a.mode, k) in have:
        continue
    seed, c = 42 + int(k), d[cols[int(k)]]
    tr, te = np.flatnonzero(c == "train"), np.flatnonzero(c == "test")
    tr = np.random.default_rng(int(k)).permutation(tr)                   # the same validation peptides for every version
    va, tr = np.sort(tr[: len(tr) // 10]), np.sort(tr[len(tr) // 10:])
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed), torch.cuda.manual_seed_all(seed)
    tmp = f"{a.tmp}/{a.tag}_{a.mode}_{k}"
    t = Trainer(model=P.ForPepBench(make(vb), caps, 1), args=P.training_args(tmp, seed, a), data_collator=col, train_dataset=P.Rows(enc, y, tr, True), eval_dataset=P.Rows(enc, y, va, True),
                callbacks=[EarlyStoppingCallback(early_stopping_patience=5)])
    t.train()
    s = P.score(y[te], np.asarray(t.predict(P.Rows(enc, y, te, True)).predictions), True)
    v = P.score(y[va], np.asarray(t.predict(P.Rows(enc, y, va, True)).predictions), True)
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.writer(f)
        if f.seek(0, 2) == 0:
            w.writerow("tag mode split r2 mae r2_valid mae_valid".split())
        w.writerow([a.tag, a.mode, k] + [round(float(x), 5) for x in (s["r2"], s["mae"], v["r2"], v["mae"])])
    print(a.tag, a.mode, k, "R2 test", round(s["r2"], 3), "valid", round(v["r2"], 3), flush=True)
