"""How many test sequences of the 26 natural data sets occur letter by letter in the pretraining corpus (evaluation rules, section 9: reported, not filtered).
-> results/overlap_natural.csv, columns: share of the five test folds found in the full UniParc set and in the 2-million subset"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid_peptide_tokenizer as H
import pepbench_eval as P

ROOT, W = "data/PepBenchData/PepBenchData-50", 50
s = np.load("data/natural/seq_all.npy", mmap_mode="r")
key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, W))).ravel()
extra = np.load(f"data/natural/{sys.argv[1] if len(sys.argv) > 1 else 'extra_all.npy'}")
small = np.sort(np.concatenate([key(s[np.load("data/natural/idx_small.npy")]), key(extra)]))
full = np.sort(key(np.asarray(s)))
code = {a: i + 1 for i, a in enumerate(H.L_AA)}
rows = []
for ds in P.SETS["natural"]:
    seq = [str(x).strip() for x in pd.read_csv(f"{ROOT}/{ds}/fasta.csv", dtype=str, keep_default_na=False).feature]
    m = np.zeros((len(seq), W), np.uint8)
    for i, q in enumerate(seq):
        if len(q) <= W and all(c in code for c in q):
            m[i, : len(q)] = [code[c] for c in q]
    k, sp = key(m), json.load(open(f"{ROOT}/{ds}/hybrid_split.json"))
    hit = {n: t[np.minimum(np.searchsorted(t, k), len(t) - 1)] == k for n, t in (("small", small), ("full", full))}
    rows.append(dict(dataset=ds, n=len(seq), **{f"test_in_{n}": round(float(np.mean([h[sp[f"seed_{f}"]["test"]].mean() for f in range(5)])), 4) for n, h in hit.items()}))
d = pd.DataFrame(rows)
d.to_csv("results/overlap_natural.csv", index=False)
print(d.to_string(index=False))
