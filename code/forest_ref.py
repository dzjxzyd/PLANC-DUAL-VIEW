"""EXPLORATORY reference, no criterion depends on it: the chemistry numbers of the residues without any trained model, on all 31 sets.
Average of the 532 numbers over the residues -> ExtraTrees(200, max_features=0.2), the predictor of E3, fitted on the training part of the same five splits.

    nice -n 19 python forest_ref.py --jobs 24     -> results/diag_extra/forest_ref.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chem_input as CI
import pepbench_eval as P

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/PepBenchData/PepBenchData-50")
p.add_argument("--helmbert", default="third_party/HELM-BERT")
p.add_argument("--jobs", type=int, default=24)
p.add_argument("--sets", default="all")
a = p.parse_args()
tk, tk_nc = P.tokenizers(a)
scale, out = json.load(open("data/compiled_all/chem_scale.json")), []
for ds in P.SETS[a.sets]:
    slots, y, folds, _ = P.load_dataset(a.data, ds, tk, tk_nc)
    vb = CI.ChemViewBuilder(tk_nc if ds.startswith("nc-") else tk, scale, n_variants=1)
    rows = [[vb.row(s.template) for s in q if s.kind == "res"] for q in slots]
    T = vb.table().numpy()
    T[1:, :512] /= np.linalg.norm(T[1:, :512], axis=1, keepdims=True)                # as in e3_explain.py
    X = np.stack([T[r].mean(0) for r in rows])
    for rs, fs in P.SEEDS:
        tr, te = folds[fs]["train"], folds[fs]["test"]
        if P.is_reg(ds):
            m = ExtraTreesRegressor(200, max_features=0.2, random_state=rs, n_jobs=a.jobs).fit(X[tr], y[tr])
            v = P.score(y[te], m.predict(X[te]), True)["mae"]
        else:
            m = ExtraTreesClassifier(200, max_features=0.2, random_state=rs, n_jobs=a.jobs).fit(X[tr], y[tr].astype(int))
            v = 100 * P.score(y[te].astype(int), np.log(np.clip(m.predict_proba(X[te]), 1e-6, 1)), False)["roc-auc"]
        out.append(dict(dataset=ds, run_seed=rs, value=round(float(v), 4)))
    r = [o["value"] for o in out if o["dataset"] == ds]
    print(f"{ds:28s} {np.mean(r):.3f} ± {np.std(r):.3f}", flush=True)
d = pd.DataFrame(out)
d.to_csv("results/diag_extra/forest_ref.csv", index=False)
g = d.groupby("dataset").value.mean()
for n, s in list(P.GROUPS.items()) + [("Q10: 5 natural classification", P.Q10[:5]), ("Q10: 2 natural regression", P.Q10[5:7]), ("Q10: 2 modified classification", P.Q10[7:9])]:
    print(n, round(float(g[s].mean()), 3))
