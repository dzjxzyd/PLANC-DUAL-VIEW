"""P row of plan C against plans A and B, run by run: compare_p.py FILE [TAG]   (on Sonic)"""
import glob, json, os, sys
import numpy as np, pandas as pd
R = "/home/people/duz/project/peptide-llm/"; reg = lambda d: d.endswith(("_mic", "_hc50"))
c = pd.read_csv(sys.argv[1]); c = c[(c.model_tag == "PepBERT-large-UniParc") & c.metric.isin(["roc-auc", "mae"])]
C = {(r.dataset, int(r.run_seed) - 42): r.value * (100 if r.metric == "roc-auc" else 1) for r in c.itertuples()}
A = {}; B = {}
for f in glob.glob(R + "PEPLM-V3-A/results/ft/PepBERT-large-UniParc__letters__exact/*.json"):
    j = json.load(open(f)); d, k = os.path.basename(f)[:-5].rsplit("__", 1); t = j["results"][0]["test"]; A[d, int(k)] = t["mae"] if reg(d) else 100 * t["roc-auc"]
for f in glob.glob(R + "results-PLANB-ALIGN/runs/P/*.json"):
    j = json.load(open(f)); t = j["test"]; B[j["dataset"], int(j["fold_seed"])] = t["mae"] if reg(j["dataset"]) else 100 * t["roc-auc"]
for n, X in (("A", A), ("B", B)):
    for g, lim in (("AUC", 0.5), ("MAE", 0.01)):
        s = [q for q in C if q in X and reg(q[0]) == (g == "MAE")]
        if s:
            d = np.array([C[q] - X[q] for q in s]); print(f"against plan {n}, {g}: {len(s)} runs, mean {d.mean():+.4f}, median |d| {np.median(abs(d)):.4f}, largest {abs(d).max():.4f} at {s[int(abs(d).argmax())]}, within {lim}: {(abs(d) <= lim).sum()}/{len(s)}")
