"""After P1: how large are the differences between versions next to the spread between two pretraining seeds of the SAME version?
The verdict line of the evaluation rules (0.5 AUC, 0.01 MAE) stays as it is; this only says which verdicts one seed can carry.   -> results/diag_extra/noise.md"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import CLS, NC, REG, load, pairs, verdict

GROUPS = (("natural classification", CLS, 0.5, "AUC", 2), ("natural regression", REG, 0.01, "MAE", 3), ("modified classification", NC[:2], 0.5, "AUC", 2), ("nc-cpp_pampa", NC[2:], 0.01, "MAE", 3))
d = load()
mode = lambda arm, g: "smiles_full" if arm == "A2" else "letters" if "natural" in g else "mixed"
mean = lambda arm, s, g, ds: d[(d.arm == arm) & (d.pre == s) & (d.input_mode == mode(arm, g)) & d.dataset.isin(ds)].groupby("dataset").value.mean().mean()
L = ["# Differences between versions next to the spread between pretraining seeds\n", "Spread = standard deviation between two pretraining seeds of one version, pooled over A0, A5 and A5nat (three pairs, so itself only a rough number).\n",
     "| group | seed 1 − seed 0: A0, A5, A5nat | spread | line of the rules | uncertainty of a difference, one seed each | two seeds each |", "|---|---|---|---|---|---|"]
sd = {}
for g, ds, line, unit, k in GROUPS:
    x = [mean(a, "1", g, ds) - mean(a, "0", g, ds) for a in ("A0", "A5", "A5nat")]
    sd[g] = float(np.sqrt(np.mean(np.square(x)) / 2))
    L.append(f"| {g} | " + ", ".join(f"{v:+.{k}f}" for v in x) + f" | {sd[g]:.{k}f} {unit} | {line} | ±{sd[g] * 2 ** .5:.{k}f} | ±{sd[g]:.{k}f} |")
e3 = {os.path.basename(f)[4:-5]: json.load(open(f))["r2_mean"] for f in glob.glob("results/diag/e3__*.json")}
x = [e3[f"{a}_s1__mixed"] - e3[f"{a}_s0__mixed"] for a in ("A0", "A5", "A5nat")]
sd["E3"] = float(np.sqrt(np.mean(np.square(x)) / 2))
L.append("| E3 (R²) | " + ", ".join(f"{v:+.3f}" for v in x) + f" | {sd['E3']:.3f} | – | ±{sd['E3'] * 2 ** .5:.3f} | ±{sd['E3']:.3f} |")
L += ["\nPositive = first version better. z = difference / uncertainty; below about 2 the seeds of P1 cannot tell the two versions apart.\n", "| pair | group | difference | verdict by the rules | z |", "|---|---|---|---|---|"]
for a, b in (("A1", "A0"), ("A3", "A1"), ("A4", "A3"), ("A5", "A4"), ("A5", "A0"), ("A5", "A5nat"), ("A5", "A5nograft"), ("A2", "A5"), ("A2", "A4")):
    for g, ds, line, unit, k in GROUPS:
        p = pairs(d, (a, mode(a, g)), (b, mode(b, g)), ds)
        v, m, same, n = verdict(p, line)
        seeds = p.index.get_level_values("pre").nunique()
        L.append(f"| {a} − {b} | {g} | {m:+.{k}f} {unit} | {v} ({same}/{n} sets) | {m / (sd[g] * (2 / seeds) ** .5):+.1f} |")
    ta, tb = (lambda t: "smiles_full" if t == "A2" else "mixed")(a), (lambda t: "smiles_full" if t == "A2" else "mixed")(b)
    S = [s for s in "01" if f"{a}_s{s}__{ta}" in e3 and f"{b}_s{s}__{tb}" in e3]
    m = np.mean([e3[f"{a}_s{s}__{ta}"] - e3[f"{b}_s{s}__{tb}"] for s in S])
    L.append(f"| {a} − {b} | E3 (R²) | {m:+.3f} | – | {m / (sd['E3'] * (2 / len(S)) ** .5):+.1f} |")
P = lambda ds: d[(d.model_tag == "PepBERT-large-UniParc") & (d.input_mode == "letters") & d.dataset.isin(ds)].groupby("dataset").value.mean().mean()
L += ["\n| mean over the Q10 natural sets | 5 classification (AUC) | 2 regression (MAE) |", "|---|---|---|", f"| published PepBERT-large | {P(CLS):.2f} | {P(REG):.4f} |"]
for a, s in (("A0", "0"), ("A0", "1"), ("A1", "0"), ("A2", "0"), ("A3", "0"), ("A4", "0"), ("A5", "0"), ("A5", "1"), ("A5nat", "0"), ("A5nat", "1"), ("A5nograft", "0")):
    L.append(f"| {a}_s{s}{' (all SMILES)' if a == 'A2' else ''} | {mean(a, s, 'natural classification', CLS):.2f} | {mean(a, s, 'natural regression', REG):.4f} |")
open("results/diag_extra/noise.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
