"""Verdict on the three alignment checks (evaluation rules, section 4) -> results/align/summary.md"""
import json
import os

import numpy as np
import pandas as pd

PAPER = {"nonfouling": (77.3, 1.3), "antiviral": (86.0, 1.1), "antimicrobial_E_coli_mic": (0.539, 0.023), "nc-cpp_pampa": (0.649, 0.006)}


def five(folder, kind, ds):
    r = [json.load(open(f"results/align/{folder}/{kind}__{ds}__{k}.json"))["test"] for k in range(5)]
    return np.array([x["mae"] if ds.endswith(("mic", "pampa")) else 100 * x["roc-auc"] for x in r])


def own(f, ds):
    d = pd.read_csv(f"results/align/{f}.csv")
    d = d[(d.dataset == ds) & (d.metric == ("mae" if ds.endswith("mic") else "roc-auc"))].sort_values("run_seed")
    assert d.run_seed.tolist() == [42, 43, 44, 45, 46], (f, ds, d.run_seed.tolist())
    return d.value.to_numpy() * (1 if ds.endswith("mic") else 100)


L, good = ["# Alignment checks (evaluation rules, section 4)\n", "## 1 and 3: PepBenchmark's own runners against the paper\n", "| data set | paper | here, mean ± sd | five splits | within one sd of the paper |", "|---|---|---|---|---|"], []
for ds, (m, s) in PAPER.items():
    v = five("official", "rf" if ds.startswith("nc-") else "esm", ds)
    good.append(bool(abs(v.mean() - m) <= s))
    L.append(f"| {ds} | {m}±{s} | {v.mean():.3f}±{v.std():.3f} | {', '.join(f'{x:.3f}' for x in v)} | {'yes' if good[-1] else 'NO'} |")
L += ["\n## 2: our evaluation code against the official runner, ESM2-8M, seed by seed\n", "| data set | GPU kernels | difference per seed | largest | limit | passed |", "|---|---|---|---|---|---|"]
for ds in list(PAPER)[:3]:
    lim = 0.01 if ds.endswith("mic") else 0.5
    for name, a, b in (("default", "own", "official"), ("deterministic", "own_det", "official_det")):
        x = own(a, ds) - five(b, "esm", ds)
        if name == "default":
            good.append(bool(abs(x).max() <= lim))
        L.append(f"| {ds} | {name} | {', '.join(f'{q:+.4f}' for q in x)} | {abs(x).max():.4f} | {lim} | {'yes' if abs(x).max() <= lim else 'NO'} |")
L.append(f"\n**{'ALL PASSED' if all(good) else 'NOT ALL PASSED'}** (default kernels decide)")
open("results/align/summary.md", "w").write("\n".join(L) + "\n")
json.dump(dict(passed=all(good)), open("results/align/verdict.json", "w"))
print("\n".join(L))
