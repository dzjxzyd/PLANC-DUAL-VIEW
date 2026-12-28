"""P1 report: criteria G1-G6 (section 10, written down before any run), Q10 table, E3, E4.   python summary.py  -> results/summary.md

"Difference" follows section 11 of the evaluation rules: the mean paired difference over a group exceeds 0.5 AUC points or 0.01 MAE and most data
sets of the group point the same way. Pairs share the pretraining seed, the fine-tuning seed and the split.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

CLS = "nonfouling antiviral antiparasitic hemolytic toxicity".split()
REG = "antimicrobial_E_coli_mic hemolytic_hc50".split()
NC = "nc-antibacterial nc-hemolytic nc-cpp_pampa".split()
ARMS = "A0 A1 A2 A3 A4 A5 A5nat A5nograft A5lro".split()
lower_better = lambda ds: ds in REG + ["nc-cpp_pampa"]


def load(path="results/pepbench_long.csv"):
    d = pd.read_csv(path)
    d = d[(d.protocol == "exact") & d.metric.isin(["roc-auc", "mae"])].drop_duplicates(["model_tag", "input_mode", "dataset", "run_seed"], keep="last").copy()
    d.loc[d.metric == "roc-auc", "value"] *= 100
    d["arm"], d["pre"] = d.model_tag.str.rsplit("_s", n=1).str[0], d.model_tag.str.extract(r"_s(\d+)$")[0]
    return d


def pairs(d, a, b, sets):
    """a, b = (arm, input mode) -> improvement of a over b (positive = a better), indexed by data set, pretraining seed, fine-tuning seed"""
    g = lambda x: d[(d.arm == x[0]) & (d.input_mode == x[1]) & d.dataset.isin(sets)].set_index(["dataset", "pre", "run_seed"]).value
    x = (g(a) - g(b)).dropna()
    return x * np.where([lower_better(i[0]) for i in x.index], -1, 1)


def verdict(x, line):
    if x.empty:
        return "no data", np.nan, 0, 0
    m = x.groupby("dataset").mean()
    same = int((np.sign(m) == np.sign(m.mean())).sum())
    v = "no resolvable difference" if abs(m.mean()) <= line or same <= len(m) / 2 else "better" if m.mean() > 0 else "worse"
    return v, float(m.mean()), same, len(m)


def compare(d, a, b, out):
    for name, sets, line, unit in (("natural classification", CLS, 0.5, "AUC"), ("natural regression", REG, 0.01, "MAE"), ("modified classification", NC[:2], 0.5, "AUC"), ("nc-cpp_pampa", NC[2:], 0.01, "MAE")):
        ma, mb = ("letters", "letters") if "natural" in name else ("mixed", "mixed")
        x = pairs(d, (a, ma), (b, mb), sets)
        if len(x):
            v, m, same, n = verdict(x, line)
            s = x.groupby(["pre", "run_seed"]).mean()
            out.append(f"| {a} − {b} | {name} | {m:+.3f} {unit} | {s.std(ddof=0):.3f} | {same}/{n} | {int((np.sign(s) == np.sign(m)).sum())}/{len(s)} | {v} |")


def main():
    d, L = load(), ["# Plan C, P1 (small-scale comparison)\n"]
    js = lambda p: {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(p))}
    diag = js("results/diag/*.json")
    val = {n: [json.loads(x) for x in open(f"runs/{n}/valid.jsonl")] for n in (os.path.basename(p)[:-3] for p in sorted(glob.glob("runs/*_s?.pt")))}
    last = {n: [x for x in v if "natural" in x][-1] for n, v in val.items()}
    L += ["## Criteria\n", "| | criterion | result | passed |", "|---|---|---|---|"]
    ok = lambda b: "yes" if b else "**NO**"
    g1 = {n: last[n]["natural"]["res_A"] for n in last if n.startswith("A0_")}
    if g1:
        t = ", ".join("%s %.3f" % kv for kv in g1.items())
        L.append(f"| G1 | A0: masked-residue validation loss on natural peptides in 2.65–2.85 | {t} | {ok(all(2.65 <= v <= 2.85 for v in g1.values()))} |")
    (v1, m1, s1, n1), (v2, m2, s2, n2) = (verdict(pairs(d, ("A5", "letters"), ("A0", "letters"), s), t) for s, t in ((CLS, 0.5), (REG, 0.01)))
    L.append(f"| G2 | A5 letters not worse than A0 on the 7 natural sets | 5 classification {m1:+.2f} AUC ({v1}, {s1}/{n1} sets); 2 regression {m2:+.3f} MAE ({v2}, {s2}/{n2} sets) | {ok('worse' not in (v1, v2) and 'no data' not in (v1, v2))} |")
    e4 = {k[4:]: r for k, r in diag.items() if k.startswith("e4__")}
    a5 = {k: r for k, r in e4.items() if k.startswith("A5_s")}
    if a5:
        t = ", ".join("%s %.0f %%, median rank %.0f" % (k, 100 * r["top10"], r["median_rank"]) for k, r in a5.items())
        L.append(f"| G3 | A5: right structure among the first 10 of 3,099 for at least 50 % of the 79 unseen monomers | {t} | {ok(all(r['top10'] >= 0.5 for r in a5.values()))} |")
    e3 = {k[4:]: r for k, r in diag.items() if k.startswith("e3__")}
    p = [(f"A5_s{s}__mixed", f"A0_s{s}__mixed") for s in (0, 1) if f"A5_s{s}__mixed" in e3 and f"A0_s{s}__mixed" in e3]
    if p:
        x = np.mean([np.array(e3[a]["r2"]) - np.array(e3[b]["r2"]) for a, b in p], 0)
        r = np.mean([e3[a]["r2_mean"] for a, _ in p])
        L.append(f"| G4 | E3: A5 − A0 above 0 on average, at least 8 of 10 splits, A5 mean R² above 0.450 | {x.mean():+.3f}, {int((x > 0).sum())}/10 splits, R² {r:.3f} | {ok(x.mean() > 0 and (x > 0).sum() >= 8 and r > 0.45)} |")
    x = pairs(d, ("A5", "letters"), ("A5", "letters_to_smiles"), CLS)
    if len(x):
        m = x.groupby("dataset").mean()
        t = ", ".join("%s %.2f" % kv for kv in m.items())
        L.append(f"| G5 | A5 fine-tuned on letters loses at most 1 point when the test set is written as SMILES (5 classification sets) | loss {m.mean():.2f} AUC ({t}) | {ok(m.mean() <= 1)} |")
    x = pairs(d, ("A5", "mixed"), ("A5nat", "mixed"), ["nc-cpp_pampa"])
    if len(x):
        s = x.groupby("run_seed").mean()
        L.append(f"| G6 | nc-cpp_pampa, mixed: MAE of A5 at least 0.01 below A5-natural, at least 4 of 5 seeds | {s.mean():+.4f} lower, {int((s > 0).sum())}/5 seeds | {ok(s.mean() >= 0.01 and (s > 0).sum() >= 4)} |")
    L += ["\n## Paired comparisons (positive = first one better)\n", "| pair | group | mean difference | sd over seeds | sets in that direction | seeds in that direction | verdict |", "|---|---|---|---|---|---|---|"]
    for a, b in (("A1", "A0"), ("A3", "A1"), ("A4", "A3"), ("A5", "A4"), ("A5", "A0"), ("A5", "A5nat"), ("A5", "A5nograft"), ("A5", "A5lro")):
        compare(d, a, b, L)
    for name, mode, sets in (("one token per residue (letters), 7 natural sets", "letters", CLS + REG), ("same models, test set written as SMILES", "letters_to_smiles", CLS + REG), ("mixed writing, 3 modified sets", "mixed", NC), ("everything as SMILES", "smiles_full", CLS + REG + NC)):
        q = d[(d.input_mode == mode) & d.dataset.isin(sets) & (d.arm.isin(ARMS) | (d.model_tag == "PepBERT-large-UniParc"))]
        if mode == "letters_to_smiles":
            q = q[~q.arm.isin(["A0", "A1"])]                              # never saw a natural residue as SMILES: meaningless (section 9.3)
        if q.empty:
            continue
        cols = [s for s in sets if s in set(q.dataset)]
        L += [f"\n## Q10: {name}\n", "| model | " + " | ".join(cols) + " | runs |", "|---" * (len(cols) + 2) + "|"]
        for tag in sorted(q.model_tag.unique(), key=lambda t: (ARMS.index(t.rsplit("_s", 1)[0]) if t.rsplit("_s", 1)[0] in ARMS else -1, t)):
            r = [q[(q.model_tag == tag) & (q.dataset == c)].value for c in cols]
            cell = lambda v, k: f"{v.mean():.{k}f}±{v.std(ddof=0):.{k}f}" if len(v) else "–"
            L.append(f"| {tag} | " + " | ".join(cell(v, 3 if lower_better(c) else 1) for v, c in zip(r, cols)) + " | " + "/".join(str(len(v)) for v in r) + " |")
    L += ["\n## E3: PAMPA with held-out monomers, frozen encoder + extra trees, R² over 10 splits\n", "| model | mean ± sd | per split |", "|---|---|---|"]
    L += ["| %s | %.3f±%.3f | %s |" % (k, r["r2_mean"], r["r2_sd"], ", ".join("%.2f" % x for x in r["r2"])) for k, r in e3.items()]
    L += ["\n## E4: 79 unseen monomers written as SMILES, rank of the right structure among 3,099 (chance: median about 1,550)\n", "| model | first | first 10 | median rank | mean cosine |", "|---|---|---|---|---|"]
    L += [f"| {k} | {100 * r['top1']:.0f} % | {100 * r['top10']:.0f} % | {r['median_rank']:.0f} | {r['cos']:.2f} |" for k, r in e4.items()]
    for k, r in diag.items():
        if k.startswith("fkt__"):
            L += [f"\nResidues never written as SMILES in training ({k[5:]}): share recognised as the right letter: " + "; ".join(f"{a} {b if isinstance(b, dict) else round(b, 3)}" for a, b in r.items())]
    L += ["\n## Pretraining\n", "| run | natural: masked residue, letters view | natural: masked residue, mixed view | modified: total | hours | events |", "|---|---|---|---|---|---|"]
    for n, v in last.items():
        f = json.load(open(f"runs/{n}/finished.json"))
        L.append(f"| {n} | {v['natural'].get('res_A', float('nan')):.3f} | {v['natural'].get('res_B', float('nan')):.3f} | {v['modified']['total']:.2f} | {f['hours']:.2f} | {'; '.join(f['events']) or '–'} |")
    open("results/summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
