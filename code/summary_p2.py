"""Report of the full-scale run; questions F1-F5 and the meaning of "difference" are those of results/P2_plan.md, written before any result.
python summary_p2.py [version]  -> results/P2_summary.md

Difference = mean paired difference (same split, same fine-tuning seed) that exceeds 0.5 AUC or 0.01 MAE, has the same sign on most data sets of the group, and
exceeds 2.2 x spread x sqrt(1/seeds + 1/seeds); spread between pretraining seeds from the small round (summary_b.py), one pretraining seed here."""
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import summary_b as B
from summary import CLS, NC, REG, lower_better

CLS22 = ("ace_inhibitory allergen antiaging antibacterial anticancer antidiabetic antifungal antiinflamatory antimicrobial antioxidant antiparasitic antiviral bbp cpp "
         "dppiv_inhibitors hemolytic neuropeptide neurotoxin nonfouling quorum_sensing toxicity ttca").split()
REG4 = "antimicrobial_E_coli_mic antimicrobial_P_aeruginosa_mic antimicrobial_S_aureus_mic hemolytic_hc50".split()
NC4 = "nc-antibacterial nc-antifungal nc-antimicrobial nc-hemolytic".split()
FULL = {"natural classification": CLS22, "natural regression": REG4, "modified classification": NC4, "nc-cpp_pampa": ["nc-cpp_pampa"]}
SMALL = {"natural classification": CLS, "natural regression": REG, "modified classification": NC[:2], "nc-cpp_pampa": NC[2:]}
worse_if_higher = lambda ds: lower_better(ds) or ds in REG4


def main():
    v = sys.argv[1] if len(sys.argv) > 1 else json.load(open("results/P1b_choice.json"))["version"]
    R = B.Results()
    d = pd.read_csv("results/pepbench_long.csv")
    d = d[(d.protocol == "exact") & d.metric.isin(["roc-auc", "mae"])].drop_duplicates(["model_tag", "input_mode", "dataset", "run_seed"], keep="last").copy()
    d.loc[d.metric == "roc-auc", "value"] *= 100
    S = {k: g.set_index("run_seed").value for k, g in d.groupby(["model_tag", "input_mode", "dataset"])}      # (model, writing, data set) -> five values
    ref = pd.read_csv("results/diag_extra/forest_ref.csv")
    S |= {("forest", "numbers", k): g.set_index("run_seed").value for k, g in ref.groupby("dataset")}
    paper = pd.read_csv(f"{HERE}/paper_baselines.csv").set_index(["model", "dataset"])["mean"]
    own = lambda t: lambda ds: (t, "smiles_full" if v == "A2" and t.startswith("A2") else "mixed" if ds.startswith("nc-") else "letters", ds)
    chosen, a0, pep = own(f"{v}_full_s0"), own("A0_full_s0"), lambda ds: ("PepBERT-large-UniParc", "letters", ds)
    writing = lambda t, m: lambda ds: (t, m, ds)
    L = [f"# Plan C, full-scale training (P2): {v} ({B.NAMES[v]}) and the control A0\n", "Questions and rules: `P2_plan.md`, fixed before the runs.\n"]
    sign = lambda ds: -1 if worse_if_higher(ds) else 1

    def mean(f, sets):
        x = [S[f(ds)].mean() for ds in sets if f(ds) in S and len(S[f(ds)]) == 5]
        return float(np.mean(x)) if len(x) == len(sets) else None

    def compare(f, g, group, sets, seeds=(1, 1)):
        """f, g: functions data set -> series over the five splits, or a number (paper)"""
        by = {}
        for ds in sets:
            x, y = f(ds), g(ds)
            if x is None or y is None:
                return None
            by[ds] = sign(ds) * float((x - y).mean() if isinstance(x, pd.Series) else x - y)
        m, line, unit, k = float(np.mean(list(by.values()))), *B.GROUPS[group][1:]
        need = B.FACTOR * R.spread[group] * (1 / seeds[0] + 1 / seeds[1]) ** 0.5
        same = sum(np.sign(x) == np.sign(m) for x in by.values())
        rules = abs(m) > line and same > len(by) / 2
        verdict = "no difference" if not rules or abs(m) <= need else "better" if m > 0 else "worse"
        return f"{m:+.{k}f} {unit} | {need:.{k}f} | {same}/{len(by)} | {verdict}{' (above the line of the rules, but within the scatter of the seeds)' if rules and verdict == 'no difference' else ''}"

    get = lambda f: lambda ds: S.get(f(ds))
    small = lambda ds: (lambda x: sum(x) / len(x) if x else None)([S[t] for s in "012" if (t := own(f"{v}_s{s}")(ds)) in S])
    n_small = len(R.seeds(v, "nc-cpp_pampa"))
    e3 = lambda t: R.e3.get(f"{t}__{'smiles_full' if t.startswith('A2') else 'mixed'}")
    L += ["## Questions (positive = the full-scale version is better)\n", "| | compared with | group | difference | needed because of the seeds | sets in that direction | verdict |", "|---|---|---|---|---|---|---|"]
    for q, name, g, sets, seeds in (("F1", "published PepBERT-large", get(pep), FULL, (1, 1)), ("F2", "full-scale A0", get(a0), FULL, (1, 1)), ("F3", "random forest of the paper", lambda ds: float(paper["RF", ds]), FULL, (1, 1)),
                                    ("F3", "chemistry numbers + extra trees", get(writing("forest", "numbers")), FULL, (1, 1)), ("F4", f"small-scale {v}, {n_small} seeds, Q10 sets", small, SMALL, (1, max(1, n_small)))):
        for group, ds in sets.items():
            f = get(chosen) if name != "random forest of the paper" else lambda x: float(S[chosen(x)].mean()) if chosen(x) in S else None
            c = compare(f, g, group, ds, seeds)
            if c:
                L.append(f"| {q} | {name} | {group} ({len(ds)}) | {c} |")
    x, y = e3(f"{v}_full_s0"), e3("A0_full_s0")
    if x and y:
        q = np.array(x["r2"]) - np.array(y["r2"])
        L.append(f"\nF5, E3 (unseen monomers, frozen encoder): R² {x['r2_mean']:.3f} against 0.450 for Morgan fingerprints: {'above' if x['r2_mean'] > 0.45 else 'not above'}; minus full-scale A0 {q.mean():+.3f}, {int((q > 0).sum())}/10 splits; small-scale {v}: {np.mean(list(R.seeds(v, 'E3').values())):.3f}.")
    ov = pd.read_csv("results/overlap_natural.csv").set_index("dataset").test_in_full
    models = [("paper: random forest", lambda ds: paper.get(("RF", ds))), ("paper: ChemBERTa", lambda ds: paper.get(("ChemBERTa", ds))), ("paper: PeptideCLM", lambda ds: paper.get(("PeptideCLM", ds))),
              ("paper: ESM2-8M", lambda ds: paper.get(("ESM2-8M", ds))), ("paper: ESM2-150M-F", lambda ds: paper.get(("ESM2-150M-F", ds)))]
    ours = [("chemistry numbers + extra trees", writing("forest", "numbers")), ("any modification = positive", writing("rule_any_modification", "rule")), ("PepBERT-large, letters", pep), ("A0 full", a0), (f"{v} full", chosen)]
    if v in ("A4", "A6"):
        ours += [(f"{v} full, everything as SMILES", writing(f"{v}_full_s0", "smiles_full")), (f"{v} full, tuned on letters, tested as SMILES", writing(f"{v}_full_s0", "letters_to_smiles"))]
    dec = lambda ds: 3 if worse_if_higher(ds) else 1
    L += ["\n## Means of the groups\n", "| model | 22 natural classification, AUC ↑ | 4 natural regression, MAE ↓ | 4 modified classification, AUC ↑ | nc-cpp_pampa, MAE ↓ |", "|---|---|---|---|---|"]
    for name, f in models:
        c = [np.mean([f(ds) for ds in s]) if all(f(ds) is not None for ds in s) else None for s in FULL.values()]
        L.append(f"| {name} | " + " | ".join("–" if x is None else f"{x:.{dec(s[0])}f}" for x, s in zip(c, FULL.values())) + " |")
    for name, f in ours:
        L.append(f"| {name} | " + " | ".join("–" if (x := mean(f, s)) is None else f"{x:.{dec(s[0])}f}" for s in FULL.values()) + " |")
    L += ["\n## Every data set (mean ± sd over the five splits)\n", "| data set | test peptides also in the pretraining corpus | " + " | ".join(n for n, _ in models + ours) + " |", "|---" * (2 + len(models + ours)) + "|"]
    for s in FULL.values():
        for ds in s:
            c = ["–" if f(ds) is None else f"{f(ds):.{dec(ds)}f}" for _, f in models]
            c += ["–" if f(ds) not in S else f"{S[f(ds)].mean():.{dec(ds)}f}±{S[f(ds)].std(ddof=0):.{dec(ds)}f}" for _, f in ours]
            L.append(f"| {ds} | {f'{100 * ov[ds]:.0f} %' if ds in ov else '–'} | " + " | ".join(c) + " |")
    L += ["\n## E3 per split\n", "| model | mean ± sd | per split |", "|---|---|---|"]
    L += ["| %s | %.3f±%.3f | %s |" % (k, r["r2_mean"], r["r2_sd"], ", ".join("%.2f" % x for x in r["r2"])) for k, r in sorted(R.e3.items()) if "_full_" in k or k in ("morgan", "monomer_counts")]
    L += ["\n## Pretraining\n", "| run | natural: masked residue, letters view | mixed view | modified: total | hours | events |", "|---|---|---|---|---|---|"]
    for n in ("A0_s0", "A0_full_s0", f"{v}_s0", f"{v}_full_s0"):
        if os.path.exists(f"runs/{n}/finished.json"):
            x, e = [json.loads(q) for q in open(f"runs/{n}/valid.jsonl")], json.load(open(f"runs/{n}/finished.json"))
            x = [q for q in x if "natural" in q][-1]
            L.append(f"| {n} | {x['natural'].get('res_A', float('nan')):.3f} | {x['natural'].get('res_B', float('nan')):.3f} | {x['modified']['total']:.2f} | {e['hours']:.2f} | {'; '.join(e['events']) or '–'} |")
    open("results/P2_summary.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
