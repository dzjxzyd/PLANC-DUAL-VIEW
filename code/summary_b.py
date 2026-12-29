"""Report of the second small round; criteria, the meaning of "difference" and the rule for the full-scale version are those of results/P1b_plan.md,
written before any run.   python summary_b.py  -> results/P1b_summary.md

"Difference" = difference of the means over pretraining seeds that (1) exceeds 0.5 AUC or 0.01 MAE (no such line for E3), (2) has the same sign on most data
sets of the group, (3) exceeds 2.2 x spread x sqrt(1/seeds + 1/seeds). Spread = standard deviation between pretraining seeds of one version, pooled over all
versions with at least two seeds.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summary import CLS, NC, REG, load, lower_better

GROUPS = {"natural classification": (CLS, 0.5, "AUC", 2), "natural regression": (REG, 0.01, "MAE", 3), "modified classification": (NC[:2], 0.5, "AUC", 2),
          "nc-cpp_pampa": (NC[2:], 0.01, "MAE", 3), "E3": (["E3"], 0.0, "R²", 3)}
VERSIONS, FROM_CHEAP, FACTOR = "A0 A1 A2 A4 A5 A5nat A6 A7".split(), "A7 A1 A4 A6 A2".split(), 2.2
NAMES = dict(A0="letters only", A1="unknown monomers as SMILES", A2="everything as SMILES", A3="two views", A4="two views + contrast", A5="A4 + predict chemistry", A5nat="A5, natural peptides only",
             A5nograft="A5 without grafts", A6="A4 + chemistry as input", A7="A0 + chemistry as input")


class Results:
    def __init__(self):
        d = load()
        d = d[d.pre.notna()]
        d["mode"] = np.where(d.arm == "A2", "smiles_full", np.where(d.dataset.isin(NC), "mixed", "letters"))
        self.all = d
        m = d[d.input_mode == d["mode"]].groupby(["arm", "pre", "dataset"]).value.agg(["mean", "size"])
        assert (m["size"] == 5).all(), m[m["size"] != 5]
        self.v = {k: float(x) for k, x in m["mean"].items()}                  # (version, pretraining seed, data set) -> mean over the five splits
        self.e3 = {os.path.basename(f)[4:-5]: json.load(open(f)) for f in glob.glob("results/diag/e3__*.json")}
        for k, r in self.e3.items():
            p = k.split("__")
            if len(p) == 2 and p[1] == ("smiles_full" if p[0].startswith("A2_") else "mixed"):
                arm, s = p[0].rsplit("_s", 1)
                self.v[arm, s, "E3"] = r["r2_mean"]
        self.spread, self.df = {}, {}
        for g in GROUPS:
            q = [[x for x in self.seeds(a, g).values()] for a in VERSIONS]
            q = [np.array(x) for x in q if len(x) > 1]
            self.df[g] = sum(len(x) - 1 for x in q)
            self.spread[g] = float(np.sqrt(sum(((x - x.mean()) ** 2).sum() for x in q) / max(1, self.df[g])))

    def seeds(self, arm, g):
        """pretraining seed -> mean over the data sets of the group (only complete seeds)"""
        ds = GROUPS[g][0]
        return {s: float(np.mean([self.v[arm, s, x] for x in ds])) for s in "012" if all((arm, s, x) in self.v for x in ds)}

    def compare(self, a, b, g):
        """-> dict; positive difference = a better"""
        ds, line, unit, k = GROUPS[g]
        A, B = self.seeds(a, g), self.seeds(b, g)
        if not A or not B:
            return None
        sign = -1 if unit == "MAE" else 1
        by = [sign * (np.mean([self.v[a, s, x] for s in A]) - np.mean([self.v[b, s, x] for s in B])) for x in ds]
        m, need = float(np.mean(by)), FACTOR * self.spread[g] * (1 / len(A) + 1 / len(B)) ** 0.5
        same = int((np.sign(by) == np.sign(m)).sum())
        v = "no difference" if abs(m) <= line or same <= len(ds) / 2 or abs(m) <= need else "better" if m > 0 else "worse"
        by_rules = abs(m) > line and same > len(ds) / 2
        return dict(m=m, need=need, same=same, n=len(ds), v=v, note=" (above the line of the rules, but within the scatter of the seeds)" if v == "no difference" and by_rules and line else "")


def choose(R):
    """rule of P1b_plan.md, section 4 -> candidates, who was dropped on natural peptides and why, who on modified peptides and why, what is left (cheapest first)"""
    cand = [a for a in FROM_CHEAP if all(len(R.seeds(a, g)) for g in GROUPS)]
    worse = lambda a, pool, gs: [(b, g) for b in pool if b != a for g in gs if R.compare(a, b, g)["v"] == "worse"]
    one = {a: worse(a, cand, ["natural classification", "natural regression"]) for a in cand}
    left = [a for a in cand if not one[a]]
    two = {a: worse(a, left, ["E3", "nc-cpp_pampa", "modified classification"]) for a in left}
    return cand, one, left, two, [a for a in left if not two[a]]


def main():
    R, L = Results(), ["# Plan C, second small round (P1b)\n", "Criteria and rules: `P1b_plan.md`, fixed before the runs.\n"]
    ok = lambda b: "yes" if b else "**NO**"
    f = lambda x, k: f"{x:+.{k}f}"
    have = lambda a: all(len(R.seeds(a, g)) for g in GROUPS)
    L += ["## Criteria\n", "| | criterion | " + " | ".join(f"{a} ({NAMES[a]}, compared with {b})" for a, b in (("A6", "A4"), ("A7", "A0"))) + " |", "|---|---|---|---|"]
    res = {}
    for a, b in (("A6", "A4"), ("A7", "A0")):
        if not have(a):
            res[a] = ["not run"] * 4
            continue
        s = sorted(set(R.seeds(a, "E3")) & set(R.seeds("A0", "E3")))
        x = np.mean([np.array(R.e3[f"{a}_s{i}__mixed"]["r2"]) - np.array(R.e3[f"A0_s{i}__mixed"]["r2"]) for i in s], 0)
        r = float(np.mean(list(R.seeds(a, "E3").values())))
        c1 = r > 0.45 and x.mean() > 0 and (x > 0).sum() >= 8
        p, n1, n2 = (R.compare(a, b, g) for g in ("nc-cpp_pampa", "natural classification", "natural regression"))
        res[a] = [f"R² {r:.3f}; minus A0 {x.mean():+.3f}, {int((x > 0).sum())}/10 splits: {ok(c1)}",
                  f"MAE {-p['m']:+.3f} (needed: below −{max(0.01, p['need']):.3f}): {ok(p['v'] == 'better')}",
                  f"{f(n1['m'], 2)} AUC ({n1['v']}), MAE {-n2['m']:+.3f} ({n2['v']}): {ok('worse' not in (n1['v'], n2['v']))}"]
        q = R.all[(R.all.arm == a) & R.all.dataset.isin(CLS)]
        t = q[q.input_mode == "letters"].groupby("dataset").value.mean() - q[q.input_mode == "letters_to_smiles"].groupby("dataset").value.mean()
        res[a].append("not applicable (never sees SMILES)" if t.isna().all() else f"loss {t.mean():.2f} ({', '.join('%s %.2f' % kv for kv in t.items())}): {ok(t.mean() <= 1)}")
    for i, (c, t) in enumerate((("C1", "E3: mean R² above 0.450, better than A0 on at least 8 of 10 splits"), ("C2", "nc-cpp_pampa better"), ("C3", "natural sets not worse"),
                                ("C4", "test set written as SMILES after fine-tuning on letters: at most 1 AUC point lost"))):
        L.append(f"| {c} | {t} | {res['A6'][i]} | {res['A7'][i]} |")
    L += ["\n## Versions: mean ± standard deviation between pretraining seeds (number of seeds)\n", "| version | " + " | ".join(f"{g}, {u} {'↓' if u == 'MAE' else '↑'}" for g, (_, _, u, _) in GROUPS.items()) + " |", "|---" * 6 + "|"]
    for a in "A0 A1 A2 A3 A4 A5 A5nat A5nograft A6 A7".split():
        c = []
        for g, (_, _, _, k) in GROUPS.items():
            x = np.array(list(R.seeds(a, g).values()))
            c.append("–" if not len(x) else f"{x.mean():.{k}f}" + (f" ± {x.std(ddof=1):.{k}f}" if len(x) > 1 else "") + f" ({len(x)})")
        L.append(f"| {a} {NAMES[a]} | " + " | ".join(c) + " |")
    L.append("| spread between seeds, pooled (degrees of freedom) | " + " | ".join(f"{R.spread[g]:.{GROUPS[g][3]}f} ({R.df[g]})" for g in GROUPS) + " |")
    ref = {k: R.e3[k]["r2_mean"] for k in ("morgan", "monomer_counts") if k in R.e3}
    p = "results/diag_extra/e3_explain_swap.json"
    if os.path.exists(p):
        ref["the same chemistry numbers without a model, averaged over the residues"] = json.load(open(p))["chem_true / residues"]["r2_mean"]
    L.append("\nE3 references: " + ", ".join(f"{k} {v:.3f}" for k, v in ref.items()) + ". Random forest of the paper on nc-cpp_pampa: 0.649.")
    L += ["\n## Comparisons (positive = first one better)\n", "| pair | group | difference | needed because of the seeds | sets in that direction | verdict |", "|---|---|---|---|---|---|"]
    for a, b in (("A6", "A4"), ("A7", "A0"), ("A6", "A7"), ("A6", "A5"), ("A4", "A1"), ("A4", "A2"), ("A2", "A1"), ("A4", "A0"), ("A1", "A0"), ("A2", "A0")):
        for g, (_, _, u, k) in GROUPS.items():
            c = R.compare(a, b, g)
            if c:
                L.append(f"| {a} − {b} | {g} | {f(c['m'], k)} {u} | {c['need']:.{k}f} | {c['same']}/{c['n']} | {c['v']}{c['note']} |")
    cand, one, left, two, rest = choose(R)
    L += [f"\n## Version for the full-scale training, by the rule of the plan\n", f"Candidates: {', '.join(cand)}" + ("" if len(cand) == 5 else " (the others are not complete)") + "\n"]
    L += [f"1. Worse than another candidate on natural peptides: " + ("; ".join(f"{a} (than {', '.join(f'{b} on {g}' for b, g in w)})" for a, w in one.items() if w) or "none") + f". Left: {', '.join(left) or 'none'}"]
    L += [f"2. Of these, worse on modified peptides: " + ("; ".join(f"{a} (than {', '.join(f'{b} on {g}' for b, g in w)})" for a, w in two.items() if w) or "none") + f". Left: {', '.join(rest) or 'none'}"]
    L += [f"3. Cheapest of the rest: " + (f"**{rest[0]}** ({NAMES[rest[0]]})" if rest else "none, every version is worse than another one somewhere: the user decides")]
    L += ["\n## Every pretraining seed\n", "| run | " + " | ".join(GROUPS) + " |", "|---" * 6 + "|"]
    for a in VERSIONS:
        for s in "012":
            c = [R.seeds(a, g).get(s) for g in GROUPS]
            if any(x is not None for x in c):
                L.append(f"| {a}_s{s} | " + " | ".join("–" if x is None else f"{x:.{GROUPS[g][3]}f}" for x, g in zip(c, GROUPS)) + " |")
    cell = lambda v, ds: "–" if not len(v) else f"{v.mean():.{3 if lower_better(ds) else 1}f}±{v.std(ddof=0):.{3 if lower_better(ds) else 1}f}"
    for title, mode, sets in (("letters, 7 natural sets", "letters", CLS + REG), ("same models, test set written as SMILES", "letters_to_smiles", CLS + REG), ("mixed writing, 3 modified sets", "mixed", NC), ("everything as SMILES", "smiles_full", CLS + REG + NC)):
        q = R.all[(R.all.input_mode == mode) & R.all.arm.isin(["A0", "A1", "A2", "A4", "A6", "A7"])]
        if mode == "letters_to_smiles":
            q = q[~q.arm.isin(["A0", "A1", "A7"])]
        L += [f"\n## Q10: {title} (mean ± sd over the five splits)\n", "| model | " + " | ".join(sets) + " |", "|---" * (len(sets) + 1) + "|"]
        L += [f"| {t} | " + " | ".join(cell(q[(q.model_tag == t) & (q.dataset == x)].value, x) for x in sets) + " |" for t in sorted(q.model_tag.unique())]
    L += ["\n## E3 per split\n", "| model | mean ± sd | per split |", "|---|---|---|"]
    L += ["| %s | %.3f±%.3f | %s |" % (k, r["r2_mean"], r["r2_sd"], ", ".join("%.2f" % x for x in r["r2"])) for k, r in sorted(R.e3.items()) if k.split("_s")[0] in ("A0", "A1", "A2", "A4", "A6", "A7", "morgan", "monomer_counts")]
    L += ["\n## Pretraining\n", "| run | natural: masked residue, letters view | mixed view | modified: total | hours | events |", "|---|---|---|---|---|---|"]
    for p in sorted(glob.glob("runs/A[012467]_s?.pt")):
        n = os.path.basename(p)[:-3]
        v = [json.loads(x) for x in open(f"runs/{n}/valid.jsonl")]
        v, e = [x for x in v if "natural" in x][-1], json.load(open(f"runs/{n}/finished.json"))
        L.append(f"| {n} | {v['natural'].get('res_A', float('nan')):.3f} | {v['natural'].get('res_B', float('nan')):.3f} | {v['modified']['total']:.2f} | {e['hours']:.2f} | {'; '.join(e['events']) or '–'} |")
    open("results/P1b_summary.md", "w").write("\n".join(L) + "\n")
    json.dump(dict(version=rest[0] if rest else None, candidates=cand, left_after_natural=left, left_after_modified=rest, worse_on_natural=one, worse_on_modified=two), open("results/P1b_choice.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
