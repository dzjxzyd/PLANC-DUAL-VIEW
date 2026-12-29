"""EXPLORATORY, not part of any criterion: does the model know anything about modified peptides that the bare chemistry numbers of the residues do not?
Two predictors are averaged with equal weights (nothing is tuned): numbers + trees, the best single one so far, and a second one:

    model              frozen vector of a version -> support vector regression
    control            the same numbers mixed at random into 320 dimensions -> support vector regression: same second predictor, no model. A model is only worth
                       something here if it beats this row, because averaging two different predictors helps by itself.

    OMP_NUM_THREADS=1 nice -n 19 python e3_combine.py --tags A4_s0 A4_s1 [--out e3_combine]     CPU only -> results/diag_extra/<out>.json

Tests: E3 (ten splits, test peptides contain monomers no training peptide has) and nc-cpp_pampa of PepBenchmark (five splits, same settings as the benchmark).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chem_input as CI
import diag_eval as E
import dual_view as V
import pepbench_eval as P


def numbers(vb, slots):
    """average of the 532 numbers over the residues, fingerprint part of each residue scaled to length 1 as in forest_ref.py"""
    rows = [[vb.row(s.template) for s in q if s.kind == "res"] for q in slots]
    T = vb.table().numpy()
    T[1:, :512] /= np.linalg.norm(T[1:, :512], axis=1, keepdims=True)
    return np.stack([T[r].mean(0) for r in rows])


def trees(X, y, tr, te, seed):
    from sklearn.ensemble import ExtraTreesRegressor
    return ExtraTreesRegressor(200, max_features=0.2, random_state=seed, n_jobs=1).fit(X[tr], y[tr]).predict(X[te])


def svr(X, y, tr, te, seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    s = StandardScaler().fit(X[tr])
    return SVR().fit(s.transform(X[tr]), y[tr]).predict(s.transform(X[te]))


def vectors(job):
    """frozen vectors of one version for both tests (separate process, CPU)"""
    tag, a = job
    torch.set_num_threads(a.threads)
    tk, tk_nc = P.tokenizers(a)
    mode, unk, out = "smiles_full" if tag.startswith("A2") else "mixed", tag.split("_")[0] in ("A0", "A7"), []
    builder, make = CI.load(f"runs/{tag}.pt", tk, "cpu")
    for slots, t in ((E3(tk)[0], tk), (P.load_dataset(a.data, "nc-cpp_pampa", tk, tk_nc)[0], tk_nc)):
        out.append(E.embed(make, builder(t, n_variants=1), slots, mode, unk, "cpu"))
    return tag, out


def E3(tk):
    d, cols, _ = E.splits()
    return [V.slots_from_helm(tk, h) for h in d.HELM], d.PAMPA.to_numpy(dtype=np.float64), [((d[c] == "train").to_numpy().nonzero()[0], (d[c] == "test").to_numpy().nonzero()[0], 0) for c in cols]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+")
    p.add_argument("--data", default="data/PepBenchData/PepBenchData-50")
    p.add_argument("--helmbert", default="third_party/HELM-BERT")
    p.add_argument("--jobs", type=int, default=40)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", default="e3_combine")
    a = p.parse_args()
    tk, tk_nc = P.tokenizers(a)
    scale = json.load(open("data/compiled_all/chem_scale.json"))
    q, y, folds, _ = P.load_dataset(a.data, "nc-cpp_pampa", tk, tk_nc)
    tests = {"E3": E3(tk) + (tk,), "nc-cpp_pampa": (q, np.asarray(y, dtype=np.float64).ravel(), [(folds[fs]["train"], folds[fs]["test"], rs) for rs, fs in P.SEEDS], tk_nc)}
    N = {t: numbers(CI.ChemViewBuilder(v[3], scale, n_variants=1), v[0]) for t, v in tests.items()}
    S = {t: {f"control {i}": (N[t] @ np.random.default_rng(i).normal(size=(532, 320)) / 320 ** 0.5).astype(np.float32) for i in range(3)} for t in tests}
    out = {t: {} for t in tests}
    with ProcessPoolExecutor(a.jobs, mp_context=__import__("multiprocessing").get_context("spawn")) as ex:
        for tag, x in ex.map(vectors, [(t, a) for t in a.tags]):
            for t, z in zip(tests, x):
                S[t][tag] = z
        F = {(t, "numbers", k): ex.submit(trees, N[t], v[1], tr, te, s) for t, v in tests.items() for k, (tr, te, s) in enumerate(v[2])}
        F |= {(t, n, k): ex.submit(svr, X, tests[t][1], tr, te, s) for t in tests for n, X in S[t].items() for k, (tr, te, s) in enumerate(tests[t][2])}
        F = {k: f.result() for k, f in F.items()}
    for t, (_, y, sp, _) in tests.items():
        def score(name, f):
            r = [P.score(y[te], f(k), True) for k, (_, te, _) in enumerate(sp)]
            out[t][name] = {m: [float(x[m]) for x in r] for m in ("r2", "mae")}
            print("%-13s %-40s R2 %.3f   MAE %.3f" % (t, name, np.mean(out[t][name]["r2"]), np.mean(out[t][name]["mae"])), flush=True)
        score("numbers + trees", lambda k: F[t, "numbers", k])
        for n in S[t]:
            score(f"{n} + svr", lambda k: F[t, n, k])
            score(f"average of numbers + trees and {n}", lambda k: (F[t, "numbers", k] + F[t, n, k]) / 2)
    json.dump(out, open(f"results/diag_extra/{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
