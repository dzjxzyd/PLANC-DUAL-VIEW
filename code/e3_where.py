"""EXPLORATORY, after the first result of the small round: A6 gets the exact chemistry numbers as input and still does not pass E3. Where do they get lost?
Same ten splits as diag_eval.py e3; no training of the encoder; not part of any criterion.   python e3_where.py --tags A6_s0 A6_s1 A4_s0   -> results/diag_extra/e3_where.json

numbers            the 532 numbers of each residue, averaged over the residues (no model)
numbers, random    the same, mixed by a random matrix into 320 numbers: what mixing alone costs
input layer        (A6) the same, mixed by the layer the model has learned: before any attention
layer 1..6, final  residue states after each block, averaged over the residues
trees = the predictor of E3; svr = support vector regression with default settings on standardised inputs, which does not care how the inputs are mixed
"""
import argparse
import json
import math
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
import hybrid_peptide_tokenizer as H


@torch.no_grad()
def layers(model, vb, slots, device, size=256):
    """-> {name: (peptides, 320)}: mean over the residue slots after every block"""
    enc = [vb.build(s) for s in slots]
    model = model(vb).eval()
    order, out = np.argsort([len(e[0]) for e in enc]), {}
    for i in range(0, len(enc), size):
        j = order[i:i + size]
        ids, slot, intra = (t.to(device) for t in V.collate([enc[k] for k in j], vb.v["<pad>"]))
        keep, n, X = ids != model.pad, int(slot.max()) + 1, {}
        w = torch.zeros(len(j), n, 1, device=device)
        for r, k in enumerate(j):
            w[r, [q for q, s in enumerate(slots[k]) if s.kind == "res"]] = 1
        if hasattr(model, "chem_in"):
            X["input layer"] = model.chem_in(model.rows[intra // CI.BASE])
            x = model.embed(ids, slot, intra)
        else:
            x = model.emb(ids) * math.sqrt(model.d) + model.pe[slot] + model.intra(intra)
        for q, b in enumerate(model.blocks):
            x = b(x, keep)
            X[f"layer {q + 1}"] = x
        X["final"] = model.norm(x)
        for k, x in X.items():
            z = model.pool_slots(x, slot, keep, n)
            out.setdefault(k, np.zeros((len(enc), model.d), np.float32))[j] = ((z * w).sum(1) / w.sum(1)).float().cpu().numpy()
    return out


def svr(X, y, tr, te):
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVR
    s = StandardScaler().fit(X[tr])
    return float(r2_score(y[te], SVR().fit(s.transform(X[tr]), y[tr]).predict(s.transform(X[te]))))


def trees(X, y, tr, te):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.metrics import r2_score
    return float(r2_score(y[te], ExtraTreesRegressor(200, max_features=0.2, random_state=0, n_jobs=2).fit(X[tr], y[tr]).predict(X[te])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+")
    p.add_argument("--helmbert", default="third_party/HELM-BERT")
    p.add_argument("--jobs", type=int, default=30)
    a = p.parse_args()
    tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv")
    d, cols, _ = E.splits()
    slots, y = [V.slots_from_helm(tk, h) for h in d.HELM], d.PAMPA.to_numpy()
    vb = CI.ChemViewBuilder(tk, json.load(open("data/compiled_all/chem_scale.json")), n_variants=1)
    rows = [[vb.row(s.template) for s in q if s.kind == "res"] for q in slots]
    T = vb.table().numpy()
    N = np.stack([T[r].mean(0) for r in rows])
    S = {"numbers": N}
    for i in range(3):
        S[f"numbers, random {i}"] = (N @ np.random.default_rng(i).normal(size=(532, 320)) / 320 ** 0.5).astype(np.float32)
    for tag in a.tags:
        builder, make = CI.load(f"runs/{tag}.pt", tk, "cuda")
        S |= {f"{tag} {k}": x for k, x in layers(make, builder(tk, n_variants=1), slots, "cuda").items()}
    out = {}
    with ProcessPoolExecutor(a.jobs) as ex:
        F = {(k, f.__name__, c): ex.submit(f, X, y, (d[c] == "train").to_numpy(), (d[c] == "test").to_numpy()) for k, X in S.items() for f in (trees, svr) for c in cols}
        for k in S:
            r = {m: [F[k, m, c].result() for c in cols] for m in ("trees", "svr")}
            out[k] = r
            print("%-24s trees %.3f   svr %.3f" % (k, np.mean(r["trees"]), np.mean(r["svr"])), flush=True)
    json.dump(out, open("results/diag_extra/e3_where.json", "w"), indent=1)


if __name__ == "__main__":
    main()
