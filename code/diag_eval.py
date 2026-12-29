"""Internal diagnostics of plan C, section 9.4.

    python diag_eval.py e3 --ckpt runs/A5_s0.pt --tag A5_s0 --mode mixed [--unk-nonmacro]     PAMPA with held-out monomers, 10 splits
    python diag_eval.py e3-baseline                                                            Morgan fingerprint and monomer counts
    python diag_eval.py e4 --ckpt runs/A5_s0.pt --tag A5_s0                                    79 unseen monomers: find the right structure
    python diag_eval.py fkt --ckpt runs/A5lro_s0.pt --tag A5lro_s0                             letters of residues that were never spelled out

E3: frozen encoder, mean of the residue slots, ExtraTreesRegressor(200, max_features=0.2), R2 on the test part of each split.
Results: results/diag/<what>__<tag>[__mode].json
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chem_input as CI
import dual_view as V
import hybrid_peptide_tokenizer as H


def load(a, tk):
    """for versions without chemistry input"""
    c = torch.load(a.ckpt, map_location="cpu")
    m = V.DualViewEncoder(len(tk.vocab), tk.vocab["<pad>"], len(tk.macros), 532, **c["arch"])
    m.load_state_dict(c["model"])
    return m.to(a.device).eval()


def splits():
    d = pd.read_csv(f"{HERE}/pampa_heldout_monomer_splits.csv")
    cols = [f"split{i}" for i in range(10)]
    values = {c: d[c].value_counts(dropna=False).to_dict() for c in cols}
    return d, cols, values


def forest(X, d, cols, jobs):
    from sklearn.ensemble import ExtraTreesRegressor
    from sklearn.metrics import mean_absolute_error, r2_score
    y, r2, mae = d.PAMPA.to_numpy(), [], []
    for c in cols:
        tr, te = (d[c] == "train").to_numpy(), (d[c] == "test").to_numpy()
        p = ExtraTreesRegressor(200, max_features=0.2, random_state=0, n_jobs=jobs).fit(X[tr], y[tr]).predict(X[te])
        r2.append(float(r2_score(y[te], p))), mae.append(float(mean_absolute_error(y[te], p)))
    return dict(r2=r2, mae=mae, r2_mean=float(np.mean(r2)), r2_sd=float(np.std(r2)))


@torch.no_grad()
def embed(model, vb, slots, mode, unk, device, size=256):
    enc = [vb.build(s, expand=set(range(len(s))) if mode == "smiles_full" else (), train=False, unk_nonmacro=unk) for s in slots]
    model = model if isinstance(model, torch.nn.Module) else model(vb).eval()      # versions with chemistry input: the encoder needs the monomers of all views
    order, out = np.argsort([len(e[0]) for e in enc]), None
    for i in range(0, len(enc), size):
        j = order[i:i + size]
        ids, slot, intra = (t.to(device) for t in V.collate([enc[k] for k in j], vb.v["<pad>"]))
        x, keep = model(ids, slot, intra)
        n = int(slot.max()) + 1
        z = model.pool_slots(x, slot, keep, n)
        w = torch.zeros(len(j), n, 1, device=device)
        for r, k in enumerate(j):
            w[r, [q for q, s in enumerate(slots[k]) if s.kind == "res"]] = 1
        h = ((z * w).sum(1) / w.sum(1)).float().cpu().numpy()
        out = np.zeros((len(enc), h.shape[1]), np.float32) if out is None else out
        out[j] = h
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["e3", "e3-baseline", "e4", "fkt"])
    p.add_argument("--helmbert", default="third_party/HELM-BERT")
    p.add_argument("--ckpt")
    p.add_argument("--tag", default="baseline")
    p.add_argument("--mode", default="mixed", choices=["mixed", "smiles_full"])
    p.add_argument("--unk-nonmacro", dest="unk", action="store_true")
    p.add_argument("--natural", default="data/natural")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="results/diag")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lib = f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv"
    tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", lib)
    save = lambda name, r: (json.dump(r, open(f"{a.out}/{name}.json", "w"), indent=1), print(name, {k: v for k, v in r.items() if not isinstance(v, (list, dict))}, flush=True))
    if a.what == "e3-baseline":
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator
        d, cols, values = splits()
        g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
        mols = [Chem.MolFromSmiles(s) for s in d.SMILES]
        # counts, not bits: this is the version behind the 0.450 of the plan (bits give 0.413)
        save("e3__morgan", forest(np.stack([g.GetCountFingerprintAsNumPy(m) for m in mols]).astype(np.float32), d, cols, a.jobs) | dict(rows=len(d), values=values))
        mons = [tk.parse_helm(h)[0] for h in d.HELM]
        names = {m: i for i, m in enumerate(sorted({m for c in mons for x in c for m in x}))}
        X = np.zeros((len(d), len(names)), np.float32)
        for r, c in enumerate(mons):
            for m in (m for x in c for m in x):
                X[r, names[m]] += 1
        save("e3__monomer_counts", forest(X, d, cols, a.jobs))
        return
    if a.what == "e3":
        builder, model = CI.load(a.ckpt, tk, a.device)
        vb = builder(tk, n_variants=1)
    else:
        model, vb = load(a, tk), V.ViewBuilder(tk, n_variants=1)
    if a.what == "e3":
        d, cols, _ = splits()
        X = embed(model, vb, [V.slots_from_helm(tk, h) for h in d.HELM], a.mode, a.unk, a.device)
        assert np.isfinite(X).all()
        save(f"e3__{a.tag}__{a.mode}", forest(X, d, cols, a.jobs))
    elif a.what == "e4":
        held = list(dict.fromkeys(tk.template(s) for s in pd.read_csv(f"{HERE}/heldout_monomers.csv").held_out_monomer.unique()))
        libr = list(dict.fromkeys(tk.template(s) for s in pd.read_csv(lib).dropna(subset=["smiles"]).symbol))
        assert len(held) == 79 and len(libr) == 3099, (len(held), len(libr))
        save(f"e4__{a.tag}", V.unseen_monomer_retrieval(model, vb, held, libr, a.device) | dict(library=len(libr)))
    else:
        s = np.load(f"{a.natural}/seq_all.npy", mmap_mode="r")[np.load(f"{a.natural}/idx_valid.npy")[:4000]]
        seqs = ["".join(H.L_AA[c - 1] for c in r if c) for r in s]
        r = {}
        for space in ("state", "chem"):
            for x in "FKT":
                q = [z for z in seqs if x in z][:300]
                r[f"{space}_{x}"] = V.heldout_residue_probe(model, vb, q, x, a.device, space)[x][0]
            q = [z for z in seqs if set(z) & set("AILRW")][:300]
            r[f"{space}_seen_residues"] = {k: v[0] for k, v in V.heldout_residue_probe(model, vb, q, "AILRW", a.device, space).items()}
        save(f"fkt__{a.tag}", r)


if __name__ == "__main__":
    main()
