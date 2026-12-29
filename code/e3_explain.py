"""EXPLORATORY, written after P1 was finished: why does E3 fail (G4) although unseen structures are recognised (G3)?
Same 10 splits and the same forest as diag_eval.py e3; only the numbers handed to the forest change. No training. Not part of any criterion.

    python e3_explain.py --tags A5_s0 A5_s1 A5nat_s0 A5nat_s1 --jobs 28     -> results/diag_extra/e3_explain.json

mean            mean of the residue states (the version of the plan)
sum             the same states added up instead of averaged (= mean x number of residues), so the size of the peptide is visible
chem_read       the chemistry numbers the model itself reads out of each residue (chem head), added up over the residues
chem_true       the same numbers computed from the structure: the best chem_read could be
read unseen / true seen, true unseen / read seen     (--swap) chem_read with one half replaced by the truth: which residues cost the score
morgan          whole-molecule Morgan counts (reference, 0.450)
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_eval as D
import dual_view as V
import hybrid_peptide_tokenizer as H


@torch.no_grad()
def read(model, vb, slots, mode, device, size=256):
    enc = [vb.build(s, expand=set(range(len(s))) if mode == "smiles_full" else (), train=False) for s in slots]
    order = np.argsort([len(e[0]) for e in enc])
    S, C = np.zeros((len(enc), 320), np.float32), np.zeros((len(enc), 532), np.float32)
    for i in range(0, len(enc), size):
        j = order[i:i + size]
        ids, slot, intra = (t.to(device) for t in V.collate([enc[k] for k in j], vb.v["<pad>"]))
        x, keep = model(ids, slot, intra)
        n = int(slot.max()) + 1
        z = model.pool_slots(x, slot, keep, n)
        w = torch.zeros(len(j), n, 1, device=device)
        for r, k in enumerate(j):
            w[r, [q for q, s in enumerate(slots[k]) if s.kind == "res"]] = 1
        S[j] = (z * w).sum(1).float().cpu().numpy()
        c = model.chem_head(z).float()
        c = torch.cat([torch.nn.functional.normalize(c[..., :512], dim=-1), c[..., 512:526], c[..., 526:].sigmoid()], -1)     # the head only learns the direction of the fingerprint
        C[j] = (c * w).sum(1).float().cpu().numpy()
    return S, C


@torch.no_grad()
def read_residues(model, vb, slots, mode, device, size=256):
    """-> chemistry numbers the model reads for every residue, one after the other in the order of the peptides"""
    enc = [vb.build(s, expand=set(range(len(s))) if mode == "smiles_full" else (), train=False) for s in slots]
    order, out = np.argsort([len(e[0]) for e in enc]), [None] * len(enc)
    for i in range(0, len(enc), size):
        j = order[i:i + size]
        ids, slot, intra = (t.to(device) for t in V.collate([enc[k] for k in j], vb.v["<pad>"]))
        x, keep = model(ids, slot, intra)
        c = model.chem_head(model.pool_slots(x, slot, keep, int(slot.max()) + 1)).float()
        c = torch.cat([torch.nn.functional.normalize(c[..., :512], dim=-1), c[..., 512:526], c[..., 526:].sigmoid()], -1).cpu().numpy()
        for r, k in enumerate(j):
            out[k] = c[r, [q for q, s in enumerate(slots[k]) if s.kind == "res"]]
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tags", nargs="+")
    p.add_argument("--helmbert", default="third_party/HELM-BERT")
    p.add_argument("--jobs", type=int, default=28)
    p.add_argument("--swap", action="store_true")
    p.add_argument("--out", default="e3_explain")
    a = p.parse_args()
    a.device = "cuda"
    os.makedirs("results/diag_extra", exist_ok=True)
    tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv")
    d, cols, _ = D.splits()
    slots = [V.slots_from_helm(tk, h) for h in d.HELM]
    n = np.array([sum(s.kind == "res" for s in q) for q in slots], np.float32)[:, None]
    out = {}

    def run(name, X):
        out[name] = D.forest(X.astype(np.float32), d, cols, a.jobs)
        print("%-34s %.3f ± %.3f   %s" % (name, out[name]["r2_mean"], out[name]["r2_sd"], " ".join("%.2f" % v for v in out[name]["r2"])), flush=True)
        json.dump(out, open(f"results/diag_extra/{a.out}.json", "w"), indent=1)

    g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    M = np.stack([g.GetCountFingerprintAsNumPy(Chem.MolFromSmiles(s)) for s in d.SMILES]).astype(np.float32)
    tpl = sorted({s.template for q in slots for s in q if s.kind == "res"})
    ref = json.load(open("data/compiled_all/chem_scale.json"))
    T = np.stack([V.chem_vector(t) for t in tpl])
    T[:, 512:526] = np.clip((T[:, 512:526] - np.array(ref["mean"])) / (np.array(ref["std"]) + 1e-6), -5, 5)
    T[:, :512] /= np.linalg.norm(T[:, :512], axis=1, keepdims=True)
    tid = {t: i for i, t in enumerate(tpl)}
    Tsum = np.stack([T[[tid[s.template] for s in q if s.kind == "res"]].sum(0) for q in slots])
    if a.swap:
        import pandas as pd
        held = {tk.template(x) for x in pd.read_csv(f"{HERE}/heldout_monomers.csv").held_out_monomer.unique()}
        flat = [s.template for q in slots for s in q if s.kind == "res"]
        pep = np.repeat(np.arange(len(slots)), n[:, 0].astype(int))
        true, new = T[[tid[t] for t in flat]], np.array([t in held for t in flat])
        macro = np.array([t in tk.by_template for t in flat])
        add = lambda R: np.stack([np.bincount(pep, R[:, k], len(slots)) for k in range(R.shape[1])], 1) / n
        run("chem_true / residues", add(true))
        for tag in a.tags:
            a.ckpt = f"runs/{tag}.pt"
            model, vb = D.load(a, tk), V.ViewBuilder(tk, n_variants=1)
            for mode in ("mixed", "smiles_full"):
                R = read_residues(model, vb, slots, mode, a.device)
                cos = (R[:, :512] * true[:, :512]).sum(1)
                print(f"{tag} {mode} cosine with the true fingerprint: " + ", ".join(f"{k} {cos[m].mean():.3f} (n={m.sum()})" for k, m in (("single token", macro & ~new), ("seen, spelled", ~macro & ~new), ("unseen", new))), flush=True)
                out[f"{tag} {mode} cosine"] = {k: float(cos[m].mean()) for k, m in (("single_token", macro & ~new), ("seen_spelled", ~macro & ~new), ("unseen", new))}
                run(f"{tag} {mode} chem_read / residues", add(R))
                run(f"{tag} {mode} read unseen, true seen", add(np.where(new[:, None], R, true)))
                run(f"{tag} {mode} true unseen, read seen", add(np.where(new[:, None], true, R)))
        return
    run("morgan", M)
    run("size only", n)
    run("chem_true", Tsum)
    run("chem_true / residues", Tsum / n)
    for tag in a.tags:
        a.ckpt = f"runs/{tag}.pt"
        model, vb = D.load(a, tk), V.ViewBuilder(tk, n_variants=1)
        for mode in ("mixed", "smiles_full"):
            S, C = read(model, vb, slots, mode, a.device)
            run(f"{tag} {mode} mean", S / n)
            run(f"{tag} {mode} sum", S)
            run(f"{tag} {mode} chem_read", C)
            if mode == "mixed":
                run(f"{tag} {mode} mean + chem_read", np.hstack([S / n, C]))
                run(f"{tag} {mode} mean + morgan", np.hstack([S / n, M]))


main()
