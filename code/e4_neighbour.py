"""EXPLORATORY, written after P1 was finished: how hard is G3?  For each of the 79 unseen monomers take the most similar training monomer (an oracle that
knows the right fingerprint) and hand in ITS fingerprint instead of the model's: rank of the right structure among the same 3,099, next to the model's.
    python e4_neighbour.py --tags A5_s0 A5_s1     -> results/diag_extra/e4_neighbour.csv"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import diag_eval as D
import dual_view as V
import hybrid_peptide_tokenizer as H

p = argparse.ArgumentParser()
p.add_argument("--tags", nargs="+")
a = p.parse_args()
a.device = "cuda"
lib = "third_party/HELM-BERT/data/monomer_library/helm_monomer_library.csv"
tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", lib)
held = list(dict.fromkeys(tk.template(s) for s in pd.read_csv(f"{HERE}/heldout_monomers.csv").held_out_monomer.unique()))
libr = list(dict.fromkeys(tk.template(s) for s in pd.read_csv(lib).dropna(subset=["smiles"]).symbol))
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
tab = unit(np.stack([V.chem_vector(t)[:512] for t in libr]))
seen_t = np.array(json.load(open("data/compiled_all/templates.json")))
m = np.load("data/compiled_all/lut.npz")["monomer"]
seen = unit(np.load("data/compiled_all/chem.npy")[:, :512][m] + 1e-12)
seen_t = seen_t[m]
assert not set(held) & set(seen_t.tolist())
truth = np.stack([tab[libr.index(t)] for t in held])
s = truth @ seen.T
nn = s.argmax(1)
d = pd.DataFrame(dict(monomer=held, nearest_seen=seen_t[nn], nearest_seen_cos=s.max(1)))
rank = lambda pred: np.array([int((tab @ q > (tab @ q)[libr.index(t)] + 1e-6).sum()) + 1 for q, t in zip(pred, held)])
d["nearest_seen_rank"] = rank(seen[nn])
for tag in a.tags:
    a.ckpt = f"runs/{tag}.pt"
    model, vb, P = D.load(a, tk), V.ViewBuilder(tk, n_variants=1), []
    with torch.no_grad():
        for t in held:
            sl = V.lone_monomer(tk, t)
            i = next(j for j, x in enumerate(sl) if x.kind == "res")
            ids, slot, intra = (x.to(a.device) for x in V.collate([vb.build(sl, expand={i})], vb.v["<pad>"]))
            x, keep = model(ids, slot, intra)
            P.append(model.chem_head(model.pool_slots(x, slot, keep, len(sl))[:, i]).float()[0, :512].cpu().numpy())
    P = unit(np.stack(P))
    d[f"{tag}_cos"], d[f"{tag}_rank"] = (P * truth).sum(1), rank(P)
    # is the prediction nearer to the truth than to the most similar seen monomer?
    d[f"{tag}_cos_to_nearest"] = (P * seen[nn]).sum(1)
os.makedirs("results/diag_extra", exist_ok=True)
d.to_csv("results/diag_extra/e4_neighbour.csv", index=False)
print("identical fingerprint among the training monomers:", int((d.nearest_seen_cos > 0.9999).sum()), "of", len(d))
print("nearest seen monomer, cosine: median %.3f, quartiles %.3f %.3f" % tuple(d.nearest_seen_cos.quantile([.5, .25, .75])))
for c in ["nearest_seen"] + a.tags:
    r = d[f"{c}_rank"]
    print("%-14s first %.0f %%  first 10 %.0f %%  median rank %.0f  mean cosine %.3f" % (c, 100 * (r == 1).mean(), 100 * (r <= 10).mean(), r.median(), d[f"{c}_cos"].mean()))
for lo, hi in ((0, .75), (.75, .85), (.85, .95), (.95, 1.01)):
    q = d[(d.nearest_seen_cos >= lo) & (d.nearest_seen_cos < hi)]
    if len(q):
        print("nearest cosine %.2f-%.2f: n=%d  neighbour first 10 %.0f %%" % (lo, hi, len(q), 100 * (q.nearest_seen_rank <= 10).mean()), " ".join("%s first 10 %.0f %%, model nearer than neighbour %.0f %%" % (t, 100 * (q[f"{t}_rank"] <= 10).mean(), 100 * (q[f"{t}_cos"] > q.nearest_seen_cos).mean()) for t in a.tags))
