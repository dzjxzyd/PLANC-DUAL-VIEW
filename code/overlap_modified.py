"""How many test sequences of the 26 natural data sets have a modified version in the modified pretraining set: same letters once every
modified residue is reduced to its parent amino acid (largest natural side chain it contains, chirality and N-methyl ignored).
Not asked for by the evaluation rules; needed to read A5 against A5-natural.  -> results/overlap_modified.csv"""
import collections
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid_peptide_tokenizer as H
import pepbench_eval as P

RDLogger.DisableLog("rdApp.*")
C, ROOT = "data/compiled_all", "data/PepBenchData/PepBenchData-50"
SIDE = dict(A="C", R="CCCNC(=N)N", N="CC(N)=O", D="CC(=O)O", C="CS", Q="CCC(N)=O", E="CCC(=O)O", H="Cc1cnc[nH]1", I="C(C)CC", L="CC(C)C", K="CCCCN", M="CCSC", F="Cc1ccccc1",
            S="CO", T="C(C)O", W="Cc1c[nH]c2ccccc12", Y="Cc1ccc(O)cc1", V="C(C)C")
Q = [(a, Chem.MolFromSmiles(f"NC({s})C=O")) for a, s in SIDE.items()] + [("P", Chem.MolFromSmiles("N1CCCC1C=O")), ("G", Chem.MolFromSmiles("NCC=O"))]
Q.sort(key=lambda x: -x[1].GetNumHeavyAtoms())


def parent(t):
    m = Chem.MolFromSmiles(re.sub(r"\{R\d\}", "[*]", t))
    return "X" if m is None else next((a for a, q in Q if m.HasSubstructMatch(q)), "X")


par = [parent(t) for t in json.load(open(f"{C}/templates.json"))]
z = np.load(f"{C}/pep_modified_pretrain.npz")
off, tpl, lit = z["off"], z["tpl"], z["lit"]
chain = json.load(open(f"{os.path.dirname(os.path.abspath(__file__))}/plan_c_vocab.json"))
chain = (chain.get("vocab", chain))["<chain>"]
seqs = collections.Counter()
for i in range(len(off) - 1):
    a, b = off[i], off[i + 1]
    if (lit[a:b] == chain).any():
        continue
    seqs["".join(par[t] for t in tpl[a:b] if t >= 0)] += 1
print("modified training peptides", len(off) - 1, "distinct parent sequences", len(seqs), "with X", sum("X" in s for s in seqs))
s = np.load("data/natural/seq_all.npy", mmap_mode="r")
code = {a: i + 1 for i, a in enumerate(H.L_AA)}
key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, 50))).ravel()
small = np.sort(np.concatenate([key(s[np.load("data/natural/idx_small.npy")]), key(np.load("data/natural/extra_all.npy"))]))
rows = []
for ds in P.SETS["natural"]:
    seq = [str(x).strip() for x in pd.read_csv(f"{ROOT}/{ds}/fasta.csv", dtype=str, keep_default_na=False).feature]
    m = np.zeros((len(seq), 50), np.uint8)
    for i, q in enumerate(seq):
        if len(q) <= 50 and all(c in code for c in q):
            m[i, : len(q)] = [code[c] for c in q]
    k = key(m)
    nat = small[np.minimum(np.searchsorted(small, k), len(small) - 1)] == k
    mod = np.array([q in seqs for q in seq])
    sp = json.load(open(f"{ROOT}/{ds}/hybrid_split.json"))
    f = lambda h: float(np.mean([h[sp[f"seed_{j}"]["test"]].mean() for j in range(5)]))
    r = dict(dataset=ds, n=len(seq), in_natural=round(f(nat), 4), modified_version=round(f(mod), 4), only_modified_version=round(f(mod & ~nat), 4))
    rows.append(r)
d = pd.DataFrame(rows)
d.to_csv("results/overlap_modified.csv", index=False)
print(d.to_string(index=False))
