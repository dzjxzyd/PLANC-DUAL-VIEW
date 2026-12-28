"""Acceptance tests. Run before any training:  python test_dual_view.py --helmbert <clone> [--pepbert <dir>]

--pepbert: a folder with model.py, tokenizer.json and tmodel_17.pt from huggingface.co/dzjxzyd/PepBERT-large-UniParc
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dual_view as V
import hybrid_peptide_tokenizer as H

RDLogger.DisableLog("rdApp.*")
a = argparse.ArgumentParser()
a.add_argument("--helmbert", required=True)
a.add_argument("--pepbert")
a = a.parse_args()
LIB = f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv"
tk = H.HybridPeptideTokenizer.load("plan_c_vocab.json", LIB)
vb = V.ViewBuilder(tk)
inv = {i: t for t, i in tk.vocab.items()}
can = lambda s: Chem.CanonSmiles(s)
dec = lambda ids: can(tk.decode([inv[i] for i in ids]))

# T1 residue view of a natural peptide = PepBERT layout
ids, slot, intra = vb.build(V.slots_from_fasta(tk, "KRKGFLGI"))
assert [inv[i] for i in ids] == ["<N_H>"] + [f"<{c}>" for c in "KRKGFLGI"] + ["<C_OH>"]
assert slot == list(range(10)) and not any(intra)
print("T1 ok")

# T2 no residue may collapse to one SMILES token
n1 = [m for m, t in tk.macros.items() if len(tk._spell(t, {}, False, False, 0, random)) < 4]
assert not n1, n1
print("T2 ok")

# T3 every view decodes to the same molecule and has the same slots
d = pd.read_csv(f"{a.helmbert}/data/mlm/chembl_deduplicated.csv").helm_notation.sample(2000, random_state=0)
rng = random.Random(0)
for h in d:
    s = V.slots_from_helm(tk, h)
    e, _ = V.sample_plan(s, rng)
    views = [vb.build(s), vb.build(s, e, train=True), vb.build(s, set(range(len(s))), train=True)]
    assert len({dec(v[0]) for v in views}) == 1, h
    assert all(set(v[1]) == set(range(len(s))) for v in views), h
print("T3 ok")

# T4 a masked residue leaves no trace of its identity: same input for D-Phe and for a non-macro monomer
p = V.slots_from_helm(tk, "PEPTIDE1{A.[dF].K}$$$$")
q = V.slots_from_helm(tk, "PEPTIDE1{A.[Nle].K}$$$$")
assert vb.build(p, mask={2}) == vb.build(q, mask={2})
print("T4 ok")

# T5 PepBenchmark monomer names need PepBenchmark's own library
tp = H.HybridPeptideTokenizer.load("plan_c_vocab.json", "pepbenchmark_monomer_library.csv")
for h in ["PEPTIDE1{ac.K.W.[dK].[gGlu].am}$$$V2.0", "PEPTIDE1{[dP].[Me_dA].[2Nal].L.[dP].[meG].F}$PEPTIDE1,PEPTIDE1,1:R1-7:R2$$V2.0"]:
    assert "<unk>" not in [inv[i] for i in vb.build(V.slots_from_helm(tp, h))[0]]
print("T5 ok")

# T6 chemistry vectors: finite, D != L
c = {m: V.chem_vector(t) for m, t in tk.macros.items()}
assert all(np.isfinite(x).all() for x in c.values())
assert all(not np.allclose(c[f"<{x}>"], c[f"<d{x}>"]) for x in H.L_AA if x != "G")
print("T6 ok")

# T8 grafts: valid molecule, same slots, natural neighbours untouched, never a target of the residue loss
mono = pd.read_csv(LIB).dropna(subset=["smiles"]).symbol.map(tk.template).unique().tolist()
pool = V.graft_pool(mono)
arm = V.ARMS["A5_plus_chem"]
col = V.Collator(vb, arm, {t: i for i, t in enumerate(mono)}, seed=1)
peps, n_syn = [], 0
for h in range(400):
    q = "".join(rng.choice(H.L_AA) for _ in range(rng.randint(3, 40)))
    s0 = V.slots_from_fasta(tk, q)
    s = V.graft(tk, s0, pool, rng)
    ch = [i for i in range(len(s)) if s[i].synthetic]
    assert 1 <= len(ch) <= 3 and len(s) == len(s0) and all(s[i] == s0[i] for i in range(len(s)) if i not in ch)
    assert not any(x.synthetic for x in s0)
    assert dec(vb.build(s)[0]) == dec(vb.build(s, set(range(len(s))), train=True)[0])
    peps.append(s)
    n_syn += len(ch)
b = col(peps)
assert int(b["synthetic"].sum()) == n_syn
hid = (b["A"]["state"] == 3) & b["synthetic"] & (b["macro"] >= 0)
assert hid.any()                                          # such positions exist, and losses() must skip them
m = V.DualViewEncoder(len(tk.vocab), tk.vocab["<pad>"], len(tk.macros), 532, d=32, n=1, h=4, ff=64)
tab = torch.zeros(len(mono), 532)
torch.manual_seed(0)
_, l1 = V.losses(m, b, tab)
b2 = dict(b, macro=torch.where(b["synthetic"] & (b["A"]["state"] == 3), torch.zeros_like(b["macro"]), b["macro"]))
_, l2 = V.losses(m, b2, tab)
assert l1["res_A"] == l2["res_A"]                         # changing their label changes nothing
print("T8 ok")

# T9 inline monomers (PubChem writes the structure into the HELM string)
h = "PEPTIDE1{[*C(=O)[C@@H]1CCCN1C(=O)CCCCCCCCCCCCCCC |$_R2;;;;;;;;;;;;;;;;;;;;;;;;$|].E.K.K}$$$$"
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
s = V.slots_from_helm(tk, h)
assert "<unk>" not in [inv[i] for i in vb.build(s)[0]]
assert CalcMolFormula(Chem.MolFromSmiles(dec(vb.build(s)[0]))) == "C38H70N6O8"      # PubChem CID 169449956
print("T9 ok")

# T7 weights copied from PepBERT give PepBERT's output
if a.pepbert:
    sys.path.insert(0, a.pepbert)
    import model as PB
    pv = json.load(open(f"{a.pepbert}/tokenizer.json"))["model"]["vocab"]
    pb = PB.build_transformer(len(pv), 52, d_model=320).eval()
    try:
        pb.load_state_dict(torch.load(f"{a.pepbert}/tmodel_17.pt", map_location="cpu")["model_state_dict"])
    except FileNotFoundError:
        print("T7 uses random PepBERT weights (tmodel_17.pt not found)")
    m = V.DualViewEncoder(len(tk.vocab), tk.vocab["<pad>"], len(tk.macros), 532).eval()
    V.load_pepbert(m, pb.state_dict(), tk.vocab, pv)
    with torch.no_grad():
        for s in ["KRKGFLGI", "MAEFEDQLVFNSISARALKA", "W"]:
            x = torch.tensor([[2] + [pv[k] for k in s] + [3]])
            y, _ = m(*(torch.tensor([z]) for z in vb.build(V.slots_from_fasta(tk, s))))
            assert (y - pb.encode(x, torch.ones(1, 1, 1, x.shape[1]))).abs().max() < 1e-4
    print("T7 ok")
print("ALL PASSED")
