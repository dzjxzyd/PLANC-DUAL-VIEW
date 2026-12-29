"""Tests of the versions with chemistry numbers as input (chem_input.py).  python test_chem_input.py --helmbert H --compiled C --natural N --data PepBenchData-50

C1 A6 / A7 see exactly the batches of A4 / A0 (same peptides, masks, spellings, targets); only the row of the monomer is added
C2 every visible residue carries its own 532 numbers, masked residues and everything that is not a residue carry nothing; same numbers in the evaluation code
C3 what the model gets for a masked residue does not depend on which monomer is there
C4 before training the models are A4 / A0: same weights, same loss; the new layer receives a gradient
C5 with weights in the new layer: fast model = reference model
C6 a saved checkpoint gives the same output through the evaluation code, and the classification head starts from the same random numbers as for the other versions
C7 every monomer of the evaluation data has chemistry numbers
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from rdkit import RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chem_input as CI
import diag_eval as E
import dual_view as V
import fastdata as D
import fastmodel as M
import hybrid_peptide_tokenizer as H
import pepbench_eval as P

RDLogger.DisableLog("rdApp.*")
a = argparse.ArgumentParser()
a.add_argument("--helmbert", required=True)
a.add_argument("--compiled", required=True)
a.add_argument("--natural", required=True)
a.add_argument("--data", required=True)
a.add_argument("--device", default="cuda")
a = a.parse_args()
tk, tk_nc = P.tokenizers(a)
st, tpl, inv = D.Store(a.compiled, a.natural), json.load(open(f"{a.compiled}/templates.json")), {i: t for t, i in tk.vocab.items()}
scale, table = json.load(open(f"{a.compiled}/chem_scale.json")), CI.training_table(a.compiled)
q = V.quota(st.n_modified, 31250)
q0 = dict(q, monomer=0, extra=q["monomer"])
size = (len(D.VOCAB), D.PAD, 76, 532)

# C1
for new, old, quota in (("A6", "A4", q), ("A7", "A0", q0)):
    d1, d0 = (D.Batches(st, D.ARMS[k], [(0, quota)], seed=3) for k in (new, old))
    for step in (0, 17, 20000):
        (x1, m1), (x0, m0) = d1[step], d0[step]
        assert m1 == m0
        b1, b0 = M.unpack(x1, m1, "cpu"), M.unpack(x0, m0, "cpu")
        for k in D.PARTS:
            assert torch.equal(b1[k] % CI.BASE if k == "intra" else b1[k], b0[k]), (new, step, k)
        res = b1["intra"] >= CI.BASE
        assert not (b0["intra"] >= CI.BASE).any() and res.float().mean() > 0.3
        assert not (b1["ids"][res][:, None] == torch.tensor([D.PAD, D.NH, D.COH])).any()
print("C1 ok")

# C2: one table of peptides, one plan per view; compare with the builder of the evaluation code
rng = np.random.default_rng(1)
s = D.join([D.natural_slots(st.nat[:100]), D.gather(st.pep["modified_pretrain"], rng.choice(st.n_modified, 300, replace=False)),
            D.graft(D.natural_slots(st.nat[200:300]), st.pool, rng), D.gather(st.pep["monomer"], rng.choice(st.mono, 100, replace=False))])
off = np.cumsum(s["n"]) - s["n"]
ref = []
for i, n in enumerate(s["n"]):
    p = []
    for j in range(off[i], off[i] + n):
        if s["tpl"][j] < 0:
            p.append(V.Slot("chain" if inv[s["lit"][j]] == "<chain>" else "cap", inv[s["lit"][j]]))
        else:
            t = tpl[s["tpl"][j]]
            p.append(V.Slot("res", "", t, tk.by_template.get(t), {f"R{k + 1}": H.LINKS[s["link"][j, k] - 1] for k in range(3) if s["link"][j, k]}))
    ref.append(p)
vb = CI.ChemViewBuilder(tk, scale, n_variants=1)
packed, n_seen = {}, 0
for unk in (False, True):
    for expand in (False, True):
        e, m = D.plan(st, s, rng, expand)
        v = D.view(st, s, e, m, rng, unk, p_tok=0, variant=0)
        x, meta = D.pack(st, s, {"A": v}, rng, align=False, chem=False, chem_in=True)
        b = M.unpack(torch.from_numpy(x), meta, "cpu")
        order = torch.argsort(b["gslot"], stable=True)
        order = order[b["ids"][order] != D.PAD]                        # tokens in the order of the slots
        packed[unk, expand] = (x, meta)
        rows = [vb.build(p, {j for j in range(len(p)) if e[off[i] + j]}, {j for j in range(len(p)) if m[off[i] + j]}, unk_nonmacro=unk) for i, p in enumerate(ref)]
        ids, sl, intra = (torch.tensor([y for r in rows for y in r[k]]) for k in range(3))
        assert torch.equal(ids, b["ids"][order].long()) and torch.equal(sl, b["pos"][order].long()) and torch.equal(intra % CI.BASE, b["intra"][order].long() % CI.BASE)
        c_ref, c_fast = vb.table()[intra // CI.BASE], table[b["intra"][order].long() // CI.BASE]
        assert (c_ref - c_fast).abs().max() < 1e-4, float((c_ref - c_fast).abs().max())
        g = b["gslot"][order].long()                                   # slot of each token -> what is it?
        want = torch.tensor((s["tpl"] >= 0) & ~m)[g]
        assert torch.equal(want, (b["intra"][order] >= CI.BASE)), "visible residues only"
        n_seen += int(want.sum())
        if unk:
            u = (ids == D.UNK) & want
            assert u.sum() > 100 and (c_fast[u].abs().sum(1) > 0).all()
print("C2 ok:", n_seen, "tokens of visible residues,", len(vb.index), "different monomers; every one carries its own numbers")

# C3
p1, p2 = V.slots_from_helm(tk, "PEPTIDE1{A.[dF].K}$$$$"), V.slots_from_helm(tk, "PEPTIDE1{A.[Nle].K}$$$$")
assert vb.build(p1, mask={2}) == vb.build(p2, mask={2}) and vb.build(p1) != vb.build(p2)
assert vb.build(p1, unk_nonmacro=True)[2] != vb.build(p2, unk_nonmacro=True)[2] and vb.build(V.slots_from_fasta(tk, "AXK"))[2][2] == 0
print("C3 ok")

# C4
batch = {new: D.Batches(st, D.ARMS[new], [(0, quota)], seed=3)[5] for new, quota in (("A6", q), ("A7", q0), ("A4", q), ("A0", q0))}
for new, old in (("A6", "A4"), ("A7", "A0")):
    torch.manual_seed(0)
    m0 = M.FastEncoder(*size).to(a.device)
    r0 = torch.get_rng_state()
    torch.manual_seed(0)
    m1 = CI.ChemFast(*size, table=table).to(a.device)
    assert torch.equal(r0, torch.get_rng_state())
    p0, p = dict(m0.named_parameters()), dict(m1.named_parameters())
    assert set(p) - set(p0) == {"chem_in.weight"} and all(torch.equal(p[k], p0[k]) for k in p0) and "rows" not in m1.state_dict()
    L0, _ = M.losses(m0, M.unpack(*batch[old], a.device), None, align=D.ARMS[old]["align"])
    L1, _ = M.losses(m1, M.unpack(*batch[new], a.device), None, align=D.ARMS[new]["align"])
    assert L0.keys() == L1.keys() and all(float(L0[k]) == float(L1[k]) for k in L0), (L0, L1)
    sum(L1.values()).backward()
    assert m1.chem_in.weight.grad.norm() > 1e-4
    print(f"C4 ok: {new} starts as {old}", {k: round(float(x), 4) for k, x in L1.items()}, "gradient of the new layer", round(float(m1.chem_in.weight.grad.norm()), 3))

# C5
torch.manual_seed(1)
fast = CI.ChemFast(*size, table=table).to(a.device)
torch.nn.init.normal_(fast.chem_in.weight, std=0.05)
torch.nn.init.normal_(fast.intra.weight, std=0.1)
slow = CI.ChemEncoder(*size, table=table).to(a.device)
slow.load_state_dict(fast.state_dict())
with torch.no_grad():
    for key, (x, meta) in packed.items():
        b = M.unpack(torch.from_numpy(x), meta, a.device)
        _, Z = fast.heads(b)
        o, z = 0, torch.zeros_like(Z)
        cnt = torch.zeros(len(Z), device=a.device)
        for R, W in b["shapes"]:
            ids, pos, intra, g = (b[k][o:o + R * W].view(R, W).long() for k in ("ids", "pos", "intra", "gslot"))
            y, keep = slow(ids, pos, intra)
            z.index_add_(0, g[keep], y[keep]), cnt.index_add_(0, g[keep], torch.ones(int(keep.sum()), device=a.device))
            o += R * W
        assert (z / cnt[:, None] - Z).abs().max() < 2e-4, float((z / cnt[:, None] - Z).abs().max())
print("C5 ok")

# C6
os.makedirs("tmp", exist_ok=True)
torch.save({"model": fast.state_dict(), "arch": dict(d=320, n=6, h=8, ff=640), "chem_scale": scale}, "tmp/chem_test.pt")
d, cols, _ = E.splits()
slots = [V.slots_from_helm(tk, h) for h in d.HELM[:400]]
for unk, mode in ((False, "mixed"), (False, "smiles_full"), (True, "mixed")):
    builder, make = CI.load("tmp/chem_test.pt", tk, a.device)
    vb2 = builder(tk, n_variants=1)
    z1 = E.embed(make, vb2, slots, mode, unk, a.device)
    # the same peptides through the training pipeline: rows of the training table by template
    tid = {t: i + 1 for i, t in enumerate(tpl)}
    known = [i for i, q_ in enumerate(slots) if all(x.kind != "res" or x.template in tid for x in q_)]
    enc = [V.ViewBuilder(tk, n_variants=1).build(slots[i], set(range(len(slots[i]))) if mode == "smiles_full" else (), unk_nonmacro=unk) for i in known[:60]]
    enc = [(i, sl, [k + CI.BASE * (tid[slots[r][j].template] if slots[r][j].kind == "res" else 0) for k, j in zip(it, sl)]) for r, (i, sl, it) in zip(known, enc)]
    with torch.no_grad():
        ids, sl, it = (t.to(a.device) for t in V.collate(enc, D.PAD))
        y = fast.encode(ids, sl, it)
        z = M.V.DualViewEncoder.pool_slots(y, sl, ids != D.PAD, int(sl.max()) + 1)
        for r, i in enumerate(known[:60]):
            w = [j for j, x in enumerate(slots[i]) if x.kind == "res"]
            assert np.abs(z[r, w].mean(0).cpu().numpy() - z1[i]).max() < 2e-4
assert not vb2.failed
print("C6a ok: evaluation code = training code on", len(known[:60]), "peptides")
torch.manual_seed(7)
V.DualViewEncoder(*size)
r0 = torch.get_rng_state()
torch.manual_seed(7)
CI.ChemEncoder(*size, table=vb2.table())
assert torch.equal(r0, torch.get_rng_state())
print("C6b ok")

# C7
for ds in P.NC_CLS + P.NC_REG:
    slots, *_ = P.load_dataset(a.data, ds, tk, tk_nc)
    b = CI.ChemViewBuilder(tk_nc, scale, n_variants=1)
    [b.build(x) for x in slots]
    assert not b.failed, (ds, b.failed)
    far = int((np.abs(np.stack(b.vec)[1:, 512:526]).max(1) >= 5).sum())
    print(f"C7 {ds}: {len(slots)} peptides, {len(b.index)} monomers, all with chemistry numbers, {far} with a descriptor at the limit of 5 sd")
b = CI.ChemViewBuilder(tk, scale, n_variants=1)
[b.build(V.slots_from_helm(tk, h)) for h in d.HELM]
assert not b.failed
print("C7 E3:", len(d), "peptides,", len(b.index), "monomers, all with chemistry numbers")
print("ALL CHEM INPUT TESTS PASSED")
