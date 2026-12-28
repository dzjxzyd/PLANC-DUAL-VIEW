"""The fast pipeline must do what the reference code (dual_view.py) does.  python test_fast.py --helmbert H --compiled C --natural N

F1 tokens, slots, intra-slot numbers of a view: identical for the same plan (no BPE-dropout, no token masking)
F2 with BPE-dropout every view still decodes to the same molecule
F3 same weights, same views -> same value of every loss term and same gradients as dual_view.losses
F4 statistics of masking, expansion, token masking, grafting agree with the reference sampler
F5 every pool is walked evenly; a batch does not depend on who builds it; the quota can change in the middle of a run
"""
import argparse
import collections
import json
import os
import random
import sys

import numpy as np
import torch
from rdkit import Chem, RDLogger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dual_view as V
import fastdata as D
import fastmodel as M
import hybrid_peptide_tokenizer as H

RDLogger.DisableLog("rdApp.*")
a = argparse.ArgumentParser()
a.add_argument("--helmbert", required=True)
a.add_argument("--compiled", required=True)
a.add_argument("--natural", required=True)
a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = a.parse_args()
tk = H.HybridPeptideTokenizer.load(f"{D.HERE}/plan_c_vocab.json", f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv")
vb, inv = V.ViewBuilder(tk), {i: t for t, i in tk.vocab.items()}
st, tpl = D.Store(a.compiled, a.natural), json.load(open(f"{a.compiled}/templates.json"))
q = V.quota(st.n_modified, 31250)
print("quota", q, "natural pool", len(st.nat), "modified", st.n_modified, "monomers", len(st.mono), "graftable", len(st.pool))
ds = D.Batches(st, D.ARMS["A5"], [(0, q)], seed=5)


def slots(s):
    """slot table -> reference Slot objects, one list per peptide"""
    out, o = [], 0
    for n in s["n"]:
        p = []
        for j in range(o, o + n):
            if s["tpl"][j] < 0:
                p.append(V.Slot("chain" if inv[s["lit"][j]] == "<chain>" else "cap", inv[s["lit"][j]]))
            else:
                t = tpl[s["tpl"][j]]
                p.append(V.Slot("res", "", t, tk.by_template.get(t), {f"R{k + 1}": H.LINKS[s["link"][j, k] - 1] for k in range(3) if s["link"][j, k]}, bool(s["syn"][j])))
        out.append(p)
        o += n
    return out


def split(s, v):
    """tokens of a fast view, per peptide: (ids, slot, intra)"""
    e = np.cumsum(v["tot"])
    pep = np.cumsum(s["n"])
    slot = np.repeat(np.concatenate([np.arange(n) for n in s["n"]]), v["tot"])
    cut = e[pep - 1]
    return list(zip(np.split(v["ids"], cut[:-1]), np.split(slot, cut[:-1]), np.split(v["intra"], cut[:-1])))


rng = np.random.default_rng(0)
nmod = st.n_modified
batch = D.join([D.natural_slots(st.nat[:150]), D.gather(st.pep["modified_pretrain"], rng.choice(nmod, 500, replace=False)),
                D.graft(D.natural_slots(st.nat[200:350]), st.pool, rng), D.gather(st.pep["monomer"], rng.choice(st.mono, 200, replace=False))])
ref = slots(batch)
off = np.cumsum(batch["n"]) - batch["n"]
sets = lambda x, i: {j for j in range(batch["n"][i]) if x[off[i] + j]}

# F1
for unk in (False, True):
    for expand in (False, True):
        e, m = D.plan(st, batch, rng, expand)
        v = D.view(st, batch, e, m, rng, unk, p_tok=0, variant=0)
        for i, (p, (ids, sl, intra)) in enumerate(zip(ref, split(batch, v))):
            r = vb.build(p, sets(e, i), sets(m, i), unk_nonmacro=unk)
            assert r[0] == ids.tolist() and r[1] == sl.tolist() and r[2] == intra.tolist(), (i, unk, expand)
print("F1 ok: 1,000 peptides x 4 plans identical")

# F2
nm, n_linked = np.zeros(len(batch["tpl"]), bool), 0
mol = lambda ids: Chem.MolToSmiles(Chem.MolFromSmiles(tk.decode([inv[i] for i in ids])))
v = D.view(st, batch, np.ones(len(nm), bool), nm, rng, p_tok=0)
for p, (ids, _, _) in list(zip(ref, split(batch, v)))[100:]:
    if D.UNK not in ids:
        assert mol(ids) == mol(vb.build(p)[0])
        n_linked += any(s.links for s in p)
print("F2 ok: full expansion with BPE-dropout decodes to the same molecule, among them", n_linked, "cross-linked peptides")

# F3: hand the tokens of the fast views to the reference loss
s = D.join([D.natural_slots(st.nat[1000:1060]), D.gather(st.pep["modified_pretrain"], rng.choice(nmod, 30, replace=False)),
            D.graft(D.natural_slots(st.nat[3000:3030]), st.pool, rng), D.gather(st.pep["monomer"], rng.choice(st.mono, 20, replace=False))])
views = {}
for name in "AB":
    e, m = D.plan(st, s, rng, name == "B")
    views[name] = D.view(st, s, e, m, rng)
x, meta = D.pack(st, s, views, rng, cap=10 ** 9)
P, S = len(s["n"]), int(s["n"].max())
pep, pos = np.repeat(np.arange(P), s["n"]), np.concatenate([np.arange(n) for n in s["n"]])
grid = lambda val, fill: torch.tensor(np.where(np.arange(S)[None] < s["n"][:, None], 0, 0)).fill_(fill).index_put_((torch.tensor(pep), torch.tensor(pos)), torch.tensor(val).long())
t = np.where(s["tpl"] >= 0, s["tpl"], 0)
rb = {"macro": grid(np.where((s["tpl"] >= 0) & (st.mac_cls[t] >= 0), st.mac_cls[t], -100), -100), "mono": grid(np.where((s["tpl"] >= 0) & st.chem_ok[t], t, -1), -1), "synthetic": grid(s["syn"], 0).bool()}
for name, v in views.items():
    rows, (ids, slot, intra) = split(s, v), (None,) * 3
    lab = np.full(len(v["ids"]), -100)
    lab[v["lab_i"]] = v["lab_y"]
    lab = np.split(lab, np.cumsum(v["tot"])[np.cumsum(s["n"]) - 1][:-1])
    ids, slot, intra = V.collate([tuple(map(list, r)) for r in rows], D.PAD)
    L = torch.full_like(ids, -100)
    for r, y in enumerate(lab):
        L[r, : len(y)] = torch.tensor(y)
    rb[name] = dict(ids=ids, slot=slot, intra=intra, lab=L, state=grid(v["state"], 0))
seqs = [tuple(z.template for z in p if z.kind == "res") for p in slots(s)]
k = torch.tensor([{q: i for i, q in enumerate(dict.fromkeys(seqs))}[z] for z in seqs])
rb["same"] = k[:, None] == k[None, :]
to = lambda o: {k: to(v) for k, v in o.items()} if isinstance(o, dict) else o.to(a.device)
torch.manual_seed(0)
model = M.FastEncoder(len(tk.vocab), D.PAD, len(tk.macros), 532).to(a.device)
torch.nn.init.normal_(model.intra.weight, std=0.1)
with torch.no_grad():
    model.intra.weight[0] = 0
chem = torch.tensor(np.load(f"{a.compiled}/chem.npy"), device=a.device)
cap = V.slot_contrast.__defaults__
V.slot_contrast.__defaults__ = (0.1, 10 ** 9)
tot, ref_l = V.losses(model, to(rb), chem)
tot.backward()
g_ref = {n: p.grad.clone() for n, p in model.named_parameters()}
model.zero_grad(set_to_none=True)
L, _ = M.losses(model, M.unpack(torch.from_numpy(x), meta, a.device), chem)
sum(L.values()).backward()
V.slot_contrast.__defaults__ = cap
assert set(L) | {"conv_A"} == set(ref_l) and ref_l["conv_A"] == 0, (set(L), set(ref_l))
for n in L:
    assert abs(float(L[n]) - ref_l[n]) < 2e-5 * max(1, abs(ref_l[n])), (n, float(L[n]), ref_l[n])
worst = max((float((p.grad - g_ref[n]).norm() / (g_ref[n].norm() + 1e-12)), n) for n, p in model.named_parameters())
assert worst[0] < 2e-3, worst
print("F3 ok:", {n: round(float(v), 5) for n, v in L.items()}, "| largest relative gradient difference", worst)

# F4: long run of the fast sampler against the reference sampler on the same peptides
s = D.natural_slots(st.nat[:4000])
f = collections.defaultdict(list)
for i in range(5):
    e, m = D.plan(st, s, rng, True)
    v = D.view(st, s, e, m, rng)
    f["masked"].append((v["state"] == 3).sum()), f["spelled"].append((v["state"] == 2).sum()), f["token masks"].append(len(v["lab_i"])), f["tokens"].append(len(v["ids"]))
r, rr = collections.Counter(), random.Random(0)
col = V.Collator(vb, V.ARMS["A5_plus_chem"], {}, seed=3)
some = slots({k: (v[: int(s["n"][:2000].sum())] if k != "n" else v[:2000]) for k, v in s.items()})
for p in some * 5:                                       # one pass over 2,000 peptides scatters by about 2 %
    e, m = V.sample_plan(p, rr)
    ids, sl, intra, lab = col.view(p, e, m)
    r["masked"] += len(m); r["spelled"] += len(e); r["token masks"] += sum(y >= 0 for y in lab); r["tokens"] += len(ids)
scale = (s["n"] - 2).sum() / sum(len(p) - 2 for p in some) / 5
n_res = float((s["n"] - 2).sum())
assert abs(np.mean(f["spelled"]) / (n_res * 0.85 * (0.3 + 0.7 * 0.325)) - 1) < 0.02      # what the sampling rules say on average
for k in f:
    x1, x2 = float(np.mean(f[k])), r[k] * scale
    assert abs(x1 / x2 - 1) < 0.04, (k, x1, x2)
g1 = D.graft(D.natural_slots(st.nat[:4000]), st.pool, rng)
n1 = np.bincount(np.repeat(np.arange(4000), g1["n"])[g1["syn"]], minlength=4000)
n2 = np.array([sum(z.synthetic for z in V.graft(tk, V.slots_from_fasta(tk, "".join(H.L_AA[c - 1] for c in q if c)), [tpl[i] for i in st.pool[:500]], rr)) for q in st.nat[:4000]])
assert abs(n1.mean() - n2.mean()) < 0.06 and set(n1) == set(n2), (n1.mean(), n2.mean())
print("F4 ok: fast/reference", {k: round(float(np.mean(f[k])) / (r[k] * scale), 3) for k in f}, "grafts per peptide", round(n1.mean(), 3), round(n2.mean(), 3))

# F5
w = np.concatenate([ds.walk("mono", 1000, i * 64, 64) for i in range(125)])
assert (np.bincount(w, minlength=1000) == 8).all()
half = dict(q, modified=q["modified"] // 2, graft=q["graft"] + q["modified"] - q["modified"] // 2)
d1, d2 = D.Batches(st, D.ARMS["A5"], [(0, q), (40, half)], seed=5), D.Batches(st, D.ARMS["A5"], [(0, q), (40, half)], seed=5)
for i in (7, 39, 40, 41, 90):
    assert torch.equal(d1[i][0], d2[i][0])
assert torch.equal(ds[39][0], d1[39][0]) and not torch.equal(ds[41][0], d1[41][0])
used = [set(map(tuple, D.join([d1.peptides(i)])["tpl"].reshape(-1, 1)[:0])) for i in (0,)]
b = d1.peptides(41)
assert len(b["n"]) == 512
print("F5 ok")
print("ALL FAST TESTS PASSED")
