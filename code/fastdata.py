"""Vectorised batch builder: the same peptides and the same two views as dual_view.mixed_batches / Collator, assembled with numpy.

One batch = one flat slot table (residues, caps, chain separators of all peptides) and, per view, a flat token list. Rows of both views are
sorted by length and cut into a few rectangles, so little padding is computed. What a batch contains depends only on (seed, step, quota
schedule), never on the number of workers. test_fast.py compares every piece with the reference code.
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hybrid_peptide_tokenizer as H

N_VAR, PLACE, MAX_INTRA = 64, 65535, 63
VOCAB = json.load(open(f"{HERE}/plan_c_vocab.json"))["vocab"]
PAD, MASK, UNK, NH, COH = (VOCAB[t] for t in ("<pad>", "<mask>", "<unk>", "<N_H>", "<C_OH>"))
RK = [VOCAB[t] for t in ("<R1>", "<R2>", "<R3>")]
LINK = np.array([0] + [VOCAB[t] for t in H.LINKS], np.int32)
SPECIAL = np.zeros(len(VOCAB), bool)
SPECIAL[[VOCAB[t] for t in H.SPECIAL]] = True                          # <m>, </m> and the link labels are in H.SPECIAL
PARTS = "ids pos intra gslot cnt res_i res_y conv_i conv_y tok_i tok_y chem_i chem_t align_i align_y pep_i pep_p nres key".split()


def _spans(start, n):
    """concatenation of the ranges start[i] .. start[i]+n[i]"""
    e = np.cumsum(n)
    return np.repeat(start - (e - n), n) + np.arange(e[-1] if len(e) else 0)


class Store:
    """Read-only arrays shared by all workers."""

    def __init__(self, compiled, natural, index="idx_small.npy", extra="extra_helm.npy"):
        z = np.load(f"{compiled}/lut.npz")
        self.flat, self.start, self.len, self.r3, self.mac_tok, self.mac_cls = z["flat"], z["start"], z["len"], z["r3"], z["macro_tok"], z["macro_cls"]
        self.chem_ok = z["chem_ok"]
        self.mono = np.flatnonzero(z["monomer"])
        self.pool = np.flatnonzero(z["monomer"] & z["has_r1"] & z["has_r2"])
        self.pep = {k: dict(np.load(f"{compiled}/pep_{k}.npz")) for k in ("modified_pretrain", "modified_valid", "monomer")}
        s = np.load(f"{natural}/seq_all.npy", mmap_mode="r")
        self.nat = np.asarray(s[np.load(f"{natural}/{index}")]) if index else s
        if extra:
            self.nat = np.concatenate([self.nat, np.load(f"{natural}/{extra}")])
        self.nat_valid = np.asarray(s[np.load(f"{natural}/idx_valid.npy")])
        g = np.random.default_rng(12345)
        self.h_tpl, self.h_pos = g.integers(1, 2 ** 62, len(self.mac_tok), dtype=np.uint64), g.integers(1, 2 ** 62, 512, dtype=np.uint64) | np.uint64(1)

    n_modified = property(lambda self: len(self.pep["modified_pretrain"]["off"]) - 1)


# ------------------------------------------------------------------ peptides -> slot table

def natural_slots(seq):
    n = (seq > 0).sum(1) + 2
    off = np.concatenate([[0], np.cumsum(n)])
    lit, tpl = np.full(off[-1], -1, np.int32), np.full(off[-1], -1, np.int32)
    lit[off[:-1]], lit[off[1:] - 1] = NH, COH
    tpl[lit < 0] = seq[seq > 0].astype(np.int32) - 1                    # templates 0..19 are the 20 letters, in the order of the codes 1..20
    return dict(n=n, lit=lit, tpl=tpl, link=np.zeros((off[-1], 3), np.int8), syn=np.zeros(off[-1], bool))


def graft(s, pool, rng, n_max=3, max_frac=0.34):
    """dual_view.graft for a whole table of plain natural peptides: swap 1..n_max random residues for random library monomers"""
    res = np.flatnonzero(s["tpl"] >= 0)
    pep = np.repeat(np.arange(len(s["n"])), s["n"] - 2)
    L = s["n"] - 2
    k = rng.integers(1, np.maximum(1, np.minimum(n_max, (L * max_frac).astype(int))) + 1)
    order = np.lexsort((rng.random(len(res)), pep))
    rank = np.arange(len(res)) - np.repeat(np.cumsum(L) - L, L)
    hit = res[order[rank < k[pep]]]
    s["tpl"][hit] = pool[rng.integers(0, len(pool), len(hit))]
    s["syn"][hit] = True
    return s


def gather(t, i):
    n = t["off"][i + 1] - t["off"][i]
    j = _spans(t["off"][i], n)
    return dict(n=n, lit=t["lit"][j].astype(np.int32), tpl=t["tpl"][j], link=t["link"][j], syn=np.zeros(len(j), bool))


def join(parts):
    parts = [p for p in parts if len(p["n"])]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ------------------------------------------------------------------ slot table -> one view

def plan(st, s, rng, expand, p_mask=0.15, p_full=0.3, lo=0.15, hi=0.5, never=None):
    """which residues are masked / written as SMILES (dual_view.sample_plan)"""
    P, S = len(s["n"]), len(s["tpl"])
    pep, res = np.repeat(np.arange(P), s["n"]), s["tpl"] >= 0
    ri = np.flatnonzero(res)
    mask = res & (rng.random(S) < p_mask)
    nres, nm = np.bincount(pep[ri], minlength=P), np.bincount(pep[mask], minlength=P)
    full = np.flatnonzero((nm == nres) & (nres > 0))                    # keep at least one visible residue
    if len(full):
        first = np.cumsum(nres) - nres
        mask[ri[first[full] + (rng.random(len(full)) * nres[full]).astype(int)]] = False
    exp = np.zeros(S, bool)
    if expand:
        p = np.where(rng.random(P) < p_full, 1.0, rng.uniform(lo, hi, P))
        exp = res & ~mask & (rng.random(S) < p[pep])
        if never is not None:
            exp &= ~never[s["tpl"]]
    return exp, mask


def view(st, s, exp, mask, rng, unk_nonmacro=False, p_tok=0.15, variant=None):
    """-> flat tokens of one view (ViewBuilder.build + the token masking of Collator.view)"""
    tpl, link = s["tpl"], s["link"]
    S = len(tpl)
    res = tpl >= 0
    t = np.where(res, tpl, 0)
    mac = res & (st.mac_tok[t] >= 0)
    spelled = res & ~mask & (exp | ~mac) & ~(res & ~mac & unk_nonmacro)
    one = np.where(~res, s["lit"], np.where(mask, MASK, np.where(mac, st.mac_tok[t], UNK)))
    e = np.where(link[:, 2] > 0, st.r3[t], t)[spelled]
    assert (e >= 0).all()
    e = e.astype(np.int64) * N_VAR + (rng.integers(0, N_VAR, len(e)) if variant is None else variant)
    n1, sp = np.ones(S, np.int64), np.flatnonzero(spelled)
    n1[sp] = st.len[e]
    has = link > 0
    has3 = has[:, 2] & ~spelled                                         # the R3 label of a spelled residue is written inside <m>...</m>
    tot = n1 + 2 * (has[:, 0].astype(np.int64) + has[:, 1] + has3)
    o = np.cumsum(tot) - tot
    T = int(tot.sum())
    ids, intra = np.zeros(T, np.int32), np.zeros(T, np.int32)
    ids[o[~spelled]] = one[~spelled]
    if len(sp):
        n = n1[sp]
        val = st.flat[_spans(st.start[e], n)].astype(np.int32)
        ph = val == PLACE
        if ph.any():
            val[ph] = LINK[np.repeat(link[sp, 2], n)[ph]]
        dst = _spans(o[sp], n)
        ids[dst] = val
        intra[dst] = np.minimum(_spans(np.ones(len(n), np.int64), n), MAX_INTRA)
    if has.any():
        q = o + n1
        for k, c in enumerate((has[:, 0], has[:, 1], has3)):
            i = np.flatnonzero(c)
            ids[q[i]], ids[q[i] + 1] = RK[k], LINK[link[i, k]]
            q[i] += 2
    lab = np.flatnonzero((intra > 0) & ~SPECIAL[ids])
    lab = lab[rng.random(len(lab)) < p_tok]
    y = ids[lab]
    ids[lab] = MASK
    state = np.where(~res, 0, np.where(mask, 3, np.where(spelled, 2, 1)))
    return dict(ids=ids, intra=intra, tot=tot, lab_i=lab, lab_y=y, state=state)


def cuts(n, overhead=3000):
    """rows sorted by length -> list of (rows, width): rectangles that minimise padded tokens + a fixed cost per rectangle"""
    w, c = np.unique((n + 7) // 8 * 8, return_counts=True)
    cum = np.concatenate([[0], np.cumsum(c)])
    best, back = np.zeros(len(w) + 1), np.zeros(len(w) + 1, int)
    for j in range(1, len(w) + 1):
        cost = best[:j] + (cum[j] - cum[:j]) * w[j - 1] * (1 + w[j - 1] / 1500) + overhead
        back[j] = np.argmin(cost)
        best[j] = cost[back[j]]
    out, j = [], len(w)
    while j:
        out.append((int(cum[j] - cum[back[j]]), int(w[j - 1])))
        j = back[j]
    return out[::-1]


def pack(st, s, views, rng, align=True, chem=True, cap=1024, chem_in=False):
    """slot table + views -> (int32 vector, meta) ready for the GPU. Slot numbers of the second view are shifted by S.
    chem_in: intra also carries the row of the monomer in the chemistry table for every visible residue (chem_input.py)"""
    P, S, V = len(s["n"]), len(s["tpl"]), len(views)
    pep, off = np.repeat(np.arange(P), s["n"]), np.cumsum(s["n"]) - s["n"]
    pos = np.arange(S) - off[pep]
    t = np.where(s["tpl"] >= 0, s["tpl"], 0)
    cls = np.where(s["tpl"] >= 0, st.mac_cls[t], -1)
    tot = np.concatenate([v["tot"] for v in views.values()])
    ids, intra = (np.concatenate([v[k] for v in views.values()]) for k in ("ids", "intra"))
    slot = np.repeat(np.arange(S * V), tot)
    if chem_in:
        seen = np.concatenate([(v["state"] == 1) | (v["state"] == 2) for v in views.values()])
        intra = intra + (MAX_INTRA + 1) * np.where(seen & np.tile((s["tpl"] >= 0) & st.chem_ok[t], V), np.tile(t, V) + 1, 0)[slot]
    row_n = np.add.reduceat(tot, np.concatenate([off + S * i for i in range(V)]))
    order = np.argsort(row_n, kind="stable")
    shapes, base, r0, b0 = cuts(row_n[order]), np.empty(P * V, np.int64), 0, 0
    for R, W in shapes:
        base[order[r0:r0 + R]] = b0 + np.arange(R) * W
        r0, b0 = r0 + R, b0 + R * W
    dst = _spans(base, row_n)                                          # where each token goes in the padded rectangles
    a = {k: np.zeros(b0, np.int32) for k in ("pos", "intra")}
    a["ids"], a["gslot"] = np.full(b0, PAD, np.int32), np.full(b0, S * V, np.int32)
    a["ids"][dst], a["pos"][dst], a["intra"][dst], a["gslot"][dst] = ids, np.tile(pos, V)[slot], intra, slot
    a["cnt"] = tot
    meta, tb = dict(S=S, P=P, shapes=shapes, terms=[], tokens=len(ids)), 0
    acc = {k: [] for k in ("res_i", "res_y", "conv_i", "conv_y", "tok_i", "tok_y", "chem_i", "chem_t")}
    for i, (name, v) in enumerate(views.items()):
        r = np.flatnonzero((v["state"] == 3) & (cls >= 0) & ~s["syn"])  # a grafted residue is random: nothing to predict
        c = np.flatnonzero((v["state"] == 2) & (cls >= 0))
        m = np.flatnonzero((v["state"] >= 1) & st.chem_ok[t]) if chem else r[:0]
        for k, x, y in (("res", r + i * S, cls[r]), ("conv", c + i * S, cls[c]), ("tok", dst[v["lab_i"] + tb], v["lab_y"]), ("chem", m + i * S, t[m])):
            acc[k + "_i"].append(x)
            acc["chem_t" if k == "chem" else k + "_y"].append(y)
            meta["terms"].append((f"{k}_{name}", k, len(x)))
        tb += len(v["ids"])
    a |= {k: np.concatenate(x) for k, x in acc.items()}
    if align and V == 2:
        A, B = views["A"]["state"], views["B"]["state"]
        i = np.flatnonzero((B == 2) & (A == 1))                          # spelled in B, visible letter in A
        if len(i) > cap:
            i = np.sort(rng.choice(i, cap, replace=False))
        a["align_i"], a["align_y"] = i, cls[i]
        ri = np.flatnonzero(s["tpl"] >= 0)
        h = np.zeros(P, np.uint64)
        rank = np.arange(len(ri)) - np.repeat(np.cumsum(k := np.bincount(pep[ri], minlength=P)) - k, k)
        np.add.at(h, pep[ri], st.h_tpl[s["tpl"][ri]] * st.h_pos[rank])  # same residue sequence -> same key: never a negative pair
        a["pep_i"], a["pep_p"], a["nres"], a["key"] = ri, pep[ri], k, np.unique(h, return_inverse=True)[1]
    meta["n"] = [len(a[k]) if k in a else 0 for k in PARTS]
    return np.concatenate([a[k].astype(np.int32) for k in PARTS if k in a]), meta


# ------------------------------------------------------------------ batches

ARMS = {
    "A0": dict(views="A", unk_nonmacro=True, align=False, chem=False), "A1": dict(views="A", align=False, chem=False),
    "A2": dict(views="B", p_full=1.0, align=False, chem=False), "A3": dict(views="AB", align=False, chem=False),
    "A4": dict(views="AB", align=True, chem=False), "A5": dict(views="AB", align=True, chem=True),
    # second small round (results/P1b_plan.md): the chemistry numbers of every visible residue are an input
    "A6": dict(views="AB", align=True, chem=False, chem_in=True), "A7": dict(views="A", unk_nonmacro=True, align=False, chem=False, chem_in=True),
}


class Batches(torch.utils.data.Dataset):
    """item = step number. schedule: [(first step, quota)], quota = natural, modified, graft, monomer and extra (plain natural peptides that
    replace the monomers in arm A0; drawn from their own walk, so that everything else stays identical between the arms)."""

    def __init__(self, st, arm, schedule, seed, never_expand=()):
        self.st, self.arm, self.schedule, self.seed, self.cache = st, arm, schedule, seed, {}
        self.never = np.zeros(len(st.mac_tok), bool)
        self.never[np.isin(st.mac_tok, [VOCAB[t] for t in never_expand])] = True

    def walk(self, name, N, start, n):
        """n items of an endless walk over N items, in a new random order in every pass"""
        pos = np.arange(start, start + n)
        out = np.empty(n, np.int64)
        for q in np.unique(pos // N):
            if (name, q) not in self.cache:
                self.cache = {k: v for k, v in self.cache.items() if k[0] != name or k[1] >= q - 1}
                self.cache[name, q] = np.random.default_rng([self.seed, sum(map(ord, name)), int(q)]).permutation(N).astype(np.int32)
            m = pos // N == q
            out[m] = self.cache[name, q][pos[m] - q * N]
        return out

    def peptides(self, step):
        st, at = self.st, dict(nat=0, mod=0, mono=0, extra=0)
        for i, (s0, q) in enumerate(self.schedule):
            use = dict(nat=q["natural"] + q["graft"], mod=q["modified"], mono=q["monomer"], extra=q.get("extra", 0))
            s1 = min(step, self.schedule[i + 1][0]) if i + 1 < len(self.schedule) else step
            at = {k: at[k] + (s1 - s0) * use[k] for k in at}
            if s1 == step:
                break
        rng = np.random.default_rng([self.seed, 1, step])
        nat = st.nat[self.walk("nat", len(st.nat), at["nat"], use["nat"])]
        p = [natural_slots(nat[: q["natural"]]), gather(st.pep["modified_pretrain"], self.walk("mod", st.n_modified, at["mod"], use["mod"]))]
        if q["graft"]:
            p.append(graft(natural_slots(nat[q["natural"]:]), st.pool, rng))
        if q["monomer"]:
            p.append(gather(st.pep["monomer"], st.mono[self.walk("mono", len(st.mono), at["mono"], use["mono"])]))
        if use["extra"]:
            p.append(natural_slots(st.nat[self.walk("extra", len(st.nat), at["extra"], use["extra"])]))
        return join(p)

    def build(self, s, rng):
        a, v = self.arm, {}
        for name in a["views"]:
            e, m = plan(self.st, s, rng, name == "B", p_full=a.get("p_full", 0.3), never=self.never)
            v[name] = view(self.st, s, e, m, rng, a.get("unk_nonmacro", False))
        return pack(self.st, s, v, rng, a["align"], a["chem"], chem_in=a.get("chem_in", False))

    def __getitem__(self, step):
        x, meta = self.build(self.peptides(step), np.random.default_rng([self.seed, 2, step]))
        return torch.from_numpy(x), meta


def valid_batches(ds, size=512):
    """fixed validation batches: 20,000 natural and 3,000 modified peptides, same masks at every evaluation and for every run of an arm"""
    out = {}
    for part, n in (("natural", len(ds.st.nat_valid)), ("modified", len(ds.st.pep["modified_valid"]["off"]) - 1)):
        for i in range(0, n, size):
            j = np.arange(i, min(i + size, n))
            s = natural_slots(ds.st.nat_valid[j]) if part == "natural" else gather(ds.st.pep["modified_valid"], j)
            out.setdefault(part, []).append(ds.build(s, np.random.default_rng([777, len(part), i])))
    return out
