"""Dual-view reference code: residue-level view (compact HELM) and SMILES view of the same peptide.

Needs hybrid_peptide_tokenizer.py (scheme="link") and a fitted vocabulary JSON.

A peptide is a list of Slot objects. Slot number = position index fed to the model, so the same residue
has the same position in every view. Slot 0 is <N_H>, slot L+1 is <C_OH>; for a linear natural peptide
the residue view is therefore token-for-token the PepBERT layout [SOS] A C D ... [EOS].
"""
from __future__ import annotations
import math
import random
import re
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import hybrid_peptide_tokenizer as H

MAX_INTRA = 63                       # intra-slot index is clipped here; 0 = "single-token residue"


@dataclass
class Slot:
    kind: str                        # "res" | "cap" | "chain"
    tok: str = ""                    # literal token for cap / chain slots
    template: str = ""               # monomer template with {R1} {R2} {R3}
    macro: str | None = None         # "<A>", "<dF>", "<meL>" ... or None when there is no single token
    links: dict = field(default_factory=dict)      # {"R3": "%91"}
    synthetic: bool = False          # put there by graft(): its identity must never be a prediction target


# ------------------------------------------------------------------ peptide -> slots

def slots_from_helm(tk: H.HybridPeptideTokenizer, helm: str) -> list[Slot]:
    out, prev = [], None
    for t, L, first, last, c in tk.residues(helm):
        if prev is not None and c != prev:
            out.append(Slot("chain", "<chain>"))
        prev = c
        if first and "R1" in t and "R1" not in L:
            out.append(Slot("cap", "<N_H>"))
        if (not first and "{R1}" not in t) or (not last and "{R2}" not in t):
            raise H.TokenizerError("chain interrupted")
        out.append(Slot("res", "", t, tk.by_template.get(t), L))
        if last and "{R2}" in t and "R2" not in L:
            out.append(Slot("cap", "<C_OH>"))
    return out


def slots_from_fasta(tk: H.HybridPeptideTokenizer, seq: str) -> list[Slot]:
    return ([Slot("cap", "<N_H>")]
            + [Slot("res", "", tk.macros[f"<{a}>"], f"<{a}>", {}) if f"<{a}>" in tk.macros
               else Slot("cap", "<unk>") for a in seq]          # X, B, Z, U, O: keeps the position, no loss
            + [Slot("cap", "<C_OH>")])


def graft_pool(templates):
    """Monomers that can replace a residue inside a chain: they need both backbone attachment points."""
    return [t for t in templates if "{R1}" in t and "{R2}" in t]


def graft(tk, slots, pool, rng, n_max=3, max_frac=0.34):
    """Semi-synthetic peptide: swap 1..n_max residues of a real backbone for random library monomers.

    The swapped position is random, so which monomer sits there cannot be predicted from the context:
    it is flagged synthetic and takes no part in the masked-residue loss. It still feeds chem, tok, conv, align.
    """
    res = [i for i, s in enumerate(slots) if s.kind == "res" and not s.links]
    if not res:
        return slots
    k = rng.randint(1, max(1, min(n_max, int(len(res) * max_frac))))
    out = list(slots)
    for i in rng.sample(res, k):
        t = rng.choice(pool)
        out[i] = Slot("res", "", t, tk.by_template.get(t), {}, True)
    return out


def quota(n_modified, steps, batch=512, natural=320, monomer=64, max_modified=96, max_passes=30):
    """Peptides per batch. Real modified peptides are few: cap how often each is seen, fill up with grafts."""
    rest = batch - natural - monomer
    mod = min(max_modified, rest, int(max_passes * n_modified / steps))
    return dict(natural=natural, modified=mod, graft=rest - mod, monomer=monomer)


def mixed_batches(tk, natural, modified, monomers, q, steps, seed=0):
    """Yield `steps` lists of peptides (each a list of Slot).

    natural: sequences; modified: HELM strings; monomers: templates; q: the dict from quota().
    Every pool is walked in a fresh random order per pass, so all items are seen equally often.
    Reference version: for real runs put it behind worker processes and bucket by length.
    """
    rng = random.Random(seed)

    def walk(pool):
        while True:
            for i in rng.sample(range(len(pool)), len(pool)):
                yield pool[i]
    nat, mod, mono, pool = walk(natural), walk(modified) if q["modified"] else None, walk(monomers), graft_pool(monomers)
    for _ in range(steps):
        b = [slots_from_fasta(tk, next(nat)) for _ in range(q["natural"])]
        b += [slots_from_helm(tk, next(mod)) for _ in range(q["modified"])]
        b += [graft(tk, slots_from_fasta(tk, next(nat)), pool, rng) for _ in range(q["graft"])]
        b += [lone_monomer(tk, next(mono)) for _ in range(q["monomer"])]
        yield b


# ------------------------------------------------------------------ slots -> token ids

class ViewBuilder:
    """expand = set of slots written as SMILES; mask = set of slots replaced by one <mask>."""

    def __init__(self, tk, n_variants=64, p_drop=0.1, seed=0):
        self.tk, self.v, self.p_drop = tk, tk.vocab, p_drop
        self.rng = random.Random(seed)
        self.unk = self.v["<unk>"]
        # spelling of a residue without a side-chain link does not depend on context: precompute it
        self.lut = {}
        for m, t in tk.macros.items():
            self.lut[m] = [self._ids(tk._spell(t, {}, False, False, 0 if k == 0 else p_drop, self.rng))
                           for k in range(n_variants)]

    def _ids(self, toks):
        return [self.v.get(t, self.unk) for t in toks]

    def _spell(self, s: Slot, train: bool):
        if s.macro and "R3" not in s.links:
            return self.lut[s.macro][self.rng.randrange(len(self.lut[s.macro])) if train else 0]
        return self._ids(self.tk._spell(s.template, s.links, False, False, self.p_drop if train else 0, self.rng))

    def build(self, slots, expand=(), mask=(), train=False, unk_nonmacro=False):
        """-> (token ids, slot index, intra-slot index). unk_nonmacro: the "no SMILES anywhere" arm."""
        ids, sl, intra = [], [], []
        for i, s in enumerate(slots):
            if s.kind != "res":
                piece, multi, ext = [self.v[s.tok]], False, []
            else:
                hidden = i in mask
                spelled = not hidden and (i in expand or s.macro is None) and not (s.macro is None and unk_nonmacro)
                if hidden:
                    piece = [self.v["<mask>"]]
                elif spelled:
                    piece = self._spell(s, train)
                else:
                    piece = [self.v[s.macro] if s.macro else self.unk]
                multi = spelled
                ext = []
                for k in sorted(s.links):          # R3 of a spelled residue is written inside <m>...</m>
                    if not (spelled and k == "R3"):
                        ext += [self.v[f"<{k}>"], self.v[s.links[k]]]
            ids += piece + ext
            sl += [i] * (len(piece) + len(ext))
            intra += ([min(j + 1, MAX_INTRA) for j in range(len(piece))] if multi else [0]) + [0] * len(ext)
        return ids, sl, intra


def sample_plan(slots, rng, p_mask=0.15, p_full=0.3, lo=0.15, hi=0.5, never_expand=()):
    """Which residues the mixed view masks and expands."""
    res = [i for i, s in enumerate(slots) if s.kind == "res"]
    mask = {i for i in res if rng.random() < p_mask}
    if len(mask) == len(res):                          # keep at least one visible residue
        mask.discard(rng.choice(res))
    p = 1.0 if rng.random() < p_full else rng.uniform(lo, hi)
    expand = {i for i in res if i not in mask and rng.random() < p and slots[i].macro not in never_expand}
    return expand, mask


def collate(views, pad):
    n, m = len(views), max(len(v[0]) for v in views)
    out = np.zeros((3, n, m), np.int64)
    out[0] = pad
    for r, v in enumerate(views):
        for c in range(3):
            out[c, r, : len(v[c])] = v[c]
    return tuple(torch.from_numpy(x) for x in out)


# ------------------------------------------------------------------ model

class PepLN(nn.Module):
    """PepBERT's LayerNormalization (unbiased std, eps outside the root); needed for exact weight reuse."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps, self.alpha, self.bias = eps, nn.Parameter(torch.ones(d)), nn.Parameter(torch.zeros(d))

    def forward(self, x):
        return self.alpha * (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + self.eps) + self.bias


class Block(nn.Module):
    def __init__(self, d, h, ff):
        super().__init__()
        self.h = h
        self.n1, self.n2 = PepLN(d), PepLN(d)
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
        self.f1, self.f2 = nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x, keep):
        B, T, D = x.shape
        y = self.n1(x)
        q, k, v = (w(y).view(B, T, self.h, D // self.h).transpose(1, 2) for w in (self.q, self.k, self.v))
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep[:, None, None, :])
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class DualViewEncoder(nn.Module):
    """PepBERT-large trunk (6 layers, 320, 8 heads, ff 640) + slot positions + four heads."""

    def __init__(self, vocab, pad, n_macro, c_dim, d=320, n=6, h=8, ff=640, max_slot=128, proj=128):
        super().__init__()
        self.d, self.pad = d, pad
        self.emb = nn.Embedding(vocab, d)
        self.intra = nn.Embedding(MAX_INTRA + 1, d, padding_idx=0)
        pos = torch.arange(max_slot).float()[:, None]
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe = torch.zeros(max_slot, d)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.blocks = nn.ModuleList(Block(d, h, ff) for _ in range(n))
        self.norm = PepLN(d)
        self.tok_head = nn.Linear(d, vocab)
        self.res_head = nn.Linear(d, n_macro)
        self.chem_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, c_dim))
        self.proj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, proj))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.zeros_(self.intra.weight)

    def forward(self, ids, slot, intra):
        keep = ids != self.pad
        x = self.emb(ids) * math.sqrt(self.d) + self.pe[slot] + self.intra(intra)
        for b in self.blocks:
            x = b(x, keep)
        return self.norm(x), keep

    @staticmethod
    def pool_slots(x, slot, keep, n_slot):
        """Mean of the token states of each slot -> (B, n_slot, d)."""
        B, T, D = x.shape
        w = keep.to(x.dtype)
        out = x.new_zeros(B, n_slot, D).scatter_add_(1, slot[..., None].expand(-1, -1, D), x * w[..., None])
        cnt = x.new_zeros(B, n_slot).scatter_add_(1, slot, w)
        return out / cnt.clamp(min=1)[..., None]


def load_pepbert(model: DualViewEncoder, sd: dict, vocab: dict, pep_vocab: dict):
    """Copy a PepBERT-large state dict into the trunk. [SOS]->[N_H], [EOS]->[C_OH], letters -> macros."""
    with torch.no_grad():
        src = sd["src_embed.embedding.weight"]
        for a, b in [("[SOS]", "<N_H>"), ("[EOS]", "<C_OH>"), ("[MASK]", "<mask>"), ("[PAD]", "<pad>"), ("[UNK]", "<unk>")] \
                + [(x, f"<{x}>") for x in H.L_AA]:
            model.emb.weight[vocab[b]] = src[pep_vocab[a]]
        for i, b in enumerate(model.blocks):
            p = f"encoder.layers.{i}."
            for q, w in zip((b.q, b.k, b.v, b.o), "qkvo"):
                q.weight.copy_(sd[p + f"self_attention_block.w_{w}.weight"])
            for q, w in ((b.f1, "linear_1"), (b.f2, "linear_2")):
                q.weight.copy_(sd[p + f"feed_forward_block.{w}.weight"])
                q.bias.copy_(sd[p + f"feed_forward_block.{w}.bias"])
            for q, j in ((b.n1, 0), (b.n2, 1)):
                q.alpha.copy_(sd[p + f"residual_connections.{j}.norm.alpha"])
                q.bias.copy_(sd[p + f"residual_connections.{j}.norm.bias"])
        model.norm.alpha.copy_(sd["encoder.norm.alpha"])
        model.norm.bias.copy_(sd["encoder.norm.bias"])


# ------------------------------------------------------------------ losses

def info_nce(a, b, same, tau=0.1):
    """Symmetric peptide-level contrast. same[i,j]=True marks pairs that must not be used as negatives."""
    a, b = F.normalize(a.float(), dim=-1), F.normalize(b.float(), dim=-1)
    s = a @ b.T / tau
    eye = torch.eye(len(a), dtype=torch.bool, device=a.device)
    s = s.masked_fill(same & ~eye, float("-inf"))
    y = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(s, y) + F.cross_entropy(s.T, y))


def slot_contrast(b, a, mono, tau=0.1, cap=1024):
    """Residue-level contrast: the SMILES state of a residue must find the letter state of the same residue.

    b, a: (N, d) paired slot states (mixed view, residue view). Pairs of the same monomer type are not
    negatives. The letter side is a stop-gradient target. Plain cosine is not used on purpose: both views
    share the slot position, so cosine is already about 0.8 before any training.
    """
    if len(b) > cap:
        k = torch.randperm(len(b), device=b.device)[:cap]
        b, a, mono = b[k], a[k], mono[k]
    s = F.normalize(b.float(), dim=-1) @ F.normalize(a.detach().float(), dim=-1).T / tau
    same = (mono[:, None] == mono[None, :]) & ~torch.eye(len(b), dtype=torch.bool, device=b.device)
    return F.cross_entropy(s.masked_fill(same, float("-inf")), torch.arange(len(b), device=b.device))


# ------------------------------------------------------------------ monomer chemistry vector

from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator, rdMolDescriptors as D

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512, includeChirality=True)
_NME = Chem.MolFromSmarts("[NX3;H0]([CH3])[#6]C(=O)")
_ALPHA = Chem.MolFromSmarts("[NX3,NX4+][CX4]C(=O)[OX2H1,NX3]")


def capped(template: str) -> Chem.Mol:
    """Acetyl on the N side, N-methylamide on the C side, H on R3: the residue as it sits in a chain."""
    s = H._cap(template, "R3")
    s = s.replace("{R1}", "CC(=O)" if "{R1}" in s else "").replace("{R2}", "NC")
    return Chem.MolFromSmiles(s)


def chem_vector(template: str) -> np.ndarray:
    """512 chiral Morgan counts (log1p) + 14 descriptors (z-score them over the library) + 6 flags."""
    m = capped(template)
    fp = np.log1p(_GEN.GetCountFingerprintAsNumPy(m).astype(np.float32))
    ds = [Descriptors.MolWt(m), Crippen.MolLogP(m), D.CalcTPSA(m), D.CalcNumHBD(m), D.CalcNumHBA(m),
          D.CalcNumRotatableBonds(m), Chem.GetFormalCharge(m), D.CalcNumAromaticRings(m), D.CalcNumRings(m),
          D.CalcFractionCSP3(m), m.GetNumHeavyAtoms(), Crippen.MolMR(m), D.CalcLabuteASA(m),
          sum(a.GetAtomicNum() in (9, 17, 35, 53) for a in m.GetAtoms())]
    free = Chem.MolFromSmiles(H._cap(template, "R3").replace("{R1}", "").replace("{R2}", "O"))
    hit = free.GetSubstructMatch(_ALPHA) if free else ()
    lab = "none"
    if hit:                                             # L/D by comparison with the glyceraldehyde rule: N, C(=O), R
        ca = free.GetAtomWithIdx(hit[1])
        if ca.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED:
            nb = [x.GetIdx() for x in ca.GetNeighbors()]
            ref = [hit[0], hit[2]] + [i for i in nb if i not in (hit[0], hit[2])]
            perm = [nb.index(i) for i in ref]
            inv = sum(perm[i] > perm[j] for i in range(len(perm)) for j in range(i + 1, len(perm))) % 2
            cw = (ca.GetChiralTag() == Chem.ChiralType.CHI_TETRAHEDRAL_CW) ^ bool(inv)
            lab = "cw" if cw else "ccw"
    flags = [lab == "cw", lab == "ccw", lab == "none", bool(hit),
             free is not None and free.HasSubstructMatch(Chem.MolFromSmarts("[NX3;H1]([CH3])[#6]")), "{R3}" in template]
    return np.concatenate([fp, np.array(ds, np.float32), np.array(flags, np.float32)])


def chem_loss(pred, target):
    """fingerprint direction + standardised descriptors + flags, each of order 1.

    One smooth-L1 over all 532 numbers would be about 0.01 (the fingerprint is mostly zeros) and would be
    drowned by the residue loss of about 3.
    """
    fp = 1 - F.cosine_similarity(pred[:, :512], target[:, :512], dim=-1)
    ds = F.smooth_l1_loss(pred[:, 512:526], target[:, 512:526], reduction="none").mean(-1)
    fl = F.binary_cross_entropy_with_logits(pred[:, 526:], target[:, 526:], reduction="none").mean(-1)
    return fp + ds + fl


def chem_table(templates):
    """(N, 532) float32, descriptor columns z-scored over these monomers and clipped to +-5."""
    x = np.stack([chem_vector(t) for t in templates])
    d = x[:, 512:526]
    x[:, 512:526] = np.clip((d - d.mean(0)) / (d.std(0) + 1e-6), -5, 5)
    return torch.tensor(x, dtype=torch.float32)


# ------------------------------------------------------------------ batch + training step

ARMS = {  # view A = residue level, view B = random SMILES expansion of the same peptide
    "A0_residue_only": dict(A=True, B=False, unk_nonmacro=True, align=False, chem=False),
    "A1_fixed_hybrid": dict(A=True, B=False, unk_nonmacro=False, align=False, chem=False),
    "A2_smiles_only": dict(A=False, B=True, unk_nonmacro=False, align=False, chem=False, p_full=1.0),
    "A3_two_views": dict(A=True, B=True, unk_nonmacro=False, align=False, chem=False),
    "A4_plus_align": dict(A=True, B=True, unk_nonmacro=False, align=True, chem=False),
    "A5_plus_chem": dict(A=True, B=True, unk_nonmacro=False, align=True, chem=True),
}
WEIGHTS = dict(res=1.0, conv=0.2, tok=0.5, align=0.2, nce=0.1, chem=0.2)


class Collator:
    def __init__(self, vb: ViewBuilder, arm: dict, chem_index: dict, p_mask=0.15, p_tok=0.15, never_expand=(), seed=0):
        self.vb, self.arm, self.ci, self.p_mask, self.p_tok, self.nx = vb, arm, chem_index, p_mask, p_tok, set(never_expand)
        self.rng = random.Random(seed)
        v = vb.v
        self.macro_id = {m: i for i, m in enumerate(vb.tk.macros)}
        self.special = {v["<m>"], v["</m>"]} | {v[x] for x in H.SPECIAL}

    def view(self, slots, expand, mask):
        ids, sl, intra = self.vb.build(slots, expand, mask, train=True, unk_nonmacro=self.arm["unk_nonmacro"])
        lab = [-100] * len(ids)
        for j, k in enumerate(intra):                       # token-level masking inside spelled residues only
            if k and ids[j] not in self.special and self.rng.random() < self.p_tok:
                lab[j], ids[j] = ids[j], self.vb.v["<mask>"]
        return ids, sl, intra, lab

    def __call__(self, peptides):
        n, S = len(peptides), max(map(len, peptides))
        out = {"macro": torch.full((n, S), -100), "mono": torch.full((n, S), -1),
               "synthetic": torch.zeros(n, S, dtype=torch.bool)}
        for r, sl in enumerate(peptides):
            for i, s in enumerate(sl):
                if s.kind == "res":
                    if s.macro:
                        out["macro"][r, i] = self.macro_id[s.macro]
                    out["mono"][r, i] = self.ci.get(s.template, -1)
                    out["synthetic"][r, i] = s.synthetic
        for name in "AB":
            if not self.arm[name]:
                continue
            rows, state = [], torch.zeros(n, S, dtype=torch.long)       # 0 other, 1 visible, 2 spelled, 3 masked
            for r, sl in enumerate(peptides):
                e, m = sample_plan(sl, self.rng, self.p_mask, self.arm.get("p_full", 0.3), never_expand=self.nx)
                if name == "A":
                    e = set()
                rows.append(self.view(sl, e, m))
                for i, s in enumerate(sl):
                    if s.kind == "res":
                        state[r, i] = 3 if i in m else 2 if (i in e or s.macro is None and not self.arm["unk_nonmacro"]) else 1
            ids, slot, intra = collate(rows, self.vb.v["<pad>"])
            lab = torch.full_like(ids, -100)
            for r, v in enumerate(rows):
                lab[r, : len(v[3])] = torch.tensor(v[3])
            out[name] = dict(ids=ids, slot=slot, intra=intra, lab=lab, state=state)
        seqs = [tuple(s.template for s in p if s.kind == "res") for p in peptides]
        key = {k: i for i, k in enumerate(dict.fromkeys(seqs))}
        k = torch.tensor([key[s] for s in seqs])
        out["same"] = k[:, None] == k[None, :]
        return out


def _mean(x):
    return x.mean() if x.numel() else x.sum()


def losses(model: DualViewEncoder, b: dict, chem_tab, w=WEIGHTS, align=True, chem=True):
    """Every term is a mean over its own positions; a term with no positions contributes 0."""
    L, S, h = {}, b["macro"].shape[1], {}
    for name in "AB":
        if name not in b:
            continue
        v = b[name]
        x, keep = model(v["ids"], v["slot"], v["intra"])
        z = model.pool_slots(x, v["slot"], keep, S)
        h[name] = z
        for tag, st, wt in (("res", 3, w["res"]), ("conv", 2, w["conv"])):
            m = (v["state"] == st) & (b["macro"] >= 0)
            if tag == "res":
                m &= ~b["synthetic"]                     # a grafted residue is random: nothing to predict
            L[f"{tag}_{name}"] = wt * _mean(F.cross_entropy(model.res_head(z[m]).float(), b["macro"][m], reduction="none"))
        m = v["lab"] >= 0
        L[f"tok_{name}"] = w["tok"] * _mean(F.cross_entropy(model.tok_head(x[m]).float(), v["lab"][m], reduction="none"))
        if chem:
            m = (v["state"] >= 1) & (b["mono"] >= 0)     # letters too: this is what ties a letter to a structure
            L[f"chem_{name}"] = w["chem"] * _mean(chem_loss(model.chem_head(z[m]).float(), chem_tab[b["mono"][m]]))
    if align and len(h) == 2:
        m = (b["B"]["state"] == 2) & (b["A"]["state"] == 1)      # spelled in B, visible letter in A
        if m.any():
            L["align"] = w["align"] * slot_contrast(h["B"][m], h["A"][m], b["macro"][m])
        r = (b["B"]["state"] > 0).to(x.dtype)[..., None]
        pa, pb = ((h[k] * r).sum(1) / r.sum(1).clamp(min=1) for k in "AB")
        L["nce"] = w["nce"] * info_nce(model.proj(pa), model.proj(pb), b["same"])
    return sum(L.values()), {k: float(v.detach()) for k, v in L.items()}


@torch.no_grad()
def heldout_residue_probe(model, vb, seqs, letters, device="cpu", space="state"):
    """Spell ONE residue as SMILES, then ask which of the 20 letters gives the closest slot state in the same context.

    space="state": the slot states themselves. space="chem": the chem_head output, fingerprint part.
    Returns {letter: (top-1 accuracy, n)}. Chance is 5 %.
    """
    model.eval()
    hit = {}
    for s in seqs:
        for i, a in enumerate(s):
            if a not in letters:
                continue
            base = slots_from_fasta(vb.tk, s)
            views = [vb.build(base, expand={i + 1})]
            for c in H.L_AA:
                views.append(vb.build(slots_from_fasta(vb.tk, s[:i] + c + s[i + 1:])))
            ids, slot, intra = (t.to(device) for t in collate(views, vb.v["<pad>"]))
            x, keep = model(ids, slot, intra)
            z = model.pool_slots(x, slot, keep, len(base))[:, i + 1].float()
            if space == "chem":
                z = model.chem_head(z)[:, :512]
            z = F.normalize(z, dim=-1)
            ok = H.L_AA[int((z[1:] @ z[0]).argmax())] == a
            k, n = hit.get(a, (0, 0))
            hit[a] = (k + ok, n + 1)
            break                                        # one position per peptide
    model.train()
    return {a: (k / n, n) for a, (k, n) in sorted(hit.items())}


@torch.no_grad()
def unseen_monomer_retrieval(model, vb, unseen, library, device="cpu"):
    """Write a never-seen monomer as SMILES on its own, predict its fingerprint, rank the true structure.

    unseen: templates kept out of pretraining. library: all templates (seen + unseen).
    Random median rank is len(library)/2. Needs an arm trained with chem=True.
    """
    model.eval()
    tab = F.normalize(torch.tensor(np.stack([chem_vector(t)[:512] for t in library])), dim=-1).to(device)
    ranks, cos = [], []
    for t in unseen:
        s = lone_monomer(vb.tk, t)
        i = next(j for j, x in enumerate(s) if x.kind == "res")
        ids, slot, intra = (x.to(device) for x in collate([vb.build(s, expand={i})], vb.v["<pad>"]))
        x, keep = model(ids, slot, intra)
        p = F.normalize(model.chem_head(model.pool_slots(x, slot, keep, len(s))[:, i]).float()[:, :512], dim=-1)[0]
        sc = tab @ p
        j = library.index(t)
        ranks.append(int((sc > sc[j]).sum()) + 1)
        cos.append(float(sc[j]))
    model.train()
    r = np.array(ranks)
    return dict(n=len(r), top1=float((r == 1).mean()), top10=float((r <= 10).mean()), median_rank=float(np.median(r)), cos=float(np.mean(cos)))


def lone_monomer(tk, template):
    """A monomer as a one-residue peptide."""
    return ([Slot("cap", "<N_H>")] if "{R1}" in template else []) + [Slot("res", "", template, tk.by_template.get(template), {})] \
        + ([Slot("cap", "<C_OH>")] if "{R2}" in template else [])
