"""dual_view.DualViewEncoder with the same weights and the same arithmetic, but fused kernels and no CPU-GPU synchronisation inside a step."""
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dual_view as V
import fastdata as D


def ln(m, x):
    """PepLN: unbiased standard deviation, eps outside the root. The fused kernel uses the biased one, hence the factor."""
    d = x.shape[-1]
    return F.layer_norm(x, (d,), m.alpha * math.sqrt((d - 1) / d), m.bias, 1e-12)


def block(b, x, mask):
    B, T, C = x.shape
    q, k, v = F.linear(ln(b.n1, x), torch.cat([b.q.weight, b.k.weight, b.v.weight])).view(B, T, 3, b.h, C // b.h).permute(2, 0, 3, 1, 4).unbind(0)
    x = x + b.o(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(B, T, C))
    return x + b.f2(F.gelu(b.f1(ln(b.n2, x))))


class FastEncoder(V.DualViewEncoder):
    def encode(self, ids, pos, intra):
        mask = (ids != self.pad)[:, None, None, :]
        x = self.emb(ids) * math.sqrt(self.d) + self.pe[pos] + self.intra(intra)
        for b in self.blocks:
            x = block(b, x, mask)
        return ln(self.norm, x)

    def heads(self, b):
        """-> token states of all rectangles (flat), slot states (views x slots, d)"""
        X, o = [], 0
        for R, W in b["shapes"]:
            X.append(self.encode(*(b[k][o:o + R * W].view(R, W) for k in ("ids", "pos", "intra"))).float().reshape(R * W, self.d))
            o += R * W
        X = torch.cat(X)
        n = len(b["cnt"])
        Z = X.new_zeros(n + 1, self.d).index_add(0, b["gslot"], X)[:n] / b["cnt"][:, None]
        return X, Z


def unpack(x, meta, device="cuda"):
    """int32 vector from fastdata.pack -> dict of tensors on the device"""
    x = x.to(device, non_blocking=True)
    b, o = dict(shapes=meta["shapes"], S=meta["S"], P=meta["P"], terms=meta["terms"], tokens=meta["tokens"]), 0
    for k, n in zip(D.PARTS, meta["n"]):
        b[k] = x[o:o + n]
        o += n
    return b


def losses(model, b, chem_tab, w=V.WEIGHTS, align=True):
    """dual_view.losses on a packed batch. -> ({term: weighted loss}, {term: number of positions})"""
    X, Z = model.heads(b)
    L, n, o = {}, {}, dict(res=0, conv=0, tok=0, chem=0)
    for name, k, c in b["terms"]:
        s = slice(o[k], o[k] + c)
        o[k] += c
        if not c:
            continue
        i = b[k + "_i"][s]
        if k == "chem":
            v = V.chem_loss(model.chem_head(Z[i]).float(), chem_tab[b["chem_t"][s]]).mean()
        elif k == "tok":
            v = F.cross_entropy(model.tok_head(X[i]).float(), b["tok_y"][s].long())
        else:
            v = F.cross_entropy(model.res_head(Z[i]).float(), b[k + "_y"][s].long())
        L[name], n[name] = w[k] * v, c
    if align and len(b["key"]):
        S, i = b["S"], b["align_i"]
        if len(i):
            L["align"], n["align"] = w["align"] * V.slot_contrast(Z[S + i], Z[i], b["align_y"]), len(i)
        p = [Z.new_zeros(b["P"], model.d).index_add(0, b["pep_p"], Z[v * S + b["pep_i"]]) / b["nres"][:, None] for v in (0, 1)]
        L["nce"], n["nce"] = w["nce"] * V.info_nce(model.proj(p[0]), model.proj(p[1]), b["key"][:, None] == b["key"][None, :]), b["P"]
    return L, n
