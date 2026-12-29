"""Chemistry numbers as INPUT: versions A6 (= A4 + this) and A7 (= A0 + this) of the second small round, results/P1b_plan.md.

Every token of a visible residue gets chem_in(c) added to its embedding, c = the 532 numbers of dual_view.chem_vector for the monomer in that slot,
descriptors scaled as in the training table. Masked residues, end groups, chain separators and letters without a structure (X, B, Z, U, O) get nothing.
chem_in is one linear layer without bias that starts at zero: before training the model is exactly the version it is built on, and fingerprint bits that
never occur in training stay without effect.

The number of the monomer travels inside the third input of the model: intra + 64 * row, row 0 = nothing. So the batches, the collator and the evaluation
code of all other versions stay as they are.
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dual_view as V
import fastmodel as M

BASE = V.MAX_INTRA + 1


class _Chem:
    def __init__(self, *a, table, **k):
        """table: (1 + monomers, 532), row 0 = zeros"""
        super().__init__(*a, **k)
        state = torch.get_rng_state()                                   # everything drawn after this (classification head) stays as in the other versions
        self.chem_in = nn.Linear(table.shape[1], self.d, bias=False)
        torch.set_rng_state(state)
        nn.init.zeros_(self.chem_in.weight)
        assert not table[0].any()
        self.register_buffer("rows", table.float(), persistent=False)

    def embed(self, ids, slot, intra):
        return self.emb(ids) * math.sqrt(self.d) + self.pe[slot] + self.intra(intra % BASE) + self.chem_in(self.rows[intra // BASE])


class ChemEncoder(_Chem, V.DualViewEncoder):
    """for the evaluation"""

    def forward(self, ids, slot, intra):
        keep = ids != self.pad
        x = self.embed(ids, slot, intra)
        for b in self.blocks:
            x = b(x, keep)
        return self.norm(x), keep


class ChemFast(_Chem, M.FastEncoder):
    """for pretraining"""

    def encode(self, ids, pos, intra):
        mask = (ids != self.pad)[:, None, None, :]
        x = self.embed(ids, pos, intra)
        for b in self.blocks:
            x = M.block(b, x, mask)
        return M.ln(self.norm, x)


class ChemViewBuilder(V.ViewBuilder):
    """ViewBuilder that also writes the row of the monomer into the third output; rows are computed when a monomer is met for the first time"""

    def __init__(self, tk, scale, **k):
        super().__init__(tk, **k)
        self.mean, self.std, self.index, self.vec, self.failed = np.array(scale["mean"]), np.array(scale["std"]), {}, [np.zeros(532, np.float32)], []

    def row(self, template):
        if template not in self.index:
            try:
                x = V.chem_vector(template)
                ok = np.isfinite(x).all()
            except Exception:
                ok = False
            if not ok:                                                  # reported by table(); treated like a letter without a structure
                self.failed.append(template)
                self.index[template] = 0
                return 0
            x[512:526] = np.clip((x[512:526] - self.mean) / (self.std + 1e-6), -5, 5)
            self.index[template] = len(self.vec)
            self.vec.append(x.astype(np.float32))
        return self.index[template]

    def table(self):
        if self.failed:
            print("no chemistry numbers for", self.failed, flush=True)
        return torch.tensor(np.stack(self.vec))

    def build(self, slots, expand=(), mask=(), train=False, unk_nonmacro=False):
        ids, sl, intra = super().build(slots, expand, mask, train, unk_nonmacro)
        r = [self.row(s.template) if s.kind == "res" and i not in mask else 0 for i, s in enumerate(slots)]
        return ids, sl, [k + BASE * r[i] for k, i in zip(intra, sl)]


def training_table(compiled, device="cpu"):
    x = np.load(f"{compiled}/chem.npy")
    return torch.tensor(np.concatenate([np.zeros((1, x.shape[1]), np.float32), x]), device=device)


def load(ckpt, tk, device="cpu"):
    """checkpoint of any version -> (function that makes its view builder, function that makes its encoder once all views are built)"""
    c = torch.load(ckpt, map_location="cpu")
    shape = (len(tk.vocab), tk.vocab["<pad>"], len(tk.macros), 532)

    def builder(tk, **k):
        return ChemViewBuilder(tk, c["chem_scale"], **k) if "chem_scale" in c else V.ViewBuilder(tk, **k)

    def encoder(vb):
        m = ChemEncoder(*shape, table=vb.table(), **c["arch"]) if "chem_scale" in c else V.DualViewEncoder(*shape, **c["arch"])
        m.load_state_dict(c["model"])
        return m.to(device)
    return builder, encoder
