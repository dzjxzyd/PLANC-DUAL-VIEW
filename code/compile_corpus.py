"""Text corpora -> integer arrays for the fast batch builder (fastdata.py).

    python compile_corpus.py --corpus data/corpus --helmbert third_party/HELM-BERT --out data/compiled [--workers 28]

Writes  templates.json  every monomer template that can occur: the 76 single-token residues first, then the rest
        lut.npz         64 spellings (token ids) per template, the first without, the others with BPE-dropout 0.1; templates that are
                        linked through R3 in a real peptide get a second set in which the ring-closure label is a placeholder
        pep_*.npz       modified_pretrain, modified_valid and lone monomers as slot tables
        chem.npy        532 chemistry numbers per template (dual_view.chem_table; z-scores over the training monomers)
        info.json       counts, including everything that could not be used
"""
import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dual_view as V
import hybrid_peptide_tokenizer as H
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")
HERE = os.path.dirname(os.path.abspath(__file__))
N_VAR, P_DROP, PLACE, MAX_SLOT = 64, 0.1, 65535, 128


def init(lib):
    global TK
    TK = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", lib)


def pep(helm):
    """-> list of (literal token or None, template or None, label of R1, R2, R3 as 0 or 1..9), or an error text"""
    try:
        out = []
        for s in V.slots_from_helm(TK, helm):
            lab = [H.LINKS.index(s.links[k]) + 1 if k in s.links else 0 for k in ("R1", "R2", "R3")]
            out.append((s.tok, None, 0, 0, 0) if s.kind != "res" else (None, s.template, *lab))
        return out
    except Exception as e:
        return f"{type(e).__name__}: {e}"[:80]


def spell(job):
    """64 token-id spellings of one template; label placeholder PLACE when it is linked through R3"""
    t, linked, seed = job
    rng, v, unk = random.Random(seed), TK.vocab, TK.vocab["<unk>"]
    out = []
    for k in range(N_VAR):
        ids = [v.get(x, unk) for x in TK._spell(t, {"R3": "%91"} if linked else {}, False, False, 0 if k == 0 else P_DROP, rng)]
        out.append([PLACE if linked and i == v["%91"] else i for i in ids])
    return out, sum(i == unk for i in out[0])


def chem(t):
    try:
        x = V.chem_vector(t)
        return x if np.isfinite(x).all() else None
    except Exception:
        return None


def table(peps, tid, lit):
    """slot table of many peptides: offsets, literal token (-1 for residues), template (-1 for caps), link labels"""
    n = np.array([len(p) for p in peps], np.int64)
    r = [x for p in peps for x in p]
    return dict(off=np.concatenate([[0], np.cumsum(n)]), lit=np.array([lit[x[0]] if x[0] else -1 for x in r], np.int16),
                tpl=np.array([tid[x[1]] if x[1] else -1 for x in r], np.int32), link=np.array([x[2:] for x in r], np.int8).reshape(-1, 3))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--corpus", required=True)
    a.add_argument("--helmbert", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--workers", type=int, default=28)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lib = f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv"
    tk = H.HybridPeptideTokenizer.load(f"{HERE}/plan_c_vocab.json", lib)
    mono = pd.read_csv(f"{a.corpus}/monomers_pretrain.csv", keep_default_na=False).template.tolist()
    assert len(mono) == len(set(mono))
    info = {}
    with mp.Pool(a.workers, init, (lib,)) as pool:
        peps, src = {}, {}
        for part in ("modified_pretrain", "modified_valid"):
            d = pd.read_csv(f"{a.corpus}/{part}.csv")
            r = pool.map(pep, d.helm.tolist(), chunksize=200)
            # make_corpus.py limits the residues to 50, not the slots: caps and chain separators of many short chains can exceed the position table
            r = [f"more than {MAX_SLOT} slots" if not isinstance(x, str) and len(x) > MAX_SLOT else x for x in r]
            bad = [x for x in r if isinstance(x, str)]
            info[part] = dict(rows=len(d), unusable=len(bad), reasons=collections.Counter(bad).most_common(10), sources=d.src.value_counts().to_dict())
            peps[part] = [x for x in r if not isinstance(x, str)]
        macros = list(tk.macros.values())
        used = {x[1] for p in peps.values() for q in p for x in q if x[1]}
        tpl = macros + sorted((set(mono) | used) - set(macros))
        tid = {t: i for i, t in enumerate(tpl)}
        linked = sorted({tid[x[1]] for p in peps.values() for q in p for x in q if x[4]})
        jobs = [(t, False, i) for i, t in enumerate(tpl)] + [(tpl[i], True, 10 ** 7 + i) for i in linked]
        sp = pool.map(spell, jobs, chunksize=50)
        cv = pool.map(chem, tpl, chunksize=50)
    flat, start, length = [], [], []
    p = 0
    for vs, _ in sp:
        for x in vs:
            start.append(p); length.append(len(x)); flat.append(x); p += len(x)
    r3 = np.full(len(tpl), -1, np.int32)
    r3[linked] = np.arange(len(linked)) + len(tpl)
    has = lambda k: np.array(["{%s}" % k in t for t in tpl])
    train_mono = np.zeros(len(tpl), bool)
    train_mono[[tid[t] for t in mono]] = True
    ok = np.array([x is not None for x in cv])
    np.savez(f"{a.out}/lut.npz", flat=np.concatenate([np.array(x, np.uint16) for x in flat]), start=np.array(start, np.int64), len=np.array(length, np.int32), r3=r3,
             macro_tok=np.array([tk.vocab[tk.by_template[t]] if t in tk.by_template else -1 for t in tpl], np.int32),
             macro_cls=np.array([list(tk.macros).index(tk.by_template[t]) if t in tk.by_template else -1 for t in tpl], np.int32),
             has_r1=has("R1"), has_r2=has("R2"), monomer=train_mono, chem_ok=ok)
    x = np.zeros((len(tpl), 532), np.float32)
    x[ok] = np.stack([c for c in cv if c is not None])
    ref = ok & train_mono                                           # z-scores over the training monomers, as in dual_view.chem_table
    d = x[:, 512:526]
    m, s = d[ref].mean(0), d[ref].std(0)
    x[:, 512:526] = np.where(ok[:, None], np.clip((d - m) / (s + 1e-6), -5, 5), 0)
    np.save(f"{a.out}/chem.npy", x)
    json.dump(dict(mean=m.tolist(), std=s.tolist()), open(f"{a.out}/chem_scale.json", "w"))
    lit = {t: tk.vocab[t] for t in ("<N_H>", "<C_OH>", "<chain>")}
    for part, q in peps.items():
        np.savez(f"{a.out}/pep_{part}.npz", **table(q, tid, lit))
    lone = [[(s.tok, None, 0, 0, 0) if s.kind != "res" else (None, s.template, 0, 0, 0) for s in V.lone_monomer(tk, t)] for t in tpl]
    np.savez(f"{a.out}/pep_monomer.npz", **table(lone, tid, lit))
    json.dump(tpl, open(f"{a.out}/templates.json", "w"))
    info.update(templates=len(tpl), monomers=int(train_mono.sum()), not_in_monomer_list=int((~train_mono).sum()), linked_through_R3=len(linked),
                graftable=int((has("R1") & has("R2") & train_mono).sum()), chem_failed=int((~ok).sum()), templates_with_unk=sum(u > 0 for _, u in sp[: len(tpl)]),
                unk_examples=[tpl[i] for i, (_, u) in enumerate(sp[: len(tpl)]) if u][:20], lut_tokens=p,
                spelled_length=dict(zip(("median", "p95", "max"), np.percentile(np.array(length).reshape(-1, N_VAR)[:, 0], [50, 95, 100]).tolist())))
    json.dump(info, open(f"{a.out}/info.json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
