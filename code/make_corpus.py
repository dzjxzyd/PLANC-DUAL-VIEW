"""Build the modified-peptide corpus and the monomer set used for pretraining.

    python make_corpus.py --helmbert <clone of clinfo/HELM-BERT @790c35e> --out data/ \
           --exclude nc_smiles.txt [--extra extra_pubchem.csv extra_phospho.csv]

--exclude  one SMILES per line: every molecule of the five nc-* datasets of PepBenchmark
--extra    CSV files with the columns src, helm (extra_sources.py writes them)

Dropped: (1) all of CycPeptMPDB, and any molecule of it that turns up in another source, (2) every peptide with one
of the 79 held-out monomers, compared by STRUCTURE, not by name, (3) every molecule in --exclude, (4) duplicates.
(1) and (3) are compared tautomer- and charge-insensitively. One pretraining run is then valid for all 10
held-out-monomer splits.

Writes  modified_pretrain.csv   peptides that really carry a modification or a cross-residue bond
        modified_valid.csv      3,000 of them, never trained on: watch their loss for over-fitting
        natural_from_helm.csv   plain linear peptides of the 20 residues: add them to the natural pool
        monomers_pretrain.csv   library monomers plus every new inline monomer found in --extra
        dropped.csv             what was removed and why, per source
"""
import argparse
import collections
import multiprocessing as mp
import os
import sys

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolHash
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hybrid_peptide_tokenizer as H

RDLogger.DisableLog("rdApp.*")
_U = rdMolStandardize.Uncharger()
MAX_LEN = 50


def key(smiles):
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return None if m is None else rdMolHash.MolHash(_U.uncharge(m), rdMolHash.HashFunction.HetAtomTautomer)


def mono_key(template):
    """The residue as it sits in a chain, side-chain attachment point closed with H."""
    s = H._cap(template, "R3").replace("{R1}", "CC(=O)").replace("{R2}", "NC")
    m = Chem.MolFromSmiles(s)
    return None if m is None else Chem.MolToSmiles(m)


def init(lib, held_t, held_k):
    global TK, HELD_T, HELD_K, SEEN
    TK, HELD_T, HELD_K, SEEN = H.HybridPeptideTokenizer(lib), held_t, held_k, {}


def look(row):
    """-> (status, smiles, molecule key, is plain natural, templates)"""
    helm, smi = row
    try:
        chains, links = TK.parse_helm(helm)
        mons = [m for c in chains for m in c]
        if not 2 <= len(mons) <= MAX_LEN:
            return "length", None, None, False, ()
        t = tuple(TK.template(m) for m in mons)
        for x in t:
            if x not in SEEN:
                SEEN[x] = x in HELD_T or mono_key(x) in HELD_K
        if any(SEEN[x] for x in t):
            return "held-out monomer", None, None, False, ()
        if not isinstance(smi, str):
            smi = Chem.CanonSmiles(TK.decode(TK.encode(helm)[0]))
        k = key(smi)
        if k is None:
            return "invalid structure", None, None, False, ()
        plain = len(chains) == 1 and not links and all(m in H.L_AA and len(m) == 1 for m in mons)
        return "ok", smi, k, plain, t
    except Exception as e:                               # parser, valence, too many bonds ...
        w = str(e).split(":")[0].split(" ")[:2] if isinstance(e, H.TokenizerError) else [type(e).__name__]
        return "unreadable: " + " ".join(w), None, None, False, ()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--helmbert", required=True)
    a.add_argument("--heldout", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "heldout_monomers.csv"))
    a.add_argument("--exclude")
    a.add_argument("--extra", nargs="*", default=[])
    a.add_argument("--n-valid", type=int, default=3000)
    a.add_argument("--workers", type=int, default=os.cpu_count())
    a.add_argument("--out", required=True)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    lib = f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv"
    tk = H.HybridPeptideTokenizer(lib)
    held = {tk.template(s) for s in pd.read_csv(a.heldout).held_out_monomer.unique()}
    assert len(held) == 79, len(held)
    held_k = {mono_key(t) for t in held}

    rows, cyc = [], None
    for src, col in H.HELM_COL.items():
        d = pd.read_csv(f"{a.helmbert}/data/mlm/{src}_deduplicated.csv", usecols=[col, "normalized_smiles"])
        if src == "cycpeptmpdb":
            cyc = d.normalized_smiles
            continue
        rows.append(pd.DataFrame({"src": src, "helm": d[col], "smiles": d.normalized_smiles}))
    d = pd.concat(rows, ignore_index=True)
    assert len(d) == 67272, len(d)
    for f in a.extra:
        x = pd.read_csv(f)
        d = pd.concat([d, x.assign(smiles=x["smiles"] if "smiles" in x else None)[["src", "helm", "smiles"]]], ignore_index=True)

    with mp.Pool(a.workers, init, (lib, held, held_k)) as pool:
        r = pool.map(look, list(zip(d.helm, d.smiles)), chunksize=500)
        test = set(pool.map(key, list(cyc), chunksize=500)) - {None}
        ex = set(pool.map(key, [s.strip() for s in open(a.exclude) if s.strip()], chunksize=500)) - {None} if a.exclude else set()
    d["status"], d["smiles"], d["key"], d["plain"], d["tpl"] = zip(*r)
    ok = d.status == "ok"
    print("readable, right length, no held-out monomer:", int(ok.sum()), d[ok].src.value_counts().to_dict())
    if not a.extra:
        assert int(ok.sum()) == 63030, int(ok.sum())
    d.loc[ok & d.key.isin(test), "status"] = "CycPeptMPDB molecule"
    d.loc[(d.status == "ok") & d.key.isin(ex), "status"] = "PepBenchmark molecule"
    ok = d.status == "ok"
    d.loc[ok & d.smiles.where(ok).duplicated(), "status"] = "duplicate"
    rep = d.groupby(["src", "status"]).size().unstack(fill_value=0)
    rep.to_csv(f"{a.out}/dropped.csv")
    print(rep.T.to_string())
    d = d[d.status == "ok"]

    d[d.plain].helm.map(lambda h: "".join(tk.parse_helm(h)[0][0])).drop_duplicates() \
        .to_frame("Sequence").to_csv(f"{a.out}/natural_from_helm.csv", index=False)
    m = d[~d.plain].sample(frac=1, random_state=0)
    n_val = min(a.n_valid, len(m) // 10)
    m.iloc[:n_val][["src", "helm", "smiles"]].to_csv(f"{a.out}/modified_valid.csv", index=False)
    m.iloc[n_val:][["src", "helm", "smiles"]].to_csv(f"{a.out}/modified_pretrain.csv", index=False)

    sym = pd.read_csv(lib).dropna(subset=["smiles"]).symbol
    t = pd.DataFrame({"symbol": sym, "template": [tk.template(s) for s in sym]})
    n_lib = t.template[~t.template.isin(held)].nunique()
    assert n_lib == 3020, n_lib
    used = collections.Counter(x for tt in m.tpl for x in set(tt))
    new = sorted(set(used) - set(t.template))
    t = pd.concat([t, pd.DataFrame({"symbol": "inline", "template": new})], ignore_index=True).drop_duplicates("template")
    t = t[~t.template.isin(held) & ~t.template.map(mono_key).isin(held_k)]
    t["macro"] = t.template.map(tk.by_template)
    t["n_peptides"] = t.template.map(used).fillna(0).astype(int)
    t.to_csv(f"{a.out}/monomers_pretrain.csv", index=False)
    print("modified: train", len(m) - n_val, "valid", n_val, m.src.value_counts().to_dict())
    print("plain natural, moved to the natural pool:", int(d.plain.sum()))
    print("monomers", len(t), "| from the library", n_lib, "| new inline", len(new), "| single-token", int(t.macro.notna().sum()),
          "| can be grafted", int((t.template.str.contains("{R1}", regex=False) & t.template.str.contains("{R2}", regex=False)).sum()))


if __name__ == "__main__":
    main()
