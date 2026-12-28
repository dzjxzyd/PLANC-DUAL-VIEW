"""Natural peptide corpus (plan C, section 4.1): UniParc 0-50 -> fixed-width uint8 arrays read through memmap.

    python prep_natural.py --parquet data/uniparc/peptide_UniPrac_0_50.parquet --out data/natural [--helm-natural data/corpus/natural_from_helm.csv]

Keeps sequences made only of the 20 standard amino acids and counts everything that is dropped. Seed 0 draws 20,000 validation
sequences, then 2,000,000 small-scale training sequences; the rest stays available for the full run.
Residues are stored as 1..20 (order ACDEFGHIKLMNPQRSTVWY), 0 = padding, width 50.
Writes seq_all.npy (every kept sequence, N x 50), idx_valid.npy, idx_small.npy, extra_helm.npy (natural peptides from the HELM corpora), info.json.
"""
import argparse
import json
import os

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

L_AA = b"ACDEFGHIKLMNPQRSTVWY"
W = 50


def encode(col):
    """pyarrow string array -> (codes N x 50 uint8, ok mask, counts of what was dropped)"""
    code = np.zeros(256, np.uint8) + 255
    for i, c in enumerate(L_AA):
        code[c] = i + 1
    out, keep_len, stats = [], [], dict(empty=0, longer_than_50=0, non_standard=0, null=0)
    letters = np.zeros(256, np.int64)
    for ch in col.chunks if isinstance(col, pa.ChunkedArray) else [col]:
        ch = ch.cast(pa.large_binary()) if not pa.types.is_large_binary(ch.type) else ch
        stats["null"] += ch.null_count
        ch = ch.drop_null()
        off = np.frombuffer(ch.buffers()[1], np.int64, len(ch) + 1, ch.offset * 8)
        buf = np.frombuffer(ch.buffers()[2], np.uint8)[off[0]:off[-1]]
        off = off - off[0]
        n = np.diff(off)
        c = code[buf]
        bad = np.add.reduceat(np.append((c == 255).astype(np.int64), 0), off[:-1]) * (n > 0)
        letters += np.bincount(buf[c == 255], minlength=256)
        ok = (n > 0) & (n <= W) & (bad == 0)
        stats["empty"] += int((n == 0).sum())
        stats["longer_than_50"] += int((n > W).sum())
        stats["non_standard"] += int(((n > 0) & (n <= W) & (bad > 0)).sum())
        m = np.zeros((len(n), W), np.uint8)
        short = n <= W
        row = np.repeat(np.arange(len(n)), n)
        pos = np.arange(len(buf)) - np.repeat(off[:-1], n)
        s = short[row]
        m[row[s], pos[s]] = c[s]
        out.append(m[ok])
        keep_len.append(n[ok])
    return np.concatenate(out), np.concatenate(keep_len), stats, {chr(i): int(v) for i, v in enumerate(letters) if v}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parquet", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--helm-natural")
    p.add_argument("--extra-name", default="extra_helm.npy")
    p.add_argument("--n-valid", type=int, default=20000)
    p.add_argument("--n-small", type=int, default=2_000_000)
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(f"{a.out}/seq_all.npy"):
        t = pq.read_table(a.parquet, columns=["Sequence", "Length"])
        m, n, stats, letters = encode(t["Sequence"])
        mismatch = int((pc.fill_null(pc.binary_length(t["Sequence"]), 0).to_numpy() != t["Length"].to_numpy()).sum())
        total = len(t)
        assert total == len(m) + sum(stats.values()), (total, len(m), stats)
        u = len(np.unique(np.ascontiguousarray(m).view(np.dtype((np.void, W)))))
        g = np.random.default_rng(0).permutation(len(m))
        np.save(f"{a.out}/seq_all.npy", m)
        np.save(f"{a.out}/idx_valid.npy", np.sort(g[: a.n_valid]))
        np.save(f"{a.out}/idx_small.npy", np.sort(g[a.n_valid: a.n_valid + a.n_small]))
        info = dict(rows_in_parquet=total, kept=len(m), dropped=stats, dropped_fraction=1 - len(m) / total, letters_outside_20=letters, length_column_mismatch=mismatch,
                    distinct_sequences=u, mean_length=float(n.mean()), length_histogram=np.bincount(n, minlength=W + 1).tolist(),
                    n_valid=a.n_valid, n_small=a.n_small, seed=0)
        json.dump(info, open(f"{a.out}/info.json", "w"), indent=1)
        print(json.dumps({k: v for k, v in info.items() if k != "length_histogram"}, indent=1))
    if a.helm_natural:
        import pandas as pd
        m, n, stats, _ = encode(pa.chunked_array([pa.array(pd.read_csv(a.helm_natural, dtype=str, keep_default_na=False).Sequence.tolist(), pa.large_string())]))
        key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, W))).ravel()
        s = np.load(f"{a.out}/seq_all.npy", mmap_mode="r")
        in_valid = np.isin(key(m), key(s[np.load(f"{a.out}/idx_valid.npy")]))          # never train on a validation peptide
        in_small = np.isin(key(m), key(s[np.load(f"{a.out}/idx_small.npy")]))          # already in the small training set
        m = m[~in_valid & ~in_small]
        np.save(f"{a.out}/{a.extra_name}", m)
        r = dict(file=a.helm_natural, read=len(n) + sum(stats.values()), dropped=stats, in_validation_set=int(in_valid.sum()), already_in_small_set=int(in_small.sum()), added=len(m))
        json.dump(r, open(f"{a.out}/{a.extra_name[:-4]}.json", "w"), indent=1)
        print("natural peptides from the HELM corpora:", r)


if __name__ == "__main__":
    main()
