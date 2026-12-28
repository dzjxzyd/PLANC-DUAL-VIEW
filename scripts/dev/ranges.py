"""index ranges of packed batches: ranges.py CONFIG FROM TO"""
import json, sys
import numpy as np
sys.path.insert(0, "code")
import dual_view as V, fastdata as D
c = json.load(open(sys.argv[1])); st = D.Store(c["compiled"], c["natural_dir"], extra=c["extra_natural"]); q = V.quota(st.n_modified, 31250)
ds = D.Batches(st, D.ARMS[c["arm"]], [(0, q)], 0); mx = {}
for i in range(int(sys.argv[2]), int(sys.argv[3])):
    x, meta = ds[i]; o = 0
    for k, n in zip(D.PARTS, meta["n"]):
        v = x[o:o + n].numpy(); o += n
        if n:
            lo, hi = int(v.min()), int(v.max())
            a = mx.get(k, (lo, hi, i)); mx[k] = (min(a[0], lo), max(a[1], hi), i if hi > a[1] else a[2])
for k, v in mx.items():
    print(k, v)
off = st.pep["modified_pretrain"]["off"]; n = np.diff(off); print("slots per modified peptide: max", n.max(), "over 128:", (n > 128).sum(), "| templates", len(st.mac_tok))
