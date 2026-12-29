"""Files for the full-scale run (plan C, section 8.4): every natural peptide except the 20,000 validation peptides, plus the natural peptides of the HELM
corpora that are not among them.   python prep_full.py   -> data/natural/{idx_full.npy, extra_full.npy, full.json}"""
import json

import numpy as np

W, D = 50, "data/natural"
key = lambda x: np.ascontiguousarray(x).view(np.dtype((np.void, W))).ravel()
s, valid, small = np.load(f"{D}/seq_all.npy", mmap_mode="r"), np.load(f"{D}/idx_valid.npy"), np.load(f"{D}/idx_small.npy")
keep = np.ones(len(s), bool)
keep[valid] = False
idx = np.flatnonzero(keep)
assert len(idx) == len(s) - len(valid) and keep[small].all()
extra = np.load(f"{D}/extra_all.npy")
known = np.isin(key(extra), key(np.asarray(s)))                          # the validation peptides are part of s, so none of them can come back this way
new = extra[~known]
assert not np.isin(key(new), key(s[valid])).any()
np.save(f"{D}/idx_full.npy", idx)
np.save(f"{D}/extra_full.npy", new)
info = dict(all=len(s), validation=len(valid), training=len(idx), from_helm_corpora=len(extra), of_these_already_there=int(known.sum()), added=len(new), pool=len(idx) + len(new))
json.dump(info, open(f"{D}/full.json", "w"), indent=1)
print(info)
