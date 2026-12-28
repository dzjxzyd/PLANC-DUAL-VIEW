"""forward/backward of single training batches, to find a batch that crashes: dbg.py CONFIG FROM TO"""
import faulthandler, json, sys
import numpy as np, torch
faulthandler.enable()
sys.path.insert(0, "code")
import dual_view as V, fastdata as D, fastmodel as M
c = json.load(open(sys.argv[1])); st = D.Store(c["compiled"], c["natural_dir"], extra=c["extra_natural"]); q = V.quota(st.n_modified, 31250)
ds = D.Batches(st, D.ARMS[c["arm"]], [(0, q)], 0); torch.manual_seed(0)
m = M.FastEncoder(len(D.VOCAB), D.PAD, 76, 532).cuda(); chem = torch.tensor(np.load(c["compiled"] + "/chem.npy")).cuda()
for i in range(int(sys.argv[2]), int(sys.argv[3])):
    x, meta = ds[i]
    print(i, meta["shapes"], [(t[0], t[2]) for t in meta["terms"]], flush=True)
    with torch.autocast("cuda", torch.bfloat16):
        L, n = M.losses(m, M.unpack(x, meta), chem)
    sum(L.values()).backward(); torch.cuda.synchronize()
print("no crash")
