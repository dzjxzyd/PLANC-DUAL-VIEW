"""batches per second of the CPU side: one process, then 4 workers. loader_speed.py CONFIG"""
import json, sys, time
sys.path.insert(0, "code")
import cProfile, pstats
import torch, train_c as T, fastdata as D
c = json.load(open(sys.argv[1])); st = D.Store(c["compiled"], c["natural_dir"], extra=c["extra_natural"]); q = T.quotas(c, st.n_modified)
ds = D.Batches(st, D.ARMS[c["arm"]], [(0, q)], 0); ds[0]; t = time.time()
pr = cProfile.Profile(); pr.enable()
for i in range(60): ds[i]
pr.disable(); print(c["name"], q, "one process:", round(60 / (time.time() - t), 1), "batches/s (with profiler)")
pstats.Stats(pr).sort_stats("tottime").print_stats(9)
it = iter(torch.utils.data.DataLoader(ds, batch_size=None, sampler=range(100, 5000), num_workers=4, prefetch_factor=8, multiprocessing_context="fork")); next(it); t = time.time(); n = 0
while time.time() - t < 6: next(it); n += 1
print("4 workers:", round(n / (time.time() - t), 1), "batches/s")
