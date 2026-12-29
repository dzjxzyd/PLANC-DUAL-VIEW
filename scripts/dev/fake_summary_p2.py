"""run code/summary_p2.py on the real P1 results plus invented numbers for the full-scale runs, in tmp/fakeb: python fake_summary_p2.py VERSION   (after fake_summary_b.py)"""
import json, os, random, shutil, subprocess, sys
import pandas as pd
sys.path.insert(0, "code")
import summary_p2 as S
v, root = sys.argv[1], os.getcwd(); random.seed(1); W = "tmp/fakeb/"; d = pd.read_csv(W + "results/pepbench_long.csv"); rows = []
for f in ("overlap_natural.csv", "diag_extra/forest_ref.csv"): shutil.copy(f"results/{f}", W + f"results/{f}")
def add(tag, mode, ds, base):
    for s in range(42, 47): rows.append({c: "" for c in d.columns} | dict(model_tag=tag, input_mode=mode, dataset=ds, run_seed=s, metric="mae" if S.worse_if_higher(ds) else "roc-auc", value=base[S.worse_if_higher(ds)] + random.gauss(0, 0.01), protocol="exact"))
for t, b in (("A0_full_s0", (0.82, 0.48)), (f"{v}_full_s0", (0.83, 0.46))):
    if t.startswith("A2"): [add(t, "smiles_full", ds, b) for ds in S.CLS22 + S.REG4 + S.NC4 + ["nc-cpp_pampa"]]
    else:
        [add(t, "letters", ds, b) for ds in S.CLS22 + S.REG4]; [add(t, "mixed", ds, b) for ds in S.NC4 + ["nc-cpp_pampa"]]
        if v in ("A4", "A6") and t[1] != "0": [add(t, "letters_to_smiles", ds, b) for ds in S.CLS22 + S.REG4]; [add(t, "smiles_full", ds, b) for ds in S.CLS22 + S.REG4 + S.NC4 + ["nc-cpp_pampa"]]
    m = "smiles_full" if t.startswith("A2") else "mixed"; r = json.load(open(W + "results/diag/e3__A4_s0__mixed.json")); json.dump(r, open(W + f"results/diag/e3__{t}__{m}.json", "w"))
    os.makedirs(W + f"runs/{t}", exist_ok=True); [shutil.copy(f"results/runs/A4_s0/{f}", W + f"runs/{t}/{f}") for f in ("valid.jsonl", "finished.json")]
pd.concat([d, pd.DataFrame(rows)]).to_csv(W + "results/pepbench_long.csv", index=False)
r = subprocess.run([sys.executable, f"{root}/code/summary_p2.py", v], cwd=W, capture_output=True, text=True); print("exit", r.returncode, r.stderr[-1500:]); print(r.stdout)
