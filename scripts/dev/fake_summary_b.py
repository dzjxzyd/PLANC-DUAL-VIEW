"""run code/summary_b.py on the real P1 results plus invented numbers for the new runs, in tmp/fakeb (never in results/)"""
import json, os, random, shutil, subprocess, sys
import pandas as pd
sys.path.insert(0, "scripts")
import p1b
root = os.getcwd(); shutil.rmtree("tmp/fakeb", ignore_errors=True); os.makedirs("tmp/fakeb/results/diag"); os.makedirs("tmp/fakeb/results/diag_extra"); os.makedirs("tmp/fakeb/runs")
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 0); d = pd.read_csv("results/pepbench_long.csv"); new = [d]
for f in os.listdir("results/diag"): shutil.copy(f"results/diag/{f}", "tmp/fakeb/results/diag/")
shutil.copy("results/diag_extra/e3_explain.json", "tmp/fakeb/results/diag_extra/")
for n in p1b.ORDER:
    arm = n.rsplit("_s", 1)[0]; src = dict(A6="A4", A7="A0").get(arm, arm) + "_s0"; x = d[d.model_tag == src].copy(); x["model_tag"] = n
    x["value"] += [random.gauss(0, 0.004) for _ in range(len(x))]; new.append(x)
    for m in ("mixed", "smiles_full"):
        f = f"results/diag/e3__{src}__{m}.json"
        if os.path.exists(f):
            r = json.load(open(f)); k = (0.09 if arm == "A6" else 0.0) + random.gauss(0, 0.006); r["r2"] = [v + k for v in r["r2"]]; r["r2_mean"] += k; json.dump(r, open(f"tmp/fakeb/results/diag/e3__{n}__{m}.json", "w"))
    os.makedirs(f"tmp/fakeb/runs/{n}"); open(f"tmp/fakeb/runs/{n}.pt", "w").write("x")
    for f in ("valid.jsonl", "finished.json"): shutil.copy(f"{'runs' if os.path.exists(f'runs/{src}/{f}') else 'results/runs'}/{src}/{f}", f"tmp/fakeb/runs/{n}/{f}")
pd.concat(new).to_csv("tmp/fakeb/results/pepbench_long.csv", index=False)
r = subprocess.run([sys.executable, f"{root}/code/summary_b.py"], cwd="tmp/fakeb", capture_output=True, text=True); print("exit", r.returncode, r.stderr[-1500:]); print(r.stdout)
