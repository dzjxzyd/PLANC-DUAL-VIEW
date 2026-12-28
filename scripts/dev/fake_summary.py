"""run code/summary.py and the table command on invented numbers in tmp/fake (never in results/)"""
import csv, json, os, random, subprocess, sys
sys.path.insert(0, "scripts"); sys.path.insert(0, "code")
import p1, pepbench_eval as P
root = os.getcwd(); os.makedirs("tmp/fake/results/diag", exist_ok=True); os.makedirs("tmp/fake/runs", exist_ok=True); os.chdir("tmp/fake"); random.seed(0)
rows = []
def add(tag, mode, ds):
    for rs, fs in P.SEEDS:
        reg = P.is_reg(ds); rows.append({k: "" for k in P.FIELDS} | dict(plan="C", model_tag=tag, input_mode=mode, dataset=ds, run_seed=rs, fold_seed=fs, metric="mae" if reg else "roc-auc", value=round((0.6 if reg else 0.8) + random.gauss(0, 0.02), 6), protocol="exact"))
for n in p1.ORDER:
    arm = n.rsplit("_s", 1)[0]
    if arm == "A2": [add(n, "smiles_full", d) for d in p1.NC + p1.CLS + p1.REG]
    else:
        [add(n, "mixed", d) for d in p1.NC]; [add(n, "letters", d) for d in p1.CLS + p1.REG]
        if arm != "A0": [add(n, "letters_to_smiles", d) for d in p1.CLS + p1.REG]
    if arm == "A5": [add(n, "smiles_full", d) for d in p1.NC + p1.CLS + p1.REG]
    json.dump(dict(r2=[random.random() for _ in range(10)], mae=[0] * 10, r2_mean=0.46, r2_sd=0.1), open(f"results/diag/e3__{n}__{'smiles_full' if arm == 'A2' else 'mixed'}.json", "w"))
    if arm.startswith("A5"): json.dump(dict(n=79, top1=0.2, top10=0.6, median_rank=6.0, cos=0.7, library=3099), open(f"results/diag/e4__{n}.json", "w"))
    os.makedirs(f"runs/{n}", exist_ok=True); open(f"runs/{n}.pt", "w").write("x")
    nat = dict(res_B=2.8, total=2.8) if arm == "A2" else dict(res_A=2.75, total=2.75)
    open(f"runs/{n}/valid.jsonl", "w").write(json.dumps(dict(step=31250, natural=nat, modified=dict(total=5.0))) + "\n"); json.dump(dict(hours=0.5, events=[]), open(f"runs/{n}/finished.json", "w"))
json.dump(dict(state_F=0.1, chem_seen_residues=dict(A=1.0)), open("results/diag/fkt__A5lro_s0.json", "w"))
[add("PepBERT-large-UniParc", "letters", d) for d in p1.NAT26]; [add("rule_any_modification", "rule", d) for d in P.NC_CLS]
with open("results/pepbench_long.csv", "w", newline="") as f:
    w = csv.DictWriter(f, P.FIELDS); w.writeheader(); w.writerows(rows)
for c in (["code/summary.py"], ["code/pepbench_eval.py", "table"]):
    r = subprocess.run([sys.executable, f"{root}/{c[0]}"] + c[1:], capture_output=True, text=True); print(c, "exit", r.returncode, r.stderr[-600:]); print(r.stdout[:3800] if "summary" in c[0] else r.stdout[:700])
