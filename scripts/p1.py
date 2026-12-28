"""Runs P1 of plan C on the GPU box and then stops: 12 pretraining runs, their Q10 evaluation, the internal diagnostics, the P row, the report.

    python scripts/p1.py --capacity 12 --train-weight 4 --train-max 3      (inside tmux, through scripts/env.sh)

A small scheduler: every job has a weight, jobs run while the weights fit into the capacity; training goes first, evaluation fills the gaps and
starts as soon as its checkpoint exists. Finished jobs are recognised by their output, so the same command continues after an interruption.
Stops by itself (file results/STOP says why) if: the acceptance tests or the alignment checks have not passed; criterion G1 fails on the first A0 run
(= something is wrong with the code); a step takes more than twice the time planned in section 11. It never starts the full-scale training (P2).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time

DATA = "--data data/PepBenchData/PepBenchData-50 --helmbert third_party/HELM-BERT --pepbench third_party/PepBenchmark"
CLS = "nonfouling antiviral antiparasitic hemolytic toxicity".split()
REG = "antimicrobial_E_coli_mic hemolytic_hc50".split()
NC = "nc-cpp_pampa nc-hemolytic nc-antibacterial".split()
NAT26 = ("antimicrobial antibacterial antifungal anticancer neuropeptide antiviral antiinflamatory nonfouling antiparasitic hemolytic toxicity ace_inhibitory antimicrobial_E_coli_mic neurotoxin "
         "antidiabetic antimicrobial_S_aureus_mic allergen cpp antioxidant hemolytic_hc50 antimicrobial_P_aeruginosa_mic dppiv_inhibitors ttca bbp antiaging quorum_sensing").split()
ORDER = "A0_s0 A5_s0 A5nat_s0 A4_s0 A3_s0 A1_s0 A2_s0 A5nograft_s0 A5lro_s0 A0_s1 A5_s1 A5nat_s1".split()
PLANNED_TRAIN_HOURS = 7.5 + 5 + 4                                         # section 11, all twelve runs
PLANNED_TOTAL_HOURS = PLANNED_TRAIN_HOURS + 11 * 1 + 3 * 1.75 + 2         # + Q10: letters and mixed 1 h per model, full SMILES 1-2.5 h (A2, A5 twice), P row 2 h


def rows(tag, mode, ds):
    """fine-tuning seeds already in the long table"""
    p = "results/pepbench_long.csv"
    if not os.path.exists(p):
        return 0
    with open(p) as f:
        return len({r["run_seed"] for r in csv.DictReader(f) if (r["model_tag"], r["input_mode"], r["dataset"], r["protocol"]) == (tag, mode, ds, "exact")})


def jobs(a):
    J = {}
    add = lambda name, cmd, done, weight=1, need=(), prio=5: J.__setitem__(name, dict(cmd=cmd, done=done, weight=weight, need=list(need), prio=prio, tries=0))
    for i, n in enumerate(ORDER):
        add(f"train_{n}", f"python code/train_c.py --config configs/{n}.json --workers 3", lambda n=n: os.path.exists(f"runs/{n}.pt"), a.train_weight, prio=i / 100)

    def ev(tag, src, mode, sets, extra="", need=(), prio=2.0):
        for ds in sets:
            add(f"eval_{tag}_{mode}_{ds}", f"python code/pepbench_eval.py run {DATA} {src} --tag {tag} --mode {mode} --sets {ds} --tmp /dev/shm/planc_eval {extra}",
                lambda t=tag, m=mode, d=ds: rows(t, m, d) == 5, 1, need, prio)

    for i, n in enumerate(ORDER):
        arm, src, need, p = n.rsplit("_s", 1)[0], f"--ckpt runs/{n}.pt", [f"train_{n}"], 1 + i / 100
        unk = "--unk-nonmacro" if arm == "A0" else ""
        if arm == "A2":                                                    # never saw a letter: only the full SMILES writing
            ev(n, src, "smiles_full", NC + CLS + REG, need=need, prio=p)
        else:
            ev(n, src, "mixed", NC, unk, need, p)
            ev(n, src, "letters", CLS + REG, unk, need, p)
        if arm == "A5":
            ev(n, src, "smiles_full", NC + CLS + REG, need=need, prio=p + 0.5)
        m = "smiles_full" if arm == "A2" else "mixed"
        dg = lambda what, out, x="": add(f"diag_{what}_{out}", f"python code/diag_eval.py {what} --ckpt runs/{n}.pt --tag {n} {x}", lambda o=out: os.path.exists(f"results/diag/{o}.json"), 1, need, p)
        dg("e3", f"e3__{n}__{m}", f"--mode {m} {unk}")
        if arm == "A5":
            dg("e3", f"e3__{n}__smiles_full", "--mode smiles_full")
        if arm.startswith("A5"):
            dg("e4", f"e4__{n}")
        if arm == "A5lro":
            dg("fkt", f"fkt__{n}")
    add("diag_baseline", "python code/diag_eval.py e3-baseline", lambda: os.path.exists("results/diag/e3__monomer_counts.json"), 1, prio=1.2)
    ev("PepBERT-large-UniParc", "--pepbert third_party/pepbert", "letters", NAT26, prio=3)
    add("rule", f"python code/pepbench_eval.py rule --data data/PepBenchData/PepBenchData-50 --helmbert third_party/HELM-BERT", lambda: rows("rule_any_modification", "rule", "nc-hemolytic") == 5, 1, prio=1.1)
    return J


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", type=int, default=12)
    p.add_argument("--train-weight", type=int, default=4)
    p.add_argument("--train-max", type=int, default=3)
    p.add_argument("--only", default="", help="start only jobs whose name begins with one of these comma-separated prefixes")
    a = p.parse_args()
    os.makedirs("logs/p1", exist_ok=True), os.makedirs("results", exist_ok=True)
    log = open("logs/p1/scheduler.log", "a", buffering=1)
    say = lambda *x: print(time.strftime("%F %T"), *x, file=log)

    def stop(why):
        say("STOP:", why)
        open("results/STOP", "a").write(time.strftime("%F %T ") + why + "\n")

    if not json.load(open("results/align/verdict.json"))["passed"] or "ALL PASSED" not in open("logs/t_accept.log").read():
        stop("acceptance tests or alignment checks not passed")
        sys.exit(1)
    J, run, failed, t0 = jobs(a), {}, set(), time.time()
    if a.only:
        J = {k: v for k, v in J.items() if k.startswith(tuple(a.only.split(",")))}
    finished = {k for k, v in J.items() if v["done"]()}
    say(f"start: {len(J)} jobs, {len(finished)} already finished, capacity {a.capacity}, training weight {a.train_weight}, at most {a.train_max} at a time")
    halt = os.path.exists("results/STOP")
    if not a.only:
        if os.path.exists("results/P1_DONE"):
            os.remove("results/P1_DONE")
        if not os.path.exists("logs/p1/started"):
            open("logs/p1/started", "w").write(str(time.time()))
    while True:
        for k, (q, t) in list(run.items()):
            if q.poll() is None:
                continue
            del run[k]
            if q.returncode == 0 and J[k]["done"]():
                finished.add(k)
                say("done", k, f"{(time.time() - t) / 60:.1f} min", f"({len(finished)}/{len(J)})")
                if k == "train_A0_s0":
                    v = json.loads([x for x in open("runs/A0_s0/valid.jsonl") if "natural" in x][-1])["natural"]["res_A"]
                    say("G1:", v)
                    if not 2.65 <= v <= 2.85:
                        stop(f"criterion G1: validation loss of A0 is {v}, expected 2.65-2.85")
                        halt = True
            else:
                J[k]["tries"] += 1
                say("FAILED", k, "exit code", q.returncode, "attempt", J[k]["tries"])
                if J[k]["tries"] >= 3:
                    failed.add(k)
        hours = [json.loads(open(f"runs/{n}/log.jsonl").readlines()[-1]).get("hours", 0) for n in ORDER if os.path.exists(f"runs/{n}/log.jsonl") and os.path.getsize(f"runs/{n}/log.jsonl")]
        if not halt and hours and sum(hours) / a.train_max > 2 * PLANNED_TRAIN_HOURS:
            stop(f"training took {sum(hours) / a.train_max:.1f} GPU hours, planned {PLANNED_TRAIN_HOURS}")
            halt = True
        if not halt and not a.only and time.time() - float(open("logs/p1/started").read()) > 2 * PLANNED_TOTAL_HOURS * 3600:
            stop(f"P1 took more than twice the planned {PLANNED_TOTAL_HOURS} hours")
            halt = True
        load = sum(J[k]["weight"] for k in run)
        if not halt:
            for k in sorted((k for k in J if k not in finished | failed and k not in run), key=lambda k: J[k]["prio"]):
                j = J[k]
                if any(n not in finished and n in J for n in j["need"]) or any(n not in J and not os.path.exists(f"runs/{n[6:]}.pt") for n in j["need"]):
                    continue
                if load + j["weight"] > a.capacity or k.startswith("train_") and sum(x.startswith("train_") for x in run) >= a.train_max:
                    continue
                run[k] = (subprocess.Popen(j["cmd"], shell=True, stdout=open(f"logs/p1/{k}.log", "a"), stderr=subprocess.STDOUT), time.time())
                load += j["weight"]
        if not run:
            break
        time.sleep(3)
    left = [k for k in J if k not in finished]
    if a.only:
        say(f"partial run finished; not finished: {left or 'nothing'}")
        return
    if os.path.exists("results/pepbench_long.csv"):
        for c in ("python code/pepbench_eval.py table", "python code/summary.py"):
            r = subprocess.run(c + " > logs/p1/report.log 2>&1", shell=True).returncode
            say("report:", c, "exit code", r)
    say(f"P1 finished in {(time.time() - t0) / 3600:.2f} h; not finished: {left or 'nothing'}")
    open("results/P1_DONE", "w").write(json.dumps(dict(hours=(time.time() - t0) / 3600, not_finished=left, halted=halt)))


if __name__ == "__main__":
    main()
