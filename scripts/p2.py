"""Full-scale training of plan C (section 8.4) on the GPU box, straight after the second small round; approved by the user on 2026-12-29. results/P2_plan.md

    python p2code/scripts/p2.py [--version A4]      (inside tmux, through scripts/env.sh, in /workspace/planc)

Waits for results/P1B_DONE, applies the rule of P1b_plan.md (code/summary_b.py), then trains the chosen version and the control A0 and evaluates both on all
31 data sets. A0 is trained in any case. If the rule does not give one version, or the small round is incomplete, results/STOP_P2 says so, A0 goes on and the
rest waits for the user (--version continues with their choice). Finished jobs are recognised by their output: the same command continues.
Everything it starts comes from the folder this file is in, so the code of the small round is not touched.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.relpath(os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)
import make_configs_p2
from p1 import DATA, NAT26, rows

NC5 = "nc-cpp_pampa nc-hemolytic nc-antimicrobial nc-antibacterial nc-antifungal".split()
MINUTES = dict(zip("antimicrobial antibacterial antifungal anticancer neuropeptide antiviral nc-cpp_pampa antiinflamatory antiparasitic nonfouling".split(), (23, 16, 8, 7, 6, 4, 4, 4, 4, 3)))   # measured in P1
PLANNED_HOURS = 15.0


def tag(v):
    return f"{v}_full_s0"


def jobs(versions, train_weight):
    J = {}
    add = lambda name, cmd, done, weight=1, need=(), prio=5.0: J.__setitem__(name, dict(cmd=cmd, done=done, weight=weight, need=list(need), prio=prio, tries=0))
    for i, v in enumerate(versions):
        n, unk, need = tag(v), "--unk-nonmacro" if v in ("A0", "A7") else "", [f"train_{tag(v)}"]
        add(f"train_{n}", f"python {CODE}/train_c.py --config p2code/configs/{n}.json --workers 4", lambda n=n: os.path.exists(f"runs/{n}.pt"), train_weight, prio=i / 100)
        if v == "A2":                                                     # never saw a letter
            writing = [("smiles_full", NAT26 + NC5)]
        else:
            writing = [("mixed", NC5), ("letters", NAT26)] + ([("smiles_full", NAT26 + NC5)] if v in ("A4", "A6") else [])
        for mode, sets in writing:
            for ds in sets:
                add(f"eval_{n}_{mode}_{ds}", f"python {CODE}/pepbench_eval.py run {DATA} --ckpt runs/{n}.pt --tag {n} --mode {mode} --sets {ds} --tmp /dev/shm/planc_eval {unk}",
                    lambda t=n, m=mode, d=ds: rows(t, m, d) == 5, 1, need, 2 - MINUTES.get(ds, 2) * (3 if mode == "smiles_full" else 1) / 100)       # longest first
        for mode in {"A2": ["smiles_full"], "A4": ["mixed", "smiles_full"], "A6": ["mixed", "smiles_full"]}.get(v, ["mixed"]):
            add(f"diag_e3_{n}_{mode}", f"python {CODE}/diag_eval.py e3 --ckpt runs/{n}.pt --tag {n} --mode {mode} {unk}",
                lambda o=f"results/diag/e3__{n}__{mode}.json": os.path.exists(o), 1, need, 0.9)
    return J


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", type=int, default=10)
    p.add_argument("--train-weight", type=int, default=4)
    p.add_argument("--version", default="", help="the user's choice, if the rule gave none")
    a = p.parse_args()
    os.makedirs("logs/p2", exist_ok=True)
    log = open("logs/p2/scheduler.log", "a", buffering=1)
    say = lambda *x: print(time.strftime("%F %T"), *x, file=log)

    def stop(why):
        say("STOP:", why)
        open("results/STOP_P2", "a").write(time.strftime("%F %T ") + why + "\n")

    say("waiting for the end of the small round")
    while not os.path.exists("results/P1B_DONE"):
        time.sleep(5)
    time.sleep(5)
    version = a.version
    if os.path.exists("results/STOP_P2"):
        os.rename("results/STOP_P2", f"results/STOP_P2.{int(time.time())}")
    if not version:
        small = json.load(open("results/P1B_DONE"))
        r = subprocess.run(f"python {CODE}/summary_b.py > logs/p2/summary_b.log 2>&1", shell=True).returncode
        if small["not_finished"] or small["halted"] or r:
            stop(f"the small round is not complete: not finished {small['not_finished']}, halted {small['halted']}, report exit code {r}")
        else:
            version = json.load(open("results/P1b_choice.json"))["version"]
            if not version:
                stop("the rule of P1b_plan.md does not leave a single version: the user decides")
    say("version:", version or "none", "+ A0")
    versions = ([version] if version else []) + ["A0"]
    for v in versions:
        say("config", *make_configs_p2.make(v, "p2code"))
    J, run, failed = jobs(versions, a.train_weight), {}, set()
    if os.path.exists("results/P2_DONE"):
        os.remove("results/P2_DONE")
    if not os.path.exists("logs/p2/started"):
        open("logs/p2/started", "w").write(str(time.time()))
    t0 = float(open("logs/p2/started").read())
    hours, halt = lambda: (time.time() - t0) / 3600, False
    finished = {k for k, v in J.items() if v["done"]()}
    say(f"start: {len(J)} jobs, {len(finished)} already finished, capacity {a.capacity}")
    while True:
        for k, (q, t) in list(run.items()):
            if q.poll() is None:
                continue
            del run[k]
            if q.returncode == 0 and J[k]["done"]():
                finished.add(k)
                say("done", k, f"{(time.time() - t) / 60:.1f} min", f"({len(finished)}/{len(J)})")
            else:
                J[k]["tries"] += 1
                say("FAILED", k, "exit code", q.returncode, "attempt", J[k]["tries"])
                if J[k]["tries"] >= 3:
                    failed.add(k)
        if not halt and hours() > 2 * PLANNED_HOURS:
            stop(f"took {hours():.1f} hours, planned {PLANNED_HOURS}")
            halt = True
        load = sum(J[k]["weight"] for k in run)
        if not halt:
            for k in sorted((k for k in J if k not in finished | failed and k not in run), key=lambda k: J[k]["prio"]):
                j = J[k]
                if any(n not in finished for n in j["need"]) or load + j["weight"] > a.capacity:
                    continue
                run[k] = (subprocess.Popen(j["cmd"], shell=True, stdout=open(f"logs/p2/{k}.log", "a"), stderr=subprocess.STDOUT), time.time())
                load += j["weight"]
        if not run:
            break
        time.sleep(3)
    left = [k for k in J if k not in finished]
    for c in (f"python {CODE}/pepbench_eval.py table", f"python {CODE}/summary_p2.py"):
        r = subprocess.run(c + " > logs/p2/report.log 2>&1", shell=True).returncode
        say("report:", c, "exit code", r)
    say(f"P2 finished in {hours():.2f} h; not finished: {left or 'nothing'}")
    open("results/P2_DONE", "w").write(json.dumps(dict(hours=hours(), versions=versions, not_finished=left, halted=halt)))


if __name__ == "__main__":
    main()
