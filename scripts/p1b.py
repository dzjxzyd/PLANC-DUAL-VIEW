"""Second small round of plan C on the GPU box (results/P1b_plan.md): 10 pretraining runs, their Q10 evaluation and E3, then the report. Then it stops.

    python scripts/p1b.py --capacity 10 --train-weight 4 --train-max 2      (inside tmux, through scripts/env.sh)

Same scheduler as p1.py: jobs run while their weights fit into the capacity, evaluation starts as soon as the checkpoint exists, finished jobs are
recognised by their output, so the same command continues after an interruption. results/STOP_B says why it halted: tests not passed, or twice the
planned time. A7 (added to the agreed list) comes last and is dropped if the agreed trainings are not finished after 6 hours. Never starts P2.
"""
import argparse
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1 import CLS, DATA, NC, REG, rows

ORDER = "A6_s0 A6_s1 A4_s1 A4_s2 A2_s1 A2_s2 A1_s1 A1_s2 A7_s0 A7_s1".split()
PLANNED_HOURS, LATEST_START_A7 = 5.3, 6.0


def jobs(a):
    J = {}
    add = lambda name, cmd, done, weight=1, need=(), prio=5: J.__setitem__(name, dict(cmd=cmd, done=done, weight=weight, need=list(need), prio=prio, tries=0))
    for i, n in enumerate(ORDER):
        arm = n.rsplit("_s", 1)[0]
        add(f"train_{n}", f"python code/train_c.py --config configs/{n}.json --workers 3", lambda n=n: os.path.exists(f"runs/{n}.pt"), a.train_weight, prio=i / 100)
        unk = "--unk-nonmacro" if arm == "A7" else ""
        for mode, sets in ((("smiles_full", NC + CLS + REG),) if arm == "A2" else (("mixed", NC), ("letters", CLS + REG))):
            for ds in sets:
                add(f"eval_{n}_{mode}_{ds}", f"python code/pepbench_eval.py run {DATA} --ckpt runs/{n}.pt --tag {n} --mode {mode} --sets {ds} --tmp /dev/shm/planc_eval {unk}",
                    lambda t=n, m=mode, d=ds: rows(t, m, d) == 5, 1, [f"train_{n}"], 1 + i / 100)
        for mode in dict(A2=["smiles_full"], A6=["mixed", "smiles_full"]).get(arm, ["mixed"]):
            add(f"diag_e3_{n}_{mode}", f"python code/diag_eval.py e3 --ckpt runs/{n}.pt --tag {n} --mode {mode} {unk}",
                lambda o=f"results/diag/e3__{n}__{mode}.json": os.path.exists(o), 1, [f"train_{n}"], 1 + i / 100 - 0.5)
    return J


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--capacity", type=int, default=10)
    p.add_argument("--train-weight", type=int, default=4)
    p.add_argument("--train-max", type=int, default=2)
    a = p.parse_args()
    os.makedirs("logs/p1b", exist_ok=True)
    log = open("logs/p1b/scheduler.log", "a", buffering=1)
    say = lambda *x: print(time.strftime("%F %T"), *x, file=log)

    def stop(why):
        say("STOP:", why)
        open("results/STOP_B", "a").write(time.strftime("%F %T ") + why + "\n")

    for f, line in (("test_fast", "ALL FAST TESTS PASSED"), ("test_dual_view", "ALL PASSED"), ("test_chem_input", "ALL CHEM INPUT TESTS PASSED")):
        if line not in open(f"logs/p1b/{f}.log").read():
            stop(f"{f} not passed")
            sys.exit(1)
    J, run, failed, dropped = jobs(a), {}, set(), False
    if os.path.exists("results/P1B_DONE"):
        os.remove("results/P1B_DONE")
    if not os.path.exists("logs/p1b/started"):
        open("logs/p1b/started", "w").write(str(time.time()))
    t0 = float(open("logs/p1b/started").read())
    hours = lambda: (time.time() - t0) / 3600
    finished = {k for k, v in J.items() if v["done"]()}
    say(f"start: {len(J)} jobs, {len(finished)} already finished, capacity {a.capacity}, training weight {a.train_weight}, at most {a.train_max} at a time")
    halt = os.path.exists("results/STOP_B")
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
        agreed = [f"train_{n}" for n in ORDER if not n.startswith("A7")]
        if not dropped and hours() > LATEST_START_A7 and not set(agreed) <= finished:
            dropped = True
            J = {k: v for k, v in J.items() if "A7" not in k or k in finished or k in run}
            say("A7 dropped: the agreed trainings took longer than", LATEST_START_A7, "hours")
        load = sum(J[k]["weight"] for k in run)
        if not halt:
            for k in sorted((k for k in J if k not in finished | failed and k not in run), key=lambda k: J[k]["prio"]):
                j = J[k]
                if any(n not in finished for n in j["need"]):
                    continue
                if load + j["weight"] > a.capacity or k.startswith("train_") and sum(x.startswith("train_") for x in run) >= a.train_max:
                    continue
                run[k] = (subprocess.Popen(j["cmd"], shell=True, stdout=open(f"logs/p1b/{k}.log", "a"), stderr=subprocess.STDOUT), time.time())
                load += j["weight"]
        if not run:
            break
        time.sleep(3)
    left = [k for k in J if k not in finished]
    for c in ("python code/pepbench_eval.py table", "python code/summary_b.py"):
        r = subprocess.run(c + " > logs/p1b/report.log 2>&1", shell=True).returncode
        say("report:", c, "exit code", r)
    say(f"P1b finished in {hours():.2f} h; not finished: {left or 'nothing'}")
    open("results/P1B_DONE", "w").write(json.dumps(dict(hours=hours(), not_finished=left, halted=halt, a7_dropped=dropped)))


if __name__ == "__main__":
    main()
