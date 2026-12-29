"""Pretrain one arm of plan C (section 8).

    python train_c.py --config configs/A5_s0.json [--max-steps 1000 --tag speed]

Writes runs/<name>/log.jsonl      every 200 steps: each loss term WITHOUT its weight, the weighted total, real tokens per second
       runs/<name>/valid.jsonl    every 1,000 steps: the same terms on 20,000 natural and 3,000 modified validation peptides (fixed masks)
       runs/<name>/resume.pt      model, optimiser, quota schedule; the same command continues an interrupted run
       runs/<name>/step_<n>.pt    weights in between, only if the config has keep_every
       runs/<name>.pt             final checkpoint in the format pepbench_eval.py reads
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import chem_input as CI
import dual_view as V
import fastdata as D
import fastmodel as M

ARCH = dict(d=320, n=6, h=8, ff=640)


def quotas(cfg, n_modified):
    q = V.quota(n_modified, cfg["steps"], cfg["batch"], cfg["natural"], cfg["monomer"])
    return variant(cfg["data"], q)


def variant(data, q):
    """the three data controls and arm A0 (section 8.2)"""
    if data == "no_monomer":                      # A0 never sees a structure: natural peptides instead of lone monomers
        return dict(q, monomer=0, extra=q["monomer"])
    if data == "natural_only":                    # A5-natural
        return dict(q, natural=q["natural"] + q["modified"] + q["graft"], modified=0, graft=0)
    if data == "no_graft":                        # A5-no-graft
        return dict(q, natural=q["natural"] + q["graft"], graft=0)
    return q


def halve(q):
    """over-fitting rule: half of the modified quota goes to the grafts (or, in the arm without grafts, to natural peptides)"""
    k = q["modified"] - q["modified"] // 2
    to = "graft" if q["graft"] else "natural"
    return dict(q, modified=q["modified"] // 2, **{to: q[to] + k})


def overfits(valid_mod, train_avg, since, every, k=1):
    """The rule of section 8.1: modified validation loss rose three times in a row while the training loss fell. k > 1 (full-scale run): averages over blocks of
    k validations are compared, because between two single validations the change is smaller than the noise. since = steps after the last change."""
    if len(valid_mod) % k or since <= 3 * k * every:
        return False
    m, t = ([float(np.mean(x[j:j + k])) for j in range(0, len(x), k)] for x in (valid_mod, train_avg))
    return len(m) > 3 and m[-1] > m[-2] > m[-3] > m[-4] and t[-1] < t[-4]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--config", required=True)
    a.add_argument("--max-steps", type=int, default=0, help="timing run: stop early, keep the schedule of the full run")
    a.add_argument("--tag", default="")
    a.add_argument("--workers", type=int, default=4)
    a = a.parse_args()
    cfg = json.load(open(a.config))
    name = cfg["name"] + (f"_{a.tag}" if a.tag else "")
    out = f"runs/{name}"
    os.makedirs(out, exist_ok=True)
    say = lambda f, **k: open(f"{out}/{f}.jsonl", "a").write(json.dumps(k) + "\n")
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    st, arm = D.Store(cfg["compiled"], cfg["natural_dir"], index=cfg.get("index", "idx_small.npy"), extra=cfg["extra_natural"]), D.ARMS[cfg["arm"]]
    chem = torch.tensor(np.load(f"{cfg['compiled']}/chem.npy"), device="cuda") if arm["chem"] else None
    w = {k: v for k, v in V.WEIGHTS.items()}
    rows = CI.training_table(cfg["compiled"]) if arm.get("chem_in") else None

    def fresh(lr):
        torch.manual_seed(cfg["seed"])
        m = (M.FastEncoder(len(D.VOCAB), D.PAD, 76, 532, **ARCH) if rows is None else CI.ChemFast(len(D.VOCAB), D.PAD, 76, 532, table=rows, **ARCH)).cuda()
        dec, no = [p for p in m.parameters() if p.dim() > 1], [p for p in m.parameters() if p.dim() <= 1]
        return m, torch.optim.AdamW([dict(params=dec, weight_decay=cfg["weight_decay"]), dict(params=no, weight_decay=0.0)], lr=lr, betas=(0.9, 0.98), fused=True)

    s = dict(step=0, lr=cfg["lr"], schedule=[(0, quotas(cfg, st.n_modified))], valid_mod=[], train_avg=[], seconds=0.0, events=[])
    model, opt = fresh(s["lr"])
    if os.path.exists(f"{out}/resume.pt"):
        c = torch.load(f"{out}/resume.pt", map_location="cuda", weights_only=False)
        model.load_state_dict(c["model"]), opt.load_state_dict(c["opt"])
        s = c["state"]
    n_macro = len([t for t in D.VOCAB if t.startswith("<") and 22 <= D.VOCAB[t] < 98])
    assert n_macro == 76
    json.dump(dict(cfg, arch=ARCH, weights=w, quota=s["schedule"][0][1], n_modified=st.n_modified, natural_pool=len(st.nat), monomers=len(st.mono), graftable=len(st.pool),
                   parameters=sum(p.numel() for p in model.parameters()), torch=torch.__version__, gpu=torch.cuda.get_device_name()), open(f"{out}/config.json", "w"), indent=1)
    steps, stop = cfg["steps"], a.max_steps or cfg["steps"]

    def save(path):
        extra = {} if rows is None else {"chem_scale": json.load(open(f"{cfg['compiled']}/chem_scale.json"))}      # chem_input.load recognises the version by this
        torch.save({"model": model.state_dict(), "arch": ARCH} | extra, f"{path}.tmp")
        os.replace(f"{path}.tmp", path)

    def rate(i):
        u = cfg["warmup"]
        return s["lr"] * (min(1, (i + 1) / u) if i < u else 1 - 0.9 * (i - u) / (steps - u))

    def loader(i):
        ds = D.Batches(st, arm, s["schedule"], cfg["seed"], cfg.get("never_expand", ()))
        return iter(torch.utils.data.DataLoader(ds, batch_size=None, sampler=range(i, stop), num_workers=a.workers, prefetch_factor=8, pin_memory=True, multiprocessing_context="fork"))

    def run(b):
        with torch.autocast("cuda", torch.bfloat16):
            return M.losses(model, b, chem, w, arm["align"])

    valid = {k: [M.unpack(x.cuda(), m) for x, m in ((torch.from_numpy(x), m) for x, m in v)]
             for k, v in D.valid_batches(D.Batches(st, arm, s["schedule"], 0, cfg.get("never_expand", ()))).items()}

    @torch.no_grad()
    def validate():
        r = {}
        for part, bs in valid.items():
            tot, cnt = {}, {}
            for b in bs:
                L, n = run(b)
                for k in L:
                    tot[k], cnt[k] = tot.get(k, 0) + L[k].float() * n[k], cnt.get(k, 0) + n[k]
            r[part] = {k: float(tot[k]) / cnt[k] for k in tot}
            r[part]["total"] = sum(r[part].values())
        return r

    raw = lambda d: {k: round(v / w[k.split("_")[0]], 5) if k != "total" else round(v, 5) for k, v in d.items()}
    it, acc, grad, tok, t0 = loader(s["step"]), {}, 0.0, 0, time.time()
    window = []
    while s["step"] < stop:
        x, meta = next(it)
        i = s["step"]
        for g in opt.param_groups:
            g["lr"] = rate(i)
        L, _ = run(M.unpack(x, meta))
        loss = sum(L.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = grad + torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["clip"], foreach=True)
        opt.step()
        for k, v in (L | {"total": loss}).items():
            acc.setdefault(k, []).append(v.detach())
        tok += meta["tokens"]
        s["step"] = i = i + 1
        if i % cfg["log_every"] == 0 or i == stop:
            keys = list(acc)
            r = dict(zip(keys, torch.stack([torch.stack(acc[k]).float().mean() for k in keys]).tolist()))
            dt, n = time.time() - t0, len(acc["total"])
            s["seconds"] += dt
            say("log", step=i, **raw(r), grad_norm=round(float(grad) / n, 4), lr=rate(i - 1), tokens_per_s=round(tok / dt), steps_per_s=round(n / dt, 2), gpu_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), hours=round(s["seconds"] / 3600, 3))
            window.append(r["total"])
            if not np.isfinite(r["total"]) or i > cfg["warmup"] and r["total"] > 2 * min(window):
                if s["lr"] <= cfg["lr"] / 2:
                    say("log", step=i, event="diverged again at the lower learning rate, stopping")
                    sys.exit(3)
                say("log", step=i, event=f"diverged, restart from step 0 with learning rate {cfg['lr'] / 2}")
                s = dict(s, step=0, lr=cfg["lr"] / 2, schedule=s["schedule"][:1], valid_mod=[], train_avg=[], events=s["events"] + [f"diverged at step {i}"])
                model, opt = fresh(s["lr"])
                it, window = loader(0), []
            acc, grad, tok, t0 = {}, 0.0, 0, time.time()
        if i % cfg["valid_every"] == 0 and s["step"] == i:
            t1 = time.time()
            v = validate()
            s["valid_mod"].append(v["modified"]["total"]), s["train_avg"].append(float(np.mean(window[-(cfg["valid_every"] // cfg["log_every"]):])))
            say("valid", step=i, natural=raw(v["natural"]), modified=raw(v["modified"]), quota=s["schedule"][-1][1], seconds=round(time.time() - t1, 1))
            if s["schedule"][-1][1]["modified"] > 1 and overfits(s["valid_mod"], s["train_avg"], i - s["schedule"][-1][0], cfg["valid_every"], cfg.get("rule_window", 1)):
                s["schedule"] = s["schedule"] + [(i, halve(s["schedule"][-1][1]))]
                s["events"] = s["events"] + [f"step {i}: modified quota halved"]
                say("valid", step=i, event="modified validation loss rose three times while the training loss fell: modified quota halved", quota=s["schedule"][-1][1])
                it = loader(i)
            if not a.max_steps:
                torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), state=s), f"{out}/resume.tmp")
                os.replace(f"{out}/resume.tmp", f"{out}/resume.pt")
                if cfg.get("keep_every") and i % cfg["keep_every"] == 0:
                    save(f"{out}/step_{i}.pt")
            t0 = time.time()
    if not a.max_steps:
        save(f"runs/{name}.pt")
        json.dump(dict(hours=s["seconds"] / 3600, events=s["events"], schedule=s["schedule"], lr=s["lr"]), open(f"{out}/finished.json", "w"), indent=1)
        os.remove(f"{out}/resume.pt")
    print("FINISHED", name, flush=True)


if __name__ == "__main__":
    main()
