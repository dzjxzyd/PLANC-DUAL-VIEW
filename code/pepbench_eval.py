"""PepBenchmark evaluation for plan C, following peptide-lm-v3-eval.md (protocol "exact").

Run     python pepbench_eval.py run --data PepBenchData/PepBenchData-50 --helmbert HELM-BERT \
              --ckpt runs/A5_s0.pt --tag A5_s0 --mode letters --sets q10
        python pepbench_eval.py run ... --pepbert pepbert --tag PepBERT-large-UniParc --mode letters --sets natural
Rule    python pepbench_eval.py rule --data ... --helmbert ...        ("any modification => positive" reference)
Tables  python pepbench_eval.py table                                 (next to the paper's numbers)
        python pepbench_eval.py diff --a A5_s0:mixed --b A0_s0:mixed   (paired by seed)

mode    letters      natural sets, one token per residue; the test set is ALSO predicted fully written as SMILES
                     by the same fine-tuned model (row "letters_to_smiles")
        smiles_full  every residue written as SMILES (all 31 sets)
        mixed        letters where a letter / macro exists, SMILES for the rest (the five nc- sets)

        python pepbench_eval.py run ... --esm esm2_t6_8M_UR50D --tag ESM2-8M --mode letters --sets nonfouling,antiviral      (alignment check 2)

Several processes may write to the same --out file (it is locked while a finished run is added). Added for the runs on the GPU box, not in the
original attachment: --esm, --deterministic, the lock, code_commit from the file COMMIT.

A checkpoint is torch.save({"model": model.state_dict(), "arch": dict(d=320, n=6, h=8, ff=640)}).
Finished (tag, mode, dataset, seed) runs are skipped, so an interrupted job can simply be restarted.
"""
import argparse
import csv
import datetime
import fcntl
import json
import os
import random
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import chem_input as CI
import dual_view as V
import hybrid_peptide_tokenizer as H

SEEDS = [(42, 0), (43, 1), (44, 2), (45, 3), (46, 4)]                     # (run_seed, fold_seed), fixed by the benchmark
NAT_CLS = ("ace_inhibitory allergen antiaging antibacterial anticancer antidiabetic antifungal antiinflamatory antimicrobial "
           "antioxidant antiparasitic antiviral bbp cpp dppiv_inhibitors hemolytic neuropeptide neurotoxin nonfouling "
           "quorum_sensing toxicity ttca").split()
NAT_REG = "antimicrobial_E_coli_mic antimicrobial_P_aeruginosa_mic antimicrobial_S_aureus_mic hemolytic_hc50".split()
NC_CLS = "nc-antibacterial nc-antifungal nc-antimicrobial nc-hemolytic".split()
NC_REG = ["nc-cpp_pampa"]
GROUPS = {"natural cls (22)": NAT_CLS, "natural reg (4)": NAT_REG, "nc cls (4)": NC_CLS, "nc-cpp_pampa": NC_REG}
Q10 = ("nonfouling antiviral antiparasitic hemolytic toxicity antimicrobial_E_coli_mic hemolytic_hc50 "
       "nc-antibacterial nc-hemolytic nc-cpp_pampa").split()
SETS = {"natural": NAT_CLS + NAT_REG, "nc": NC_CLS + NC_REG, "all": NAT_CLS + NAT_REG + NC_CLS + NC_REG, "q10": Q10}
FIELDS = ("plan model_tag checkpoint input_mode dataset task split_type run_seed fold_seed metric value n_train n_valid n_test "
          "best_epoch max_len_tokens truncated_frac protocol precision code_commit pepbench_commit date").split()
PEPBENCH_COMMIT = "2fdb73230d1cb3751355eb31b0bb46d8ab065229"
is_reg = lambda ds: ds in NAT_REG + NC_REG


# ------------------------------------------------------------------ data

def read_col(path):
    d = pd.read_csv(path)
    assert list(d.columns) == ["feature"], (path, list(d.columns))
    return d.feature.tolist()


def load_dataset(root, ds, tk_nat, tk_nc):
    """-> (list of slot lists, labels, splits by fold). Every row is kept, in file order."""
    p = os.path.join(root, ds)
    y = np.array(read_col(f"{p}/label.csv"), dtype=np.float64)
    if ds.startswith("nc-"):
        helm = [h.strip() for h in read_col(f"{p}/helm.csv")]
        slots = [V.slots_from_helm(tk_nc, h) for h in helm]
        split = "ecfp_split"
    else:
        seq = [s.strip() for s in read_col(f"{p}/fasta.csv")]
        odd = sum(bool(set(s) - set(H.L_AA)) for s in seq)
        if odd:
            print(f"  {ds}: {odd} sequences contain letters outside the 20 standard ones (fed as <unk>)")
        slots = [V.slots_from_fasta(tk_nat, s) for s in seq]
        split = "hybrid_split"
    sp = json.load(open(f"{p}/{split}.json"))
    folds = {k: sp[f"seed_{k}"] for _, k in SEEDS}
    assert len(slots) == len(y), (ds, len(slots), len(y))
    for f in folds.values():
        a, b, c = (set(f[k]) for k in ("train", "valid", "test"))
        assert not (a & b or a & c or b & c) and max(a | b | c) < len(y), ds
    return slots, y, folds, split


class Rows(torch.utils.data.Dataset):
    def __init__(self, enc, y, idx, reg):
        self.enc, self.y, self.idx, self.reg = enc, y, idx, reg

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        ids, slot, intra = self.enc[j]
        return {"input_ids": ids, "slot": slot, "intra": intra, "labels": float(self.y[j]) if self.reg else int(self.y[j])}


def make_collator(pad, reg):
    def f(items):
        ids, slot, intra = V.collate([(x["input_ids"], x["slot"], x["intra"]) for x in items], pad)
        lab = torch.tensor([x["labels"] for x in items], dtype=torch.float32 if reg else torch.long)
        return {"input_ids": ids, "slot": slot, "intra": intra, "labels": lab}
    return f


def encode(vb, slots, mode, unk_nonmacro):
    """Canonical spelling only: no BPE-dropout, no masking, no truncation."""
    full = mode == "smiles_full"
    return [vb.build(s, expand=set(range(len(s))) if full else (), train=False, unk_nonmacro=unk_nonmacro) for s in slots]


# ------------------------------------------------------------------ model

class ForPepBench(nn.Module):
    """Encoder + the head of EsmForSequenceClassification (dense, tanh, out_proj) on the mean of the residue slots."""

    def __init__(self, enc, caps, n_out):
        super().__init__()
        self.enc, self.n_out = enc, n_out
        for h in ("tok_head", "res_head", "chem_head", "proj"):               # pretraining heads are not used here
            setattr(enc, h, nn.Identity())
        self.register_buffer("caps", torch.tensor(caps))
        self.dense, self.out = nn.Linear(enc.d, enc.d), nn.Linear(enc.d, n_out)
        for m in (self.dense, self.out):
            nn.init.normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, input_ids, slot, intra, labels=None):
        x, keep = self.enc(input_ids, slot, intra)
        z = self.enc.pool_slots(x, slot, keep, int(slot.max()) + 1)
        # a slot counts if it holds at least one token that is not a terminal cap / chain separator
        tok = keep & ~torch.isin(input_ids, self.caps)
        w = torch.zeros(z.shape[:2], device=z.device).scatter_add_(1, slot, tok.float()).clamp(max=1)[..., None]
        h = (z * w).sum(1) / w.sum(1).clamp(min=1)
        logits = self.out(torch.tanh(self.dense(h)))
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.mse_loss(logits[:, 0], labels) if self.n_out == 1 else F.cross_entropy(logits, labels)
        return out


class EsmForPepBench(nn.Module):
    """ESM2 behind the same data set, collator, loss and scoring as our own models: alignment check 2 of the evaluation rules."""

    def __init__(self, path, n_out):
        super().__init__()
        from transformers import AutoModelForSequenceClassification
        self.m, self.n_out = AutoModelForSequenceClassification.from_pretrained(path, num_labels=n_out), n_out

    def forward(self, input_ids, slot, intra, labels=None):
        logits = self.m(input_ids=input_ids, attention_mask=(input_ids != self.m.config.pad_token_id).long()).logits
        out = {"logits": logits}
        if labels is not None:
            out["loss"] = F.mse_loss(logits[:, 0], labels) if self.n_out == 1 else F.cross_entropy(logits, labels)
        return out


def encode_esm(path, seqs):
    from transformers import AutoTokenizer
    t = AutoTokenizer.from_pretrained(path)
    return [(i, list(range(len(i))), [0] * len(i)) for i in t(seqs, truncation=False)["input_ids"]], t.pad_token_id


def build_encoder(a, tk, make=None, vb=None):
    if a.pepbert:
        pv = json.load(open(f"{a.pepbert}/tokenizer.json"))["model"]["vocab"]
        # Build the published model first and go on from its random state: the classification head then starts from the same values as in plans
        # A and B, which use the published model.py. Otherwise the P rows differ by the luck of the head (median 0.7 AUC points per seed).
        import importlib.util
        spec = importlib.util.spec_from_file_location("pepbert_published", f"{a.pepbert}/model.py")
        pb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(pb)
        pb.build_transformer(len(pv), 52, d_model=320)
        state = torch.get_rng_state()
        enc = V.DualViewEncoder(len(tk.vocab), tk.vocab["<pad>"], len(tk.macros), 532)
        torch.set_rng_state(state)
        V.load_pepbert(enc, torch.load(f"{a.pepbert}/tmodel_17.pt", map_location="cpu")["model_state_dict"], tk.vocab, pv)
        return enc
    return make(vb)


# ------------------------------------------------------------------ training, settings of plm_model.py @2fdb732 (paper Table 17)

def training_args(out, seed, a):
    from transformers import TrainingArguments
    kw = dict(output_dir=out, num_train_epochs=a.epochs, learning_rate=a.lr, per_device_train_batch_size=64,
              per_device_eval_batch_size=64, warmup_steps=0, weight_decay=0.0, gradient_accumulation_steps=1, seed=seed,
              load_best_model_at_end=True, report_to="none", save_total_limit=1, logging_strategy="epoch",
              save_strategy="epoch", metric_for_best_model="eval_loss", greater_is_better=False,
              dataloader_num_workers=0, fp16=False, bf16=a.bf16)
    if a.pepbench:                                                          # use the official factory itself
        sys.path.insert(0, f"{a.pepbench}/src")
        from pepbenchmark.model.plm_model import PLMConfig, RuntimeSettings, TrainerFactory, TrainingSettings
        cfg = PLMConfig(runtime=RuntimeSettings(bf16=a.bf16), training=TrainingSettings(epochs=a.epochs, learning_rate=a.lr))
        args = TrainerFactory.build_training_arguments(cfg, out, seed)
        for k, v in kw.items():
            got = getattr(args, k)
            assert k == "report_to" or str(getattr(got, "value", got)) == str(v), (k, got, v)
        return args
    try:
        return TrainingArguments(eval_strategy="epoch", **kw)
    except TypeError:
        return TrainingArguments(evaluation_strategy="epoch", **kw)


def score(y, logits, reg):
    from scipy.stats import spearmanr
    from sklearn import metrics as M
    if reg:
        p = logits.reshape(-1)
        return {"mae": M.mean_absolute_error(y, p), "rmse": M.mean_squared_error(y, p) ** 0.5, "r2": M.r2_score(y, p),
                "spearman": float(spearmanr(y, p)[0])}
    e = np.exp(logits - logits.max(1, keepdims=True))
    p = (e / e.sum(1, keepdims=True))[:, 1]
    return {"roc-auc": M.roc_auc_score(y, p), "pr-auc": M.average_precision_score(y, p),
            "mcc": M.matthews_corrcoef(y, logits.argmax(1)), "accuracy": M.accuracy_score(y, logits.argmax(1))}


def commit(path):
    if os.path.exists(f"{path}/COMMIT"):                                    # the GPU box has a copy of the code, not the repository
        return open(f"{path}/COMMIT").read().strip()
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def append(out, rows):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, FIELDS)
        if f.seek(0, 2) == 0:
            w.writeheader()
        w.writerows(rows)
        f.flush()


def done(out):
    if not os.path.exists(out):
        return set()
    with open(out) as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        d = pd.read_csv(f)
    return set(zip(d.model_tag, d.input_mode, d.dataset, d.run_seed, d.protocol))


def tokenizers(a):
    vocab = f"{HERE}/plan_c_vocab.json"
    nat = H.HybridPeptideTokenizer.load(vocab, f"{a.helmbert}/data/monomer_library/helm_monomer_library.csv")
    return nat, H.HybridPeptideTokenizer.load(vocab, f"{HERE}/pepbenchmark_monomer_library.csv")


def run(a):
    from transformers import EarlyStoppingCallback, Trainer
    tk, tk_nc = tokenizers(a)
    builder, make = CI.load(a.ckpt, tk) if a.ckpt else (V.ViewBuilder, None)    # versions with chemistry input have their own builder and encoder
    vb, vb_nc = builder(tk, n_variants=1), builder(tk_nc, n_variants=1)
    if a.deterministic:
        torch.use_deterministic_algorithms(True)
    proto = "exact" if (a.lr, a.epochs) == (5e-5, 50) else "tuned"
    names = SETS.get(a.sets) or a.sets.split(",")
    names = [d for d in names if (a.mode == "smiles_full") or (d.startswith("nc-") == (a.mode == "mixed"))]
    for ds in names:
        have = done(a.out)
        todo = [s for s in SEEDS if (a.tag, a.mode, ds, s[0], proto) not in have]
        if not todo:
            print("skip", ds)
            continue
        slots, y, folds, split = load_dataset(a.data, ds, tk, tk_nc)
        b, reg = (vb_nc if ds.startswith("nc-") else vb), is_reg(ds)
        enc = encode(b, slots, a.mode, a.unk_nonmacro)
        pad = b.v["<pad>"]
        if a.esm:
            enc, pad = encode_esm(a.esm, [x.strip() for x in read_col(f"{a.data}/{ds}/fasta.csv")])
        views = {a.mode: enc}
        if a.mode == "letters" and not a.pepbert and not a.unk_nonmacro and not a.esm:
            views["letters_to_smiles"] = encode(b, slots, "smiles_full", False)
        caps = [b.v[t] for t in ("<N_H>", "<C_OH>", "<chain>")]
        col = make_collator(pad, reg)
        for rs, fs in todo:
            random.seed(rs), np.random.seed(rs), torch.manual_seed(rs), torch.cuda.manual_seed_all(rs)
            model = EsmForPepBench(a.esm, 1 if reg else 2) if a.esm else ForPepBench(build_encoder(a, tk, make, b), caps, 1 if reg else 2)
            f, tmp = folds[fs], os.path.join(a.tmp, f"{a.tag}_{a.mode}_{ds}_{rs}")
            tr = Trainer(model=model, args=training_args(tmp, rs, a), data_collator=col,
                         train_dataset=Rows(enc, y, f["train"], reg), eval_dataset=Rows(enc, y, f["valid"], reg),
                         callbacks=[EarlyStoppingCallback(early_stopping_patience=5)])
            tr.train()
            logs = [x for x in tr.state.log_history if "eval_loss" in x]
            best = min(logs, key=lambda x: x["eval_loss"])["epoch"]
            rows = []
            for mode, e in views.items():
                p = tr.predict(Rows(e, y, f["test"], reg)).predictions
                p = np.asarray(p[0] if isinstance(p, tuple) else p)
                assert np.isfinite(p).all() and len(p) == len(f["test"])
                for m, v in score(y[f["test"]], p, reg).items():
                    rows.append(dict(plan="C", model_tag=a.tag, checkpoint=a.ckpt or a.pepbert or a.esm, input_mode=mode, dataset=ds,
                                     task="regression" if reg else "binary_classification", split_type=split, run_seed=rs, fold_seed=fs,
                                     metric=m, value=round(float(v), 6), n_train=len(f["train"]), n_valid=len(f["valid"]),
                                     n_test=len(f["test"]), best_epoch=best, max_len_tokens=max(len(x[0]) for x in e), truncated_frac=0,
                                     protocol=proto, precision="bf16" if a.bf16 else "fp32", code_commit=commit(HERE),
                                     pepbench_commit=PEPBENCH_COMMIT, date=datetime.date.today().isoformat()))
            append(a.out, rows)
            shutil.rmtree(tmp, ignore_errors=True)
            main = "mae" if reg else "roc-auc"
            print(ds, rs, {r["input_mode"]: r["value"] for r in rows if r["metric"] == main}, "best epoch", best, flush=True)


def rule(a):
    """AUC of 'any modification at all => positive' on the same test folds."""
    from sklearn.metrics import roc_auc_score
    tk, tk_nc = tokenizers(a)
    plain = {tk_nc.macros[f"<{x}>"] for x in H.L_AA}
    for ds in NC_CLS:
        if not os.path.isdir(f"{a.data}/{ds}"):
            continue
        slots, y, folds, split = load_dataset(a.data, ds, tk, tk_nc)
        s = np.array([float(any(x.kind == "chain" or x.kind == "res" and (x.links or x.template not in plain) for x in p)) for p in slots])
        print(ds, "unmodified among negatives", f"{int((s[y == 0] == 0).sum())}/{int((y == 0).sum())}",
              "among positives", f"{int((s[y == 1] == 0).sum())}/{int((y == 1).sum())}")
        append(a.out, [dict(plan="C", model_tag="rule_any_modification", input_mode="rule", dataset=ds, task="binary_classification",
                            split_type=split, run_seed=rs, fold_seed=fs, metric="roc-auc", value=round(roc_auc_score(y[folds[fs]["test"]], s[folds[fs]["test"]]), 6),
                            n_test=len(folds[fs]["test"]), protocol="exact", pepbench_commit=PEPBENCH_COMMIT,
                            date=datetime.date.today().isoformat()) for rs, fs in SEEDS])


# ------------------------------------------------------------------ tables

def main_metric(a):
    d = pd.read_csv(a.out)
    d = d[(d.protocol == a.protocol) & d.metric.isin(["roc-auc", "mae"])].copy()
    d.loc[d.metric == "roc-auc", "value"] *= 100
    d["model"] = d.model_tag + ":" + d.input_mode
    n = d.groupby(["model", "dataset"]).run_seed.nunique()
    if (n != 5).any():
        print("WARNING, not five seeds:\n", n[n != 5].to_string())
    return d


def table(a):
    d = main_metric(a)
    base = pd.read_csv(f"{HERE}/paper_baselines.csv")
    out = []
    for g, ds in GROUPS.items():
        dec = 1 if "cls" in g else 3
        cols = [m for m in ("RF", "ChemBERTa", "PeptideCLM", "ESM2-8M", "ESM2-150M-F") if ((base.model == m) & base.dataset.isin(ds)).any()]
        ours = sorted(d[d.dataset.isin(ds)].model.unique())
        if not ours:
            continue
        rows, avg = [], {}
        for x in ds:
            r = {"dataset": x}
            for m in cols:
                b = base[(base.model == m) & (base.dataset == x)].iloc[0]
                r["paper " + m] = f"{b['mean']:.{dec}f}±{b['std']:.{dec}f}"
                avg.setdefault("paper " + m, []).append(b["mean"])
            for m in ours:
                v = d[(d.model == m) & (d.dataset == x)].value
                r[m] = f"{v.mean():.{dec}f}±{v.std(ddof=0):.{dec}f}" if len(v) else "-"
                avg.setdefault(m, []).append(v.mean() if len(v) else np.nan)
            rows.append(r)
        if len(ds) > 1:                                                     # an average needs every dataset of the group
            rows.append({"dataset": "average"} | {m: ("incomplete" if np.isnan(v).any() else f"{np.mean(v):.{dec}f}") for m, v in avg.items()})
        t = pd.DataFrame(rows)
        out.append(f"## {g}, {'ROC-AUC x100, higher is better' if dec == 1 else 'MAE, lower is better'}\n\n" + to_md(t))
    txt = "\n\n".join(out) + "\n"
    open(os.path.join(os.path.dirname(a.out) or ".", "pepbench_tables.md"), "w").write(txt)
    print(txt)


def to_md(t):
    return "\n".join(["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)] + ["| " + " | ".join(map(str, r)) + " |" for r in t.values])


def diff(a):
    """Paired difference A - B on identical (run_seed, fold_seed); positive = A better for both metrics."""
    d = main_metric(a)
    for g, ds in GROUPS.items():
        p = d[d.dataset.isin(ds)].pivot_table(index=["dataset", "run_seed"], columns="model", values="value")
        if not {a.a, a.b} <= set(p.columns):
            continue
        q = p[[a.a, a.b]].dropna()
        if q.empty:
            continue
        x = (q[a.a] - q[a.b]) * (1 if "cls" in g else -1)
        by = x.groupby("dataset").mean()
        s = x.groupby("run_seed").mean()
        line = 0.5 if "cls" in g else 0.01
        same = int((np.sign(by) == np.sign(by.mean())).sum())
        verdict = "difference" if abs(by.mean()) > line and same > len(by) / 2 else "no resolvable difference"
        seeds = int((np.sign(s) == np.sign(by.mean())).sum())
        print(f"{g}: {len(by)} datasets, mean {by.mean():+.3f}, sd over seeds {s.std(ddof=0):.3f}, in that direction: "
              f"{same}/{len(by)} datasets, {seeds}/{len(s)} seeds -> {verdict}")


if __name__ == "__main__":
    P = argparse.ArgumentParser()
    S = P.add_subparsers(dest="cmd", required=True)
    for c in ("run", "rule", "table", "diff"):
        q = S.add_parser(c)
        q.add_argument("--out", default="results/pepbench_long.csv")
        q.add_argument("--protocol", default="exact")
        if c in ("run", "rule"):
            q.add_argument("--data", required=True)
            q.add_argument("--helmbert", required=True)
        if c == "run":
            q.add_argument("--ckpt", default="")
            q.add_argument("--pepbert", default="")
            q.add_argument("--esm", default="", help="folder of facebook/esm2_t6_8M_UR50D: alignment check 2")
            q.add_argument("--deterministic", action="store_true", help="deterministic GPU kernels (set CUBLAS_WORKSPACE_CONFIG=:4096:8)")
            q.add_argument("--pepbench", default="", help="clone of ZGCI-AI4S-Pep/PepBenchmark: take TrainingArguments from the official factory")
            q.add_argument("--tag", required=True)
            q.add_argument("--mode", required=True, choices=["letters", "smiles_full", "mixed"])
            q.add_argument("--sets", default="all", help="all | natural | nc | q10 | comma-separated dataset names")
            q.add_argument("--unk-nonmacro", dest="unk_nonmacro", action="store_true", help="arm A0: monomers without a token become <unk>")
            q.add_argument("--lr", type=float, default=5e-5)
            q.add_argument("--epochs", type=int, default=50)
            q.add_argument("--bf16", action="store_true")
            q.add_argument("--tmp", default="tmp_eval")
        if c == "diff":
            q.add_argument("--a", required=True)
            q.add_argument("--b", required=True)
    a = P.parse_args()
    if a.cmd == "run" and bool(a.ckpt) + bool(a.pepbert) + bool(a.esm) != 1:
        P.error("give exactly one of --ckpt, --pepbert and --esm")
    {"run": run, "rule": rule, "table": table, "diff": diff}[a.cmd](a)
