"""Alignment checks 1 and 3 of the evaluation rules: PepBenchmark's own runners, untouched. One JSON per run in results/align/.

  check_official.py esm <data set> <fold> [--deterministic]     ESM2-8M fine-tuning, FP32, paper settings
  check_official.py rf <fold>                                   random forest on ECFP6, nc-cpp_pampa, ecfp_split
"""
import json
import os
import shutil
import sys
import time

ROOT = "/workspace/planc"
sys.path.insert(0, f"{ROOT}/third_party/PepBenchmark/src")
from pepbenchmark.dataset_manager.single_dataset import SinglePeptideDatasetManager

det = "--deterministic" in sys.argv
v = [x for x in sys.argv[1:] if not x.startswith("--")]
kind, ds, fold = (v[0], "nc-cpp_pampa", int(v[1])) if v[0] == "rf" else (v[0], v[1], int(v[2]))
reg = ds.endswith(("_mic", "_hc50", "pampa"))
task, split = "regression" if reg else "binary_classification", "ecfp_split" if ds.startswith("nc-") else "hybrid_split"
out = f"{ROOT}/results/align/{'official_det' if det else 'official'}"
os.makedirs(out, exist_ok=True)
tmp, t0 = f"/dev/shm/planc_official/{kind}_{ds}_{fold}_{os.getpid()}", time.time()
data = f"{ROOT}/data/PepBenchData/PepBenchData-50"
if kind == "esm":
    import torch
    from pepbenchmark.model.plm_model import build_plm_model
    if det:
        torch.use_deterministic_algorithms(True)
    m = SinglePeptideDatasetManager(ds, official_feature_names=["fasta", "label"], dataset_dir=data)
    r = build_plm_model(model_type="plm", dataset=m, task_type=task, model_name=f"{ROOT}/third_party/esm2_t6_8M_UR50D", epochs=50, batch_size=64, learning_rate=5e-5,
                        weight_decay=0, early_stopping_patience=5, base_dir=tmp).run(run_seed=42 + fold, fold_seed=fold, split_type=split)
else:
    from pepbenchmark.model.fp_model import build_fp_model
    m = SinglePeptideDatasetManager(ds, official_feature_names=["ecfp6", "label"], dataset_dir=data)
    r = build_fp_model("rf", model_name="rf", dataset=m, task_type=task, fingerprint_type="ecfp6").run(run_seed=42 + fold, fold_seed=fold, split_type=split, base_dir=tmp)
json.dump(dict(kind=kind, dataset=ds, fold=fold, run_seed=42 + fold, deterministic=det, test=r.test_metrics, n=[r.train_samples, r.valid_samples, r.test_samples], seconds=time.time() - t0),
          open(f"{out}/{kind}__{ds}__{fold}.json", "w"), default=float)
shutil.rmtree(tmp, ignore_errors=True)
print("[done]", kind, ds, fold, {k: round(float(x), 4) for k, x in r.test_metrics.items() if k in ("roc-auc", "mae")}, f"{time.time() - t0:.0f}s", flush=True)
