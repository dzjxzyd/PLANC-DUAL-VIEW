"""one config per pretraining run of P1 (section 8.2)"""
import json, os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import sys
corpus = sys.argv[1] if len(sys.argv) > 1 else "all"          # all | nomethyl
base = dict(compiled=f"data/compiled_{corpus}", natural_dir="data/natural", extra_natural=f"extra_{corpus}.npy", steps=31250, batch=512, natural=320, monomer=64, lr=8e-4, weight_decay=0.01, warmup=2000, clip=1.0, log_every=200, valid_every=1000)
FKT = [f"<{p}{a}>" for a in "FKT" for p in ("", "d", "me", "med")]
runs = {"A0": ("A0", "no_monomer"), "A1": ("A1", "standard"), "A2": ("A2", "standard"), "A3": ("A3", "standard"), "A4": ("A4", "standard"), "A5": ("A5", "standard"),
        "A5nat": ("A5", "natural_only"), "A5nograft": ("A5", "no_graft"), "A5lro": ("A5", "standard")}
for tag, (arm, data) in runs.items():
    for seed in (0, 1) if tag in ("A0", "A5", "A5nat") else (0,):
        c = dict(name=f"{tag}_s{seed}", arm=arm, data=data, seed=seed, **base)
        if tag == "A5lro":
            c["never_expand"] = FKT
        json.dump(c, open(f"configs/{c['name']}.json", "w"), indent=1)
print(sorted(os.listdir("configs")))
