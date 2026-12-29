"""config of one full-scale run (plan C, section 8.4; results/P2_plan.md): the config of the small run, only length, mixture and natural pool change"""
import json, os, sys

CHANGES = dict(steps=461500, natural=416, monomer=32, index="idx_full.npy", extra_natural="extra_full.npy", rule_window=15, keep_every=100000)


def make(version, root="."):
    base = json.load(open(f"{root}/configs/{version}_s0.json"))
    c = dict(base, name=f"{version}_full_s0", **CHANGES)
    json.dump(c, open(f"{root}/configs/{c['name']}.json", "w"), indent=1)
    return c["name"], {k: (base.get(k), c[k]) for k in c if base.get(k) != c[k]}


if __name__ == "__main__":
    for v in sys.argv[1:]:
        print(*make(v, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
