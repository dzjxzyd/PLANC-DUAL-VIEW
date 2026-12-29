"""configs of the second small round (results/P1b_plan.md): copies of the P1 configs, only name, version and seed change"""
import json, os
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
for new, old, seeds in (("A1", "A1", (1, 2)), ("A2", "A2", (1, 2)), ("A4", "A4", (1, 2)), ("A6", "A4", (0, 1)), ("A7", "A0", (0, 1))):
    base = json.load(open(f"configs/{old}_s0.json"))
    assert base["arm"] == old and base["seed"] == 0
    for s in seeds:
        c = dict(base, name=f"{new}_s{s}", arm=new, seed=s)
        assert c["data"] == ("no_monomer" if new == "A7" else "standard")
        json.dump(c, open(f"configs/{c['name']}.json", "w"), indent=1)
        print(c["name"], {k: (base[k], c[k]) for k in c if c[k] != base[k]})
