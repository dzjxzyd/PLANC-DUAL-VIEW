"""requirements.txt (name==version) -> 'sha256 url filename' of the matching wheel on PyPI, for Linux x86_64 and CPython 3.12"""
import concurrent.futures as cf, json, re, sys, urllib.request

def pick(line):
    n, v = line.split("==")
    d = json.load(urllib.request.urlopen(f"https://pypi.org/pypi/{n}/{v}/json", timeout=30))
    best = None
    for u in d["urls"]:
        f = u["filename"]
        if not f.endswith(".whl"):
            continue
        py, abi, plat = f[:-4].split("-")[-3:]
        if plat != "any" and not ("x86_64" in plat and "manylinux" in plat):
            continue
        m = re.search(r"manylinux_2_(\d+)", plat)
        if m and int(m.group(1)) > 39:
            continue
        s = 3 if py == abi == "cp312" else 2 if abi == "abi3" and int(re.search(r"cp3(\d+)", py).group(1)) <= 12 else 1 if abi == "none" and "py3" in py else 0
        if s and (best is None or s > best[0]):
            best = (s, u["digests"]["sha256"], u["url"], f, u["size"])
    return line, best

req = [l.strip() for l in open(sys.argv[1]) if l.strip()]
with cf.ThreadPoolExecutor(12) as ex:
    r = list(ex.map(pick, req))
print("no wheel:", [l for l, b in r if b is None], "| total MB", round(sum(b[4] for _, b in r if b) / 1e6), "| largest", sorted(((round(b[4] / 1e6), l) for l, b in r if b), reverse=True)[:12], file=sys.stderr)
for _, b in sorted((x for x in r if x[1]), key=lambda x: -x[1][4]):
    print(b[1], b[2], b[3])
