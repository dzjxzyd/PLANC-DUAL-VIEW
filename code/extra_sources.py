"""Turn extra public sources into one CSV (src, helm) that make_corpus.py --extra can read.

    python extra_sources.py pubchem      --in CID-Biologics.tsv.gz    --out extra_pubchem.csv
    python extra_sources.py peptideatlas --in atlas_build_606.tsv.zip --ptm phospho --out extra_phospho.csv

NOT tested on the real files (the machine this was written on could not download them). Both commands therefore
print what they recognised and what they skipped, with counts. Read that report before using the output.

pubchem       https://ftp.ncbi.nlm.nih.gov/pubchem/Compound/Extras/ . The column that holds HELM is found by content.
peptideatlas  "Database tables exported as TSV dump file" of a PTM build. Uses the column modified_peptide_sequence
              of the table modified_peptide_instance. Residue masses follow the TPP notation, e.g. AAS[167]K.
"""
import argparse
import collections
import gzip
import io
import re
import sys
import zipfile

import pandas as pd

L_AA = "ACDEFGHIKLMNPQRSTVWY"
MONO = dict(G=57.02146, A=71.03711, S=87.03203, P=97.05276, V=99.06841, T=101.04768, C=103.00919, L=113.08406,
            I=113.08406, N=114.04293, D=115.02694, Q=128.05858, K=128.09496, E=129.04259, M=131.04049, H=137.05891,
            F=147.06841, R=156.10111, Y=163.06333, W=186.07931)


def aa(core):
    """Side-chain-modified L residue written as an inline monomer: N on the left, C(=O) on the right."""
    return f"[*N[C@@H]({core})C(*)=O]"


# (build, residue, mass shift) -> inline monomer. Dimethyl-lysine is left out: it is one of the 79 held-out monomers.
# Dimethyl-arginine is left out too: the mass does not say whether it is the symmetric or the asymmetric form.
PTM = {
    ("phospho", "S", 79.966): aa("COP(=O)(O)O"),
    ("phospho", "T", 79.966): "[*N[C@@H]([C@@H](C)OP(=O)(O)O)C(*)=O]",
    ("phospho", "Y", 79.966): aa("Cc1ccc(OP(=O)(O)O)cc1"),
    ("acetyl", "K", 42.011): aa("CCCCNC(C)=O"),
    ("methyl", "K", 14.016): aa("CCCCNC"),
    ("methyl", "K", 42.047): aa("CCCC[N+](C)(C)C"),
    ("methyl", "R", 14.016): aa("CCCNC(=N)NC"),
    ("ubiquitin", "K", 114.043): aa("CCCCNC(=O)CNC(=O)CN"),
}
# made in the lab or by the instrument, not by the cell: put the plain residue back
ARTEFACT = {("C", 57.021), ("M", 15.995), ("C", 45.988), ("K", 229.163), ("K", 304.207), ("K", 144.102),
            ("K", 8.014), ("R", 10.008), ("K", 6.020), ("R", 6.020), ("Y", 144.102)}
TOKEN = re.compile(r"(?P<n>n\[(?P<nm>[\d.]+)\])|(?P<r>[A-Z])(?:\[(?P<m>[\d.]+)\])?|(?P<c>c\[[\d.]+\])")


def ptm_to_helm(seq, build):
    """-> (HELM or None, reason). Integer masses are matched within 0.6, masses with decimals within 0.01."""
    out, changed, end = [], False, 0
    for t in TOKEN.finditer(seq):
        if t.start() != end:
            return None, "unreadable"
        end = t.end()
        if t["c"]:
            return None, "C-terminal label"
        if t["n"]:
            shift = float(t["nm"]) - 1.008
            if abs(shift - 42.011) > 0.6:              # acetyl start is natural; anything else is a label
                if min(abs(shift - x) for x in (229.163, 304.207, 144.102)) > 0.6:
                    return None, f"n[{t['nm']}]"
                continue
            out.append("[*C(C)=O |$_R2;;;$|]")
            changed = True
            continue
        r, m = t["r"], t["m"]
        if r not in L_AA:
            return None, "non-standard letter"
        if m is None:
            out.append(r)
            continue
        shift, tol = float(m) - MONO[r], 0.01 if "." in m else 0.6
        hit = [v for (b, x, d), v in PTM.items() if b == build and x == r and abs(d - shift) <= tol]
        if len(hit) == 1:
            out.append(hit[0])
            changed = True
        elif not hit and any(x == r and abs(d - shift) <= tol for x, d in ARTEFACT):
            out.append(r)
        else:
            return None, f"{r}[{m}]" + (" (ambiguous)" if hit else "")
    if end != len(seq):
        return None, "unreadable"
    if not changed:
        return None, "no natural modification left"
    return "PEPTIDE1{" + ".".join(out) + "}$$$$", "ok"


def open_text(path, member=None):
    if path.endswith(".zip"):
        z = zipfile.ZipFile(path)
        names = [n for n in z.namelist() if member in n]
        if len(names) != 1:
            sys.exit(f"expected one file with {member!r} in its name, found {names}; all: {z.namelist()}")
        return io.TextIOWrapper(z.open(names[0]), "utf-8", errors="replace")
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.endswith(".gz") \
        else open(path, encoding="utf-8", errors="replace")


def pubchem(a):
    seen, out = collections.Counter(), []
    for line in open_text(a.inp):
        h = next((x.strip().strip('"') for x in line.rstrip("\n").split("\t") if re.match(r'"?PEPTIDE\d+\{', x.strip())), None)
        if h is None:
            seen["no peptide HELM"] += 1
            continue
        if re.search(r"(?:^|\|)(?!PEPTIDE)\w+\d+\{", h):
            seen["mixed polymer"] += 1
        else:
            seen["kept"] += 1
            out.append(h)
    return out, seen


def peptideatlas(a):
    f = open_text(a.inp, "modified_peptide_instance")
    head = f.readline().rstrip("\n").split("\t")
    if "modified_peptide_sequence" not in head:
        sys.exit(f"no column modified_peptide_sequence; first line is {head}")
    k = head.index("modified_peptide_sequence")
    seen, out = collections.Counter(), set()
    for line in f:
        x = line.rstrip("\n").split("\t")
        if len(x) <= k:
            seen["short line"] += 1
            continue
        h, why = ptm_to_helm(x[k].strip().strip('"'), a.ptm)
        seen[why] += 1
        if h:
            out.add(h)
    return sorted(out), seen


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", choices=["pubchem", "peptideatlas"])
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--ptm", choices=sorted({k[0] for k in PTM}))
    p.add_argument("--max-n", type=int, default=0, help="random subset (seed 0); 0 = all")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.source == "peptideatlas" and not a.ptm:
        p.error("--ptm is required for peptideatlas")
    out, seen = (pubchem if a.source == "pubchem" else peptideatlas)(a)
    d = pd.DataFrame({"src": a.source if a.source == "pubchem" else f"peptideatlas_{a.ptm}", "helm": out}).drop_duplicates("helm")
    n = len(d)
    if a.max_n and n > a.max_n:
        d = d.sample(a.max_n, random_state=0)
    d.to_csv(a.out, index=False)
    print("lines read:", sum(seen.values()))
    for k, v in seen.most_common(40):
        print(f"  {v:>10,}  {k}")
    print("distinct HELM:", n, "| written:", len(d))


if __name__ == "__main__":
    main()
