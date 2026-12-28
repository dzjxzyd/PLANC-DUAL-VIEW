"""Do the PubChem peptides in the training corpus decode to PubChem's own structures? 300 random ones, compared through the public PUG REST service."""
import collections, csv, gzip, io, sys, time, urllib.request
sys.path.insert(0, "code")
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
import make_corpus as C
RDLogger.DisableLog("rdApp.*")
d = pd.read_csv("data/corpus_all/modified_pretrain.csv"); d = d[d.src == "pubchem"].sample(300, random_state=1)
want, cid = set(d.helm), {}
for l in gzip.open("data/pubchem/CID-Biologics.tsv.gz", "rt", errors="replace"):
    x = l.rstrip("\n").split("\t")
    if x[1] == "5" and x[2] in want: cid.setdefault(x[2], x[0])
ids, truth = [cid[h] for h in d.helm], {}
for i in range(0, 300, 100):
    r = urllib.request.Request("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/SMILES,MolecularFormula/CSV", data=("cid=" + ",".join(ids[i:i + 100])).encode(), headers={"User-Agent": "python-urllib"})
    for q in csv.DictReader(io.StringIO(urllib.request.urlopen(r, timeout=40).read().decode())): truth[q["CID"]] = q
    time.sleep(0.4)
n, bad = collections.Counter(), []
for h, s, c in zip(d.helm, d.smiles, ids):
    t = truth[c]["SMILES"]; a, b = Chem.MolFromSmiles(s), Chem.MolFromSmiles(t)
    flat = lambda m: Chem.MolToSmiles(m, isomericSmiles=False)
    k = "identical" if Chem.MolToSmiles(a) == Chem.MolToSmiles(b) else "same up to charge / tautomer" if C.key(s) == C.key(t) else "same atoms and bonds, stereo differs" if flat(a) == flat(b) else "same formula, other structure" if CalcMolFormula(a) == CalcMolFormula(b) else "different formula"
    n[k] += 1
    if k not in ("identical", "same up to charge / tautomer"): bad.append((k, c, h[:170], s[:120], t[:120]))
print(dict(n))
for b in bad[:9]: print(*b, sep="\n    ")
