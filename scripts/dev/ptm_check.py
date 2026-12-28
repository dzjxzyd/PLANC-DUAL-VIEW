"""the plan's PTM structures: CIP label of every stereocentre against the unmodified L residue, formula difference against the PTM's mass shift"""
import sys
sys.path.insert(0, "code")
from rdkit import Chem
from rdkit.Chem import Descriptors
import extra_sources as E
L = dict(S="N[C@@H](CO)C(=O)O", T="C[C@@H](O)[C@H](N)C(=O)O", Y="N[C@@H](Cc1ccc(O)cc1)C(=O)O", K="NCCCC[C@H](N)C(=O)O", R="N[C@@H](CCCNC(=N)N)C(=O)O")
for (b, r, d), v in E.PTM.items():
    s = v[1:-1].replace("*N", "N", 1).replace("C(*)=O", "C(=O)O"); m, p = Chem.MolFromSmiles(s), Chem.MolFromSmiles(L[r])
    cip = lambda x: sorted(c for _, c in Chem.FindMolChiralCenters(x, useLegacyImplementation=False)); shift = Descriptors.ExactMolWt(m) - Descriptors.ExactMolWt(p)
    print(b, r, "stereo", cip(m), "L residue", cip(p), "| mass shift", round(shift, 3), "expected", d, "OK" if cip(m) == cip(p) and abs(shift - d) < 0.02 else "CHECK")
