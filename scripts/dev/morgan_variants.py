"""which Morgan fingerprint gives the plan's E3 reference value of 0.450?"""
import sys
sys.path.insert(0, "code")
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator as G
import diag_eval as E
d, cols, _ = E.splits()
mols = [Chem.MolFromSmiles(s) for s in d.SMILES]
def one(v):
    r, n, chi, count = v
    g = G.GetMorganGenerator(radius=r, fpSize=n, includeChirality=chi)
    X = np.stack([(g.GetCountFingerprintAsNumPy if count else g.GetFingerprintAsNumPy)(m) for m in mols]).astype(np.float32)
    return v, E.forest(X, d, cols, 3)["r2_mean"]
if __name__ == "__main__":
    V = [(2, 2048, True, True), (2, 2048, False, True), (3, 2048, True, True), (3, 2048, False, True), (3, 2048, True, False), (2, 1024, True, True)]
    with ProcessPoolExecutor(6) as ex:
        for v, r in ex.map(one, V):
            print("radius %d, %d bits, chirality %s, counts %s:" % v, round(r, 3), flush=True)
