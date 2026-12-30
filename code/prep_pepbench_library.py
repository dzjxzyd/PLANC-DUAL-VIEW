"""PepBenchmark has no licence file, so its monomer library is not in this repository. This writes it in the format of the tokenizer from a clone of
ZGCI-AI4S-Pep/PepBenchmark (commit 2fdb732):

    python prep_pepbench_library.py third_party/PepBenchmark     -> code/pepbenchmark_monomer_library.csv (ignored by git)
"""
import csv
import os
import sys

from rdkit import Chem

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    sdf = f"{sys.argv[1]}/src/pepbenchmark/parser/monomers_merged.sdf"
    out = sys.argv[2] if len(sys.argv) > 2 else f"{HERE}/pepbenchmark_monomer_library.csv"
    seen, rows = set(), []
    for m in Chem.SDMolSupplier(sdf):
        s = m.GetProp("m_abbr").strip()
        if s in seen:
            continue
        seen.add(s)
        for a in m.GetAtoms():
            if a.GetAtomicNum() == 0:
                a.SetProp("atomLabel", f"_R{a.GetIsotope() or a.GetAtomMapNum()}")
                a.SetIsotope(0), a.SetAtomMapNum(0), a.ClearProp("dummyLabel")
        rows.append([s, m.GetProp("m_name").strip(), Chem.MolToCXSmiles(m, Chem.SmilesWriteParams(), Chem.CXSmilesFields.CX_ATOM_LABELS), "", "PepBenchmark monomers_merged.sdf @2fdb732"])
    with open(out, "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([["symbol", "name", "smiles", "alt_symbols", "source"]] + rows)
    print(len(rows), "monomers ->", out)


if __name__ == "__main__":
    main()
