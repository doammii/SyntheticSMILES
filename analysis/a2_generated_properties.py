#!/usr/bin/env python3
"""Table A2: properties of the generated molecules.

For each assay, reads the generated pool after filtering and reports the number of
distinct parent molecules and Murcko scaffolds, the mean Tanimoto similarity to the
parent whose label the molecule inherits, the share of generated scaffolds that also
occur among the parent scaffolds, and mean MW, cLogP, QED, synthetic accessibility
and net-charge share.

No model is trained and no split is used: the pool is characterized as generated.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, DataStructs, Descriptors, QED, RDConfig
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

sys.path.append(os.path.join(RDConfig.RDContribDir, "SA_Score"))
import sascorer  # noqa: E402  (RDKit ships this as a contrib script)

RDLogger.DisableLog("rdApp.*")

POOLS = [
    ("SR-ARE", "SR-ARE_alert.csv"),
    ("SR-MMP", "SR-MMP_alert.csv"),
    ("SR-p53", "SR-p53_alert.csv"),
    ("SR-HSE", "SR-HSE_alert.csv"),
    ("NR-PPAR-gamma", "NR-PPAR-gamma_alert.csv"),
    ("NR-AR", "NR-AR_whole.csv"),
]

FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def murcko(mol):
    """Murcko scaffold SMILES with stereochemistry kept.

    MurckoScaffold.MurckoScaffoldSmiles() drops stereochemistry and merges
    scaffolds that differ only in it, which lowers the count by a few per cent.
    The published table keeps it.

    An acyclic molecule has no Murcko scaffold and gives the empty string. Those
    are excluded from the scaffold sets below, so "scaffolds" counts real ring
    systems. Three of the six pools are largely acyclic, so this matters.
    """
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))


def characterize(assay, path):
    df = pd.read_csv(path)
    for col in ("SMILES", "parent"):
        if col not in df.columns:
            raise SystemExit(f"{path}: missing column '{col}'")

    # Parents are counted over every row that carries a parseable parent, including
    # the rare row whose own SMILES cell is empty: that row is still in the pool.
    all_parents = set()
    for parent in df["parent"]:
        if isinstance(parent, str):
            p = Chem.MolFromSmiles(parent)
            if p is not None:
                all_parents.add(Chem.MolToSmiles(p))

    mols, parents, dropped = [], [], 0
    for smiles, parent in zip(df["SMILES"], df["parent"]):
        # a pool can carry an empty cell, which pandas reads as a float
        if not isinstance(smiles, str) or not isinstance(parent, str):
            dropped += 1
            continue
        m = Chem.MolFromSmiles(smiles)
        # Parse the parent exactly as stored. Some parents use colon aromatic
        # notation; removing the colons would turn aromatic rings into saturated
        # ones and roughly halve the similarity to the parent.
        p = Chem.MolFromSmiles(parent)
        if m is None or p is None:
            dropped += 1
            continue
        mols.append(m)
        parents.append(p)
    if not mols:
        raise SystemExit(f"{path}: nothing parsed")

    unique_gen = {murcko(m) for m in mols} - {""}
    parent_scaffolds = {murcko(p) for p in parents} - {""}

    tc = [
        DataStructs.TanimotoSimilarity(FPGEN.GetFingerprint(m), FPGEN.GetFingerprint(p))
        for m, p in zip(mols, parents)
    ]
    charged = sum(1 for m in mols if Chem.GetFormalCharge(m) != 0)

    return {
        "assay": assay,
        "molecules": len(mols),
        "parents": len(all_parents),
        "scaffolds": len(unique_gen),
        "tc_parent": round(float(np.mean(tc)), 3),
        "scaffold_overlap_pct": round(100 * len(unique_gen & parent_scaffolds) / len(unique_gen), 1),
        "MW": round(float(np.mean([Descriptors.MolWt(m) for m in mols])), 1),
        "cLogP": round(float(np.mean([Crippen.MolLogP(m) for m in mols])), 2),
        "QED": round(float(np.mean([QED.qed(m) for m in mols])), 2),
        "SA": round(float(np.mean([sascorer.calculateScore(m) for m in mols])), 2),
        "charged_pct": round(100 * charged / len(mols), 1),
        "unparsed": dropped,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", required=True, help="directory holding the pool CSV files")
    ap.add_argument("--out", default="tableA2.csv")
    args = ap.parse_args()

    rows = []
    for assay, name in POOLS:
        path = os.path.join(args.generated, name)
        if not os.path.exists(path):
            print(f"  skipping {assay}: {name} not found")
            continue
        print(f"  {assay} ...", flush=True)
        rows.append(characterize(assay, path))

    out = pd.DataFrame(rows)
    print()
    print(out.to_string(index=False))
    out.to_csv(args.out, index=False)
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
