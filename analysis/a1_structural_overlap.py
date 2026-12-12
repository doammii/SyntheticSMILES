#!/usr/bin/env python3
"""Table A1: structural overlap.

Left block  original molecules: how close a test molecule is to the training set
            under the random split (mean nearest-neighbour Tanimoto, share above
            0.7 and 0.9, share sharing a Murcko scaffold), averaged over the seeds.
Right block generated molecules against the leak-free test set of seed 0, from a
            sample of the pool.
Last column the share of each generated pool that is usable in a given seed, that
            is, whose parent falls in the training partition.

No model is trained. The splits are rebuilt from the Tox21 file with the same
procedure the classification pipeline used (see tox21_common.py).
"""

import argparse
import os

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from tox21_common import ASSAYS, SEEDS, load_assay, split

RDLogger.DisableLog("rdApp.*")

FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

POOL_FILES = {
    "SR-ARE": "SR-ARE_alert.csv",
    "SR-MMP": "SR-MMP_alert.csv",
    "SR-p53": "SR-p53_alert.csv",
    "SR-HSE": "SR-HSE_alert.csv",
    "NR-PPAR-gamma": "NR-PPAR-gamma_alert.csv",
    "NR-AR": "NR-AR_whole.csv",
}


def fingerprints(smiles_list):
    fps, kept = [], []
    for smiles in smiles_list:
        if not isinstance(smiles, str):
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        fps.append(FPGEN.GetFingerprint(mol))
        kept.append(smiles)
    return fps, kept


def murcko(mol):
    """Murcko scaffold SMILES with stereochemistry kept; see a2_generated_properties."""
    return Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))


def scaffolds(smiles_list):
    out = set()
    for smiles in smiles_list:
        if not isinstance(smiles, str):
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            scaffold = murcko(mol)
            if scaffold:          # acyclic molecules give the empty string
                out.add(scaffold)
    return out


def nearest_neighbour(query_fps, reference_fps):
    """Best Tanimoto from each query to the reference set."""
    return np.array([max(DataStructs.BulkTanimotoSimilarity(q, reference_fps))
                     for q in query_fps])


def train_test_block(df):
    """Averaged over the seeds: mean NN Tc, share > 0.7, > 0.9, shared scaffold."""
    nn_mean, above_07, above_09, shared = [], [], [], []
    for seed in SEEDS:
        train, _val, test = split(df, seed)
        train_fps, train_smiles = fingerprints(train["canonical_smiles"])
        test_fps, test_smiles = fingerprints(test["canonical_smiles"])
        nn = nearest_neighbour(test_fps, train_fps)
        nn_mean.append(nn.mean())
        above_07.append(100 * (nn > 0.7).mean())
        above_09.append(100 * (nn > 0.9).mean())

        train_scaffolds = scaffolds(train_smiles)
        hit = sum(
            1 for s in test_smiles
            if murcko(Chem.MolFromSmiles(s)) in train_scaffolds
        )
        shared.append(100 * hit / len(test_smiles))
    return (float(np.mean(nn_mean)), float(np.mean(above_07)),
            float(np.mean(above_09)), float(np.mean(shared)))


def generated_block(pool_path, df, sample, rng_seed):
    """Generated vs the leak-free test set of seed 0, plus the usable share per seed."""
    pool = pd.read_csv(pool_path)
    train0, _val0, test0 = split(df, 0)
    test_fps, _ = fingerprints(test0["canonical_smiles"])

    rng = np.random.default_rng(rng_seed)
    take = pool if len(pool) <= sample else pool.iloc[rng.choice(len(pool), sample, replace=False)]
    gen_fps, _ = fingerprints(take["SMILES"])
    nn = nearest_neighbour(gen_fps, test_fps)

    # usable: the parent's canonical SMILES falls in the training partition
    parents = []
    for p in pool["parent"]:
        if not isinstance(p, str):
            parents.append(None)
            continue
        mol = Chem.MolFromSmiles(p)
        parents.append(Chem.MolToSmiles(mol) if mol is not None else None)
    parents = pd.Series(parents)

    usable = []
    for seed in SEEDS:
        train, _v, _t = split(df, seed)
        in_train = set(train["canonical_smiles"])
        usable.append(100 * parents.isin(in_train).mean())

    return float(nn.mean()), 100 * float((nn > 0.7).mean()), float(np.mean(usable))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tox21", required=True, help="MoleculeNet Tox21 CSV")
    ap.add_argument("--generated", required=True, help="directory holding the pool CSV files")
    ap.add_argument("--out", default="tableA1.csv")
    ap.add_argument("--sample", type=int, default=3000,
                    help="generated molecules sampled per pool for the right block")
    ap.add_argument("--seed", type=int, default=0, help="seed for that sampling")
    args = ap.parse_args()

    rows = []
    for assay in ASSAYS:
        print(f"  {assay} ...", flush=True)
        df = load_assay(args.tox21, assay)
        nn, a07, a09, shared = train_test_block(df)
        row = {
            "assay": assay,
            "train_test_NN_Tc": round(nn, 3),
            "train_test_gt_0.7_pct": round(a07, 1),
            "train_test_gt_0.9_pct": round(a09, 1),
            "train_test_shared_scaffold_pct": round(shared, 1),
        }
        pool_path = os.path.join(args.generated, POOL_FILES[assay])
        if os.path.exists(pool_path):
            g_nn, g_07, usable = generated_block(pool_path, df, args.sample, args.seed)
            row.update({
                "generated_test_NN_Tc": round(g_nn, 3),
                "generated_test_gt_0.7_pct": round(g_07, 1),
                "usable_pct": round(usable, 1),
            })
        rows.append(row)

    out = pd.DataFrame(rows)
    print()
    print(out.to_string(index=False))
    out.to_csv(args.out, index=False)
    print(f"\nwritten: {args.out}")


if __name__ == "__main__":
    main()
