#!/usr/bin/env python3
"""Loading, cleaning and splitting shared by a1_structural_overlap and
a5_alert_rederivation.

The cleaning and the split reproduce Section 2.1 of the paper: canonicalize with
RDKit, drop molecules that fail to parse, drop molecules whose canonical SMILES
carries conflicting labels, keep one copy of each duplicate, then split 64:16:20
stratified on the label with the seed as random_state.
"""

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from sklearn.model_selection import train_test_split

RDLogger.DisableLog("rdApp.*")

# assay name in this study -> column name in the MoleculeNet Tox21 file
ASSAY_COLUMNS = {
    "SR-ARE": "SR-ARE",
    "SR-MMP": "SR-MMP",
    "SR-p53": "SR-p53",
    "SR-HSE": "SR-HSE",
    "NR-PPAR-gamma": "NR-PPAR-gamma",
    "NR-AR": "NR-AR",
}
ASSAYS = list(ASSAY_COLUMNS)
SEEDS = [0, 1, 2, 3, 4]
SMILES_COLUMN = "smiles"


def load_assay(tox21_csv, assay):
    """Return a frame with canonical_smiles and label for one assay, cleaned."""
    column = ASSAY_COLUMNS[assay]
    raw = pd.read_csv(tox21_csv)
    if SMILES_COLUMN not in raw.columns:
        raise SystemExit(f"{tox21_csv}: no '{SMILES_COLUMN}' column; columns are {list(raw.columns)}")
    if column not in raw.columns:
        raise SystemExit(f"{tox21_csv}: no '{column}' column")

    df = raw[[SMILES_COLUMN, column]].dropna(subset=[column]).copy()
    df.columns = ["smiles", "label"]
    df["label"] = df["label"].astype(int)

    canonical = []
    for smiles in df["smiles"]:
        mol = Chem.MolFromSmiles(smiles)
        canonical.append(Chem.MolToSmiles(mol) if mol is not None else None)
    df["canonical_smiles"] = canonical
    df = df.dropna(subset=["canonical_smiles"])

    # conflicting labels for the same structure: drop every copy
    conflicting = df.groupby("canonical_smiles")["label"].nunique()
    df = df[~df["canonical_smiles"].isin(conflicting[conflicting > 1].index)]

    df = df.drop_duplicates(subset="canonical_smiles").reset_index(drop=True)
    return df[["canonical_smiles", "label"]]


def split(df, seed):
    """64:16:20 stratified train/validation/test, as in Section 2.1."""
    train_val, test = train_test_split(
        df, test_size=0.20, stratify=df["label"], random_state=seed
    )
    train, val = train_test_split(
        train_val, test_size=0.20, stratify=train_val["label"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)
