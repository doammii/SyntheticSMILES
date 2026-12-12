#!/usr/bin/env python3
"""Table A5: structural alerts re-derived inside each training split.

The alerts used to condition generation were selected with Fisher's exact test on
the labels of the whole dataset, before the split. That preparation step is not
leak-free. This script repeats the selection inside each seed's training partition
and compares the two sets.

Columns
  Full data        alerts selected from all labels
  Training only    mean +- SD of the number selected per seed from training labels
  Jaccard          mean Jaccard index between the training-only set and the full set
  New              alerts selected by the training-only procedure but not by the
                   full-data analysis, summed over the seeds
  OR > 1 retained  assay-seed-alert cases in which a full-data alert still met the
                   minimum count in the training split and kept an odds ratio above 1

No model is trained and no molecule is regenerated.
"""

import argparse

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import FilterCatalog
from scipy.stats import fisher_exact
from statsmodels.stats.multitest import multipletests

from tox21_common import ASSAYS, SEEDS, load_assay, split

RDLogger.DisableLog("rdApp.*")

Q_THRESHOLD = 0.05
MIN_COUNT = 5          # an alert must appear in at least this many actives to be tested


def build_catalog():
    params = FilterCatalog.FilterCatalogParams()
    for name in ("BRENK", "NIH", "PAINS"):
        params.AddCatalog(getattr(FilterCatalog.FilterCatalogParams.FilterCatalogs, name))
    return FilterCatalog.FilterCatalog(params)


def alert_matrix(smiles_list, catalog):
    """For each molecule, the set of alert names it carries."""
    out = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None:
            out.append(set())
            continue
        out.append({m.GetDescription() for m in catalog.GetMatches(mol)})
    return out


def select_alerts(hits, labels, min_count=MIN_COUNT, q=Q_THRESHOLD):
    """Alerts enriched among the actives: odds ratio > 1 and BH-adjusted q < 0.05.

    Returns (selected set, {alert: odds ratio} for every alert that was tested).
    """
    labels = np.asarray(labels)
    names = sorted({a for s in hits for a in s})
    tested, pvals, odds = [], [], {}
    for name in names:
        carries = np.array([name in s for s in hits])
        a = int(((labels == 1) & carries).sum())    # active, carries
        if a < min_count:
            continue
        b = int(((labels == 1) & ~carries).sum())   # active, does not
        c = int(((labels == 0) & carries).sum())    # inactive, carries
        d = int(((labels == 0) & ~carries).sum())   # inactive, does not
        ratio, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        tested.append(name)
        pvals.append(p)
        odds[name] = ratio
    if not tested:
        return set(), {}
    _rej, qvals, _a, _b = multipletests(pvals, method="fdr_bh")
    selected = {n for n, qv in zip(tested, qvals) if qv < q and odds[n] > 1}
    return selected, odds


def jaccard(a, b):
    if not a and not b:
        return float("nan")
    return len(a & b) / len(a | b)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tox21", required=True, help="MoleculeNet Tox21 CSV")
    ap.add_argument("--out", default="tableA5.csv")
    args = ap.parse_args()

    catalog = build_catalog()
    rows, retained_detail = [], []

    for assay in ASSAYS:
        print(f"  {assay} ...", flush=True)
        df = load_assay(args.tox21, assay)
        hits_all = alert_matrix(df["canonical_smiles"], catalog)
        full_set, _full_odds = select_alerts(hits_all, df["label"])

        counts, jaccards, new_total = [], [], 0
        retained_hit = retained_possible = 0
        retained_odds = []

        index = {s: i for i, s in enumerate(df["canonical_smiles"])}
        for seed in SEEDS:
            train, _val, _test = split(df, seed)
            pos = [index[s] for s in train["canonical_smiles"]]
            hits_train = [hits_all[i] for i in pos]
            train_set, train_odds = select_alerts(hits_train, train["label"].to_numpy())

            counts.append(len(train_set))
            jaccards.append(jaccard(train_set, full_set))
            new_total += len(train_set - full_set)

            # of the published alerts, which still met the minimum count here and
            # kept an odds ratio above one
            for name in full_set:
                if name in train_odds:
                    retained_possible += 1
                    if train_odds[name] > 1:
                        retained_hit += 1
                        retained_odds.append(train_odds[name])

        rows.append({
            "assay": assay,
            "full_data": len(full_set),
            "training_only_mean": round(float(np.mean(counts)), 1),
            "training_only_sd": round(float(np.std(counts, ddof=1)) if len(counts) > 1 else 0.0, 1),
            "jaccard": round(float(np.nanmean(jaccards)), 2) if full_set else None,
            "new": new_total,
            "or_gt1_retained": f"{retained_hit} of {retained_possible}" if retained_possible else "-",
            "median_or_retained": round(float(np.median(retained_odds)), 1) if retained_odds else None,
        })

    out = pd.DataFrame(rows)
    print()
    print(out.to_string(index=False))
    out.to_csv(args.out, index=False)
    print(f"\nwritten: {args.out}")
    total_hit = sum(int(r["or_gt1_retained"].split()[0]) for r in rows if r["or_gt1_retained"] != "-")
    total_pos = sum(int(r["or_gt1_retained"].split()[-1]) for r in rows if r["or_gt1_retained"] != "-")
    print(f"odds ratio above one in {total_hit} of {total_pos} assay-seed-alert cases; "
          f"{out['new'].sum()} new alert(s) over all re-derivations")


if __name__ == "__main__":
    main()
