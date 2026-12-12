#!/usr/bin/env python3
"""Tables A3 and A4: paired analysis of the stored classification results.

Table A3  contaminated minus leak-free, within each augmentation condition.
Table A4  generative minus each control, within the leak-free protocol.

Reads only <results-root>/<ASSAY>_<protocol>_<condition>/results_raw.csv.
No model is trained.
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy import stats

ASSAYS = ["SR-ARE", "SR-MMP", "SR-p53", "SR-HSE", "NR-PPAR-gamma", "NR-AR"]
CONDITIONS = {
    "baseline": "No augmentation",
    "dup": "Duplication",
    "randsmi": "Randomized SMILES",
    "llamol": "Generative (LLaMol)",
}
# metric column, label in the table, threshold mode to read it from
METRICS = [
    ("auprc", "AUPRC", "at_0.5"),
    ("auroc", "AUROC", "at_0.5"),
    ("mcc", "MCC (0.5)", "at_0.5"),
    ("mcc", "MCC (opt.)", "at_valid_threshold"),
]


def load_results(root):
    paths = sorted(glob.glob(os.path.join(root, "*", "results_raw.csv")))
    if not paths:
        raise SystemExit(f"no results_raw.csv under {root}")
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    need = {"assay", "protocol", "seed", "condition", "mode", "auprc", "auroc", "mcc"}
    missing = need - set(df.columns)
    if missing:
        raise SystemExit(f"missing columns in results_raw.csv: {sorted(missing)}")
    return df


def vector(df, condition, protocol, metric, mode, seeds):
    """One value per (assay, seed), always in the same order, so two vectors pair up."""
    sel = df[(df.condition == condition) & (df.protocol == protocol) & (df["mode"] == mode)]
    out = []
    for assay in ASSAYS:
        for seed in seeds:
            row = sel[(sel.assay == assay) & (sel.seed == seed)]
            if len(row) != 1:
                raise SystemExit(
                    f"expected exactly one row for {condition}/{protocol}/{assay}/seed {seed}"
                    f"/{mode}, found {len(row)}"
                )
            out.append(row[metric].iloc[0])
    return np.asarray(out, dtype=float)


def bootstrap_ci(diff, n_resamples, seed, alpha=0.05):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    return np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])


def hedges_g_paired(diff):
    """Mean paired difference over the SD of the differences, with Hedges' correction.

    J = 1 - 3 / (4 * df - 1) with df = n - 1, as in Hedges (1981) for a one-sample
    (here paired) design.
    """
    n = len(diff)
    j = 1.0 - 3.0 / (4.0 * (n - 1) - 1.0)
    return diff.mean() / diff.std(ddof=1) * j


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.4f}"


def table_a3(df, seeds, n_boot, seed):
    rows = []
    for condition, label in CONDITIONS.items():
        row = {"condition": label}
        for metric in ("auprc", "auroc"):
            diff = (vector(df, condition, "contaminated", metric, "at_0.5", seeds)
                    - vector(df, condition, "clean", metric, "at_0.5", seeds))
            lo, hi = bootstrap_ci(diff, n_boot, seed)
            up = metric.upper()
            row[f"delta_{up}"] = round(diff.mean(), 3)
            row[f"ci_{up}"] = f"{lo:+.3f} to {hi:+.3f}"
            row[f"positive_{up}"] = f"{int((diff > 0).sum())} of {len(diff)}"
        rows.append(row)
    return pd.DataFrame(rows)


def table_a4(df, seeds, n_boot, seed):
    rows = []
    for control in ("baseline", "dup", "randsmi"):
        for metric, label, mode in METRICS:
            diff = (vector(df, "llamol", "clean", metric, mode, seeds)
                    - vector(df, control, "clean", metric, mode, seeds))
            lo, hi = bootstrap_ci(diff, n_boot, seed)
            rows.append({
                "control": CONDITIONS[control],
                "metric": label,
                "delta": round(diff.mean(), 3),
                "ci": f"{lo:+.3f} to {hi:+.3f}",
                "g": round(hedges_g_paired(diff), 2),
                "p": fmt_p(stats.wilcoxon(diff, alternative="two-sided").pvalue),
                "n": len(diff),
            })
    return pd.DataFrame(rows)


def per_assay_a4(df, seeds, n_boot, seed):
    """The same contrasts within each assay (n = 5). Not printed in the paper;
    Section 3.4 refers to these intervals as wide."""
    rows = []
    for assay in ASSAYS:
        for control in ("baseline", "dup", "randsmi"):
            for metric, label, mode in METRICS:
                a = vector(df, "llamol", "clean", metric, mode, seeds)
                b = vector(df, control, "clean", metric, mode, seeds)
                k = ASSAYS.index(assay) * len(seeds)
                diff = a[k:k + len(seeds)] - b[k:k + len(seeds)]
                lo, hi = bootstrap_ci(diff, n_boot, seed)
                rows.append({
                    "assay": assay, "control": CONDITIONS[control], "metric": label,
                    "delta": round(diff.mean(), 3), "ci": f"{lo:+.3f} to {hi:+.3f}",
                    "p": fmt_p(stats.wilcoxon(diff, alternative="two-sided").pvalue),
                    "n": len(diff),
                })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True,
                    help="directory holding the <ASSAY>_<protocol>_<condition> folders")
    ap.add_argument("--out-prefix", default="table",
                    help="written as <prefix>A3.csv, <prefix>A4.csv, <prefix>A4_per_assay.csv")
    ap.add_argument("--n-bootstrap", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0, help="seed for the bootstrap resampling")
    args = ap.parse_args()

    df = load_results(args.results)
    seeds = sorted(df.seed.unique())
    have = set(df.condition.unique())
    if not set(CONDITIONS) <= have:
        raise SystemExit(f"missing conditions: {sorted(set(CONDITIONS) - have)}")
    print(f"{len(df)} rows, {len(seeds)} seeds, conditions {sorted(have)}\n")

    a3 = table_a3(df, seeds, args.n_bootstrap, args.seed)
    a4 = table_a4(df, seeds, args.n_bootstrap, args.seed)
    a4p = per_assay_a4(df, seeds, args.n_bootstrap, args.seed)

    print("Table A3 - contaminated minus leak-free, within condition")
    print(a3.to_string(index=False), "\n")
    print("Table A4 - generative minus control, leak-free protocol")
    print(a4.to_string(index=False), "\n")

    a3.to_csv(f"{args.out_prefix}A3.csv", index=False)
    a4.to_csv(f"{args.out_prefix}A4.csv", index=False)
    a4p.to_csv(f"{args.out_prefix}A4_per_assay.csv", index=False)
    print(f"written: {args.out_prefix}A3.csv, {args.out_prefix}A4.csv, "
          f"{args.out_prefix}A4_per_assay.csv")


if __name__ == "__main__":
    main()
