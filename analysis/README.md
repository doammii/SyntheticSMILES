# Appendix A analyses

Scripts that reproduce Tables A1–A5 of

> Lee, Y.O. and Kim, D.Y. *Revisiting Generative Data Augmentation for Imbalanced
> Molecular Toxicity Prediction under Leak-Free Evaluation.* Molecules (2026).

None of them trains a model. They read the stored outputs of the 240 classification
runs and the generated molecule pools, and recompute the appendix tables from those.
On a laptop the whole set takes a few minutes, except `a2_generated_properties.py`,
which is a few minutes on its own because it fingerprints every generated molecule.

`aggregate.py` in this folder is not part of this set: it summarizes `results/raw/`
across seeds and belongs to the main experimental pipeline.

## Expected inputs

All paths are relative to the repository root, and every input is already in the
repository.

```
results/raw/
  <ASSAY>_<protocol>/results_raw.csv            # 12 directories, 30 rows each
  <ASSAY>_<protocol>_llamol/results_raw.csv     # 12 directories, 10 rows each
generated/
  SR-ARE_alert.csv  SR-MMP_alert.csv  SR-p53_alert.csv
  SR-HSE_alert.csv  NR-PPAR-gamma_alert.csv  NR-AR_whole.csv
data/tox21_original.csv                         # MoleculeNet Tox21 file
```

`<protocol>` is `clean` (leak-free) or `contaminated`. The directory name carries the
assay and the protocol only; the augmentation condition lives in the `condition`
column, which is `baseline`, `dup`, `randsmi` or `llamol`. The three non-generative
conditions share one directory per assay and protocol and the generative condition has
its own, which is why there are 24 directories holding 480 rows rather than one
directory per condition. `a3_a4_paired_statistics.py` reads every
`<results-root>/*/results_raw.csv` and groups by the columns, so the directory names
themselves do not matter.

`results_raw.csv` has one row per seed and threshold mode, with the columns

```
assay, protocol, seed, condition, mode, threshold, added_rows_in_test,
tn, fp, fn, tp, sensitivity, specificity, balanced_accuracy, mcc, auroc, auprc
```

`mode` is `at_0.5` or `at_valid_threshold`. AUROC and AUPRC do not depend on the
threshold, so they repeat across the two modes; the scripts read them from the
`at_0.5` rows.

Each generated pool has the columns `SMILES, label, parent, context, context_kind,
cond_logp, cond_sascore, cond_mol_weight`. `parent` is the SMILES of the active
molecule whose label the generated molecule inherits, written as the generation
stage wrote it.

## Running

From the repository root:

```bash
python analysis/a1_structural_overlap.py   --tox21 data/tox21_original.csv --generated generated/ --out tableA1.csv
python analysis/a2_generated_properties.py --generated generated/                                 --out tableA2.csv
python analysis/a3_a4_paired_statistics.py --results results/raw/                                 --out-prefix table
python analysis/a5_alert_rederivation.py   --tox21 data/tox21_original.csv                        --out tableA5.csv
```

`a1_structural_overlap.py` and `a5_alert_rederivation.py` import `tox21_common.py` as
a sibling module, so the five files must stay together in this directory.

## Requirements

```
python >= 3.10
rdkit >= 2023.03
pandas, numpy, scipy, scikit-learn, statsmodels
```

These are covered by the repository's `requirements.txt`. `statsmodels` is used only by
`a5_alert_rederivation.py`, for the Benjamini–Hochberg correction. `sascorer`, used by
`a2_generated_properties.py`, ships with RDKit as a contrib script and needs no
separate install.

## Notes on reproducibility

* **Bootstrap.** The confidence intervals in Tables A3 and A4 come from 20,000
  resamples of the paired differences. `--seed` fixes the resampling (default 0).
  Interval endpoints move by about 0.001 between seeds; the published values were
  produced with a different draw, so expect agreement to that precision and not to
  the last digit.
* **Splits.** `a1` and `a5` rebuild the per-seed splits with
  `sklearn.model_selection.train_test_split`, stratified, 64:16:20, `random_state`
  equal to the seed. This is the splitter the classification pipeline used. If you
  change the splitter, these two tables change and the others do not.
* **Parent SMILES.** `a2` parses the `parent` column exactly as stored. Some parents
  use colon aromatic notation (`OC1:C(Cl):C(Cl):C:1Cl`). Stripping the colons before
  parsing turns an aromatic ring into a saturated one and lowers the parent
  similarity by about a factor of two. Do not pre-clean that column.
* **Murcko scaffolds.** Two details decide the scaffold column of Table A2, and
  both are easy to get wrong.
  1. The scaffold SMILES is built with
     `Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol))`, which keeps
     stereochemistry. `MurckoScaffold.MurckoScaffoldSmiles()` drops it and merges
     scaffolds that differ only in stereochemistry, lowering the count by 2–5%.
  2. An acyclic molecule has no Murcko scaffold and yields the empty string, which
     is excluded. Three of the six pools are largely acyclic (3,272 of 21,360
     generated molecules for SR-ARE, 2,549 of 11,226 for SR-HSE, 1,075 of 4,638 for
     NR-PPAR-γ), so counting the empty string adds exactly one to five of the six
     rows.
* **NR-AR.** One row of `NR-AR_whole.csv` has an empty SMILES cell with a valid
  parent. It is excluded from the descriptor means and included in the parent
  count, which is what the published table does. The mean molecular weight of this
  pool comes out about 0.5 higher than printed; the other five pools match to the
  last digit. The pool contains isotope-labelled atoms, whose contribution to the
  average weight has changed between RDKit releases, and nothing in the paper rests
  on that value.
* **Effect size.** `a3_a4` reports a paired Hedges' *g*: the mean paired difference
  divided by the standard deviation of the differences, times
  *J* = 1 − 3/(4·df − 1) with df = *n* − 1, as in Hedges (1981). The variant with
  df = *n* changes the second decimal in one cell.
* **RDKit version.** Descriptor means, Tanimoto similarities and the counts in
  Table A3 and A4 are stable across RDKit releases. Scaffold counts can move by a
  molecule or two, because the canonical SMILES of a scaffold occasionally changes
  between versions. Expect Table A2's scaffold column to agree to within about
  0.1%, not exactly.
