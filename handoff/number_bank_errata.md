# Errata to number_bank.csv

`number_bank.csv` is frozen (handoff commit 111e707) and is not edited. Rows found to be wrong are listed here, with
the rows that replace them in `number_bank_additions.csv`. `manuscript/tools/check_numbers.py` reports an error if a
withdrawn ID appears anywhere in the manuscript.

## T1.cost.hours.* (11 rows) — withdrawn 2026-11-03

**Rows.** `T1.cost.hours.GBDT`, `T1.cost.hours.LogReg`, `T1.cost.hours.MLP`, `T1.cost.hours.QKRR-Angle`,
`T1.cost.hours.QKRR-ZZ`, `T1.cost.hours.QSVM-Angle`, `T1.cost.hours.QSVM-ZZ`, `T1.cost.hours.RBF-KRR`,
`T1.cost.hours.RBF-SVM`, `T1.cost.hours.VQC-L1`, `T1.cost.hours.VQC-L4`.

**Error.** In `results/tier1/analysis/cost_table.csv` the column `cpu_hours_total` is a per-model total that
`cost_table()` (src/qlowdata/analysis.py) repeats on every (d, N) row of the model. `handoff/extract_numbers.py`
summed it over those rows, so each of these rows is the true total multiplied by the number of rows of the model
(16; 15 for VQC-L1). Example: VQC-L4 is printed as 4784.8 h; the true total is 299.05 h. The withdrawn rows add up
to about 5,900 h, against 373 worker-hours for the whole main experiment (`DES.compute.T1.hours`).

**Replacements** (`number_bank_additions.csv`, written by `handoff/extract_design_constants.py`, eighth batch;
source `results/tier1/analysis/cost_table.csv`, identical to the results commit 54da5d6, SHA-256 in each row's
`note`): `DES.compute.T1.hours.<model>` for the same 11 models (the value of `cpu_hours_total`, which is the same on
every row of a model), `DES.compute.T1.hours.models_total` (372.9 h, the sum over the 11 models; it agrees with
`DES.compute.T1.hours`, 373, which also counts diagnostic time) and `DES.compute.T1.hours.vqc_total` (366.3 h).

**Not affected.** `DES.compute.T1.hours` and `DES.compute.T1.vqc_share` are computed from the run records directly
and are correct.
