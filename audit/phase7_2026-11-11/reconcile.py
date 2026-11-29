"""Recompute audit tables from saved runs, with no model fits."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "audit"
PHASE3 = AUDIT / "phase3_preprocessing_sensitivity_2026-11-10"
MODELS = ["QSVM-Angle", "QSVM-ZZ", "RBF-SVM"]
KEY = ["dataset", "d", "N", "seed", "model"]
CELL = ["dataset", "d", "N"]
BASE = ROOT / "results/tier1/runs_all.parquet"


def interval(values, rng):
    x = np.asarray(values)
    assert len(x) == 25 and np.isfinite(x).all()
    draws = rng.integers(0, len(x), size=(10000, len(x)))
    return np.quantile(np.median(x[draws], axis=1), [.025, .975])


def compute_tables(*, baseline_path=BASE, strict_path=PHASE3 / "core_corrected/runs.csv",
                   output_directory=HERE):
    baseline = pd.read_parquet(baseline_path).query("label_mode == 'true'").copy()
    baseline["seconds"] = (baseline.wall_time_tuning_s + baseline.wall_time_fit_s).clip(lower=.01)
    strict = pd.read_csv(strict_path)
    paired = strict[KEY + ["test_auc"]].rename(columns={"test_auc": "strict"}).merge(
        baseline[KEY + ["test_auc"]].rename(columns={"test_auc": "pool"}), on=KEY, validate="one_to_one")
    assert len(paired) == len(strict) == 1650
    rng = np.random.default_rng(2026)
    per_n, thresholds, aulc = [], [], []
    for (dataset, d), panel in paired.groupby(["dataset", "d"]):
        wide = panel.pivot(index=["N", "seed"], columns="model", values=["pool", "strict"])
        for n, cell in wide.groupby(level="N"):
            assert len(cell) == 25
            for model in MODELS:
                strict_auc, pool_auc = cell["strict"][model], cell["pool"][model]
                change = strict_auc - pool_auc
                lo, hi = interval(change, rng)
                row = dict(dataset=dataset, d=d, N=n, model=model, pool_auc=pool_auc.median(),
                           strict_auc=strict_auc.median(), paired_change=change.median(),
                           paired_lo=lo, paired_hi=hi, strict_rbf_auc=cell["strict"]["RBF-SVM"].median())
                if model != "RBF-SVM":
                    strict_diff = strict_auc - cell["strict"]["RBF-SVM"]
                    pool_diff = pool_auc - cell["pool"]["RBF-SVM"]
                    delta = strict_diff - pool_diff
                    lo, hi = interval(delta, rng)
                    row.update(pool_contrast=pool_diff.median(), strict_contrast=strict_diff.median(),
                               contrast_change=delta.median(), contrast_change_lo=lo, contrast_change_hi=hi)
                per_n.append(row)
        for model in MODELS:
            s = panel[panel.model == model]
            g = s.assign(delta=s.strict - s.pool).groupby("N")
            discrepancies = [g.delta.median().abs(), (g.strict.median() - g.pool.median()).abs()]
            first = [next((int(n) for n in series.index if (series.loc[n:] <= .01).all()), None)
                     for series in discrepancies]
            thresholds.append(dict(dataset=dataset, d=d, model=model,
                                   paired_median_suffix_start=first[0], marginal_median_suffix_start=first[1]))
        # Per seed, integrate the difference curve on the same observed N for both preprocessing regimes.
        for model in MODELS[:2]:
            integrals = {}
            for regime in ("pool", "strict"):
                difference = (wide[regime][model] - wide[regime]["RBF-SVM"]).unstack("N").sort_index(axis=1)
                grid = np.log2(difference.columns.to_numpy())
                integrals[regime] = np.trapezoid(difference.to_numpy(), grid, axis=1) / np.ptp(grid)
            row = dict(dataset=dataset, d=d, model=model, N_values=",".join(map(str, difference.columns)))
            for regime, values in {**integrals, "change": integrals["strict"] - integrals["pool"]}.items():
                lo, hi = interval(values, rng)
                row.update({regime: np.median(values), f"{regime}_lo": lo, f"{regime}_hi": hi})
            aulc.append(row)

    pd.DataFrame(per_n).to_csv(output_directory / "strict_per_n.csv", index=False)
    threshold_frame = pd.DataFrame(thresholds)
    for column in ["paired_median_suffix_start", "marginal_median_suffix_start"]:
        threshold_frame[column] = threshold_frame[column].astype("Int64")
    threshold_frame.to_csv(output_directory / "within_001.csv", index=False)
    pd.DataFrame(aulc).to_csv(output_directory / "restricted_aulc.csv", index=False)
