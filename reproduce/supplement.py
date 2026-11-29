"""Recompute the paper's post hoc checks from saved or newly fitted runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PHASE3 = "audit/phase3_preprocessing_sensitivity_2026-11-10"
FIT_KEY = ["dataset", "d", "N", "seed", "model"]
STRICT_CASES = (
    ("strict", "core_corrected/runs.csv", FIT_KEY),
    ("strict-classical", "extension/reduced_classical/runs.csv", FIT_KEY),
    ("bracketing", "bracketing_corrected/runs.csv", ["M", *FIT_KEY]),
    ("duplicate-exclusion", "duplicate_exclusion/runs.csv", [*FIT_KEY, "variant"]),
)
MAGIC_KEY = ["kernel", "N", "seed"]


def strict_fit(task):
    kind, values = task
    sys.path.insert(0, str(ROOT / PHASE3))
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1):
        if kind == "bracketing":
            from bracketing_corrected import worker

            return worker(values)
        from run_extension import worker

        return worker(values if kind == "duplicate-exclusion" else (*values, "strict_corrected"))


def compare(frame, reference, keys, columns, tolerance):
    indexed = [table.set_index(keys, verify_integrity=True).sort_index() for table in (frame, reference)]
    if not indexed[0].index.equals(indexed[1].index):
        raise RuntimeError(f"Mismatched keys: {keys}")
    for column in columns:
        np.testing.assert_allclose(indexed[0][column], indexed[1][column],
                                   rtol=0, atol=tolerance, err_msg=column)


def fit_strict(reference, work, jobs):
    for name, relative, keys in STRICT_CASES:
        saved = pd.read_csv(reference / PHASE3 / relative)
        checkpoints = work / "checkpoints" / name
        checkpoints.mkdir(parents=True, exist_ok=True)
        rows = list(saved[keys].itertuples(name=None, index=False))
        targets = [checkpoints / ("__".join(map(str, row)) + ".json") for row in rows]
        pending = [(row, path) for row, path in zip(rows, targets) if not path.is_file()]
        print(f"{name}: {len(pending)} of {len(rows)} fits pending", flush=True)
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            calculations = pool.map(strict_fit, ((name, values) for values, _ in pending))
            for (_, path), calculated in zip(pending, calculations, strict=True):
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(calculated), encoding="utf-8")
                tmp.replace(path)
        frame = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")) for path in targets)
        compare(frame, saved, keys, ["test_auc", "train_auc"], 5e-5)
        frame.sort_values(keys).to_csv(work / f"{name}.csv", index=False)


def fit_magic(work, source):
    from sklearn.kernel_ridge import KernelRidge
    from threadpoolctl import threadpool_limits
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset
    from qlowdata.h2 import _grams, _test_gram
    from qlowdata.kernels import StateCache
    from qlowdata.utils import load_config

    config = load_config(ROOT / "configs/tier1.yaml")
    data = load_dataset(config, "magic", 4)
    fingerprint = dataset_fingerprint(config, "magic", 4)
    cache = StateCache(config)

    def getter(kind, gamma, split):
        return cache.get(data, "magic", 4, kind, gamma, split, fingerprint, build=False)

    sizes = [16, 64, 256, 512]
    kernels = ["QKRR-ZZ", "QKRR-Angle", "RBF-KRR"]

    def select(table):
        match = table.dataset.eq("magic") & table.d.eq(4) & table.N.isin(sizes)
        return table.loc[match & table.kernel.isin(kernels) & table.param.eq(1) & table.alpha.eq(.01)]

    tier1 = ROOT / "results/tier1"
    balanced = select(pd.concat(pd.read_parquet(tier1 / f"h2_runs/magic__d4__s{seed}.parquet")
                                for seed in range(25)))
    predictions = select(pd.read_csv(tier1 / "h2_theory.csv"))
    if set(balanced.data_fingerprint) != {fingerprint} or set(predictions.data_fingerprint) != {fingerprint}:
        raise RuntimeError("MAGIC theory, observations and folds have different dataset fingerprints")
    with threadpool_limits(limits=1):
        rows = []
        y_pool, y_test = data["y_pool"], data["y_test"]
        if np.intersect1d(data["pool_indices"], data["test_indices"]).size:
            raise RuntimeError("MAGIC pool and test split overlap")
        for seed in range(25):
            perms = class_permutations(config, "magic", 4, seed, y_pool)
            for n in sizes:
                positives = (2 * n * int((y_pool == 1).sum()) + len(y_pool)) // (2 * len(y_pool))
                index = np.r_[perms[1][:positives], perms[-1][:n - positives]]
                for kernel in kernels:
                    gram = _grams(kernel, 1, data, getter, index)
                    cross = _test_gram(kernel, 1, data, getter, index)
                    estimate = KernelRidge(alpha=.01, kernel="precomputed").fit(gram, y_pool[index].astype(float))
                    rows.append((kernel, n, seed, np.mean((estimate.predict(cross) - y_test) ** 2)))
    natural = pd.DataFrame(rows, columns=[*MAGIC_KEY, "test_mse"])
    compare(natural, pd.read_csv(source / "fits.csv"), MAGIC_KEY, ["test_mse"], 1e-8)
    compare(balanced, pd.read_csv(source / "historical_balanced.csv"), MAGIC_KEY, ["test_mse"], 1e-8)
    compare(predictions, pd.read_csv(source / "fixed_predictions.csv"), MAGIC_KEY[:2], ["pred_mse_primary"], 1e-8)
    natural.to_csv(work / "magic-natural-fits.csv", index=False)
    balanced[[*MAGIC_KEY, "test_mse"]].to_csv(work / "magic-balanced-fits.csv", index=False)
    return natural, balanced, predictions


def magic_summary(work, reference, fit):
    source = reference / "reproduce/reference/magic_prior"
    if fit:
        natural, balanced, predictions = fit_magic(work, source)
    else:
        natural = pd.read_csv(source / "fits.csv")
        balanced = pd.read_csv(source / "historical_balanced.csv")
        predictions = pd.read_csv(source / "fixed_predictions.csv")
        natural[[*MAGIC_KEY, "test_mse"]].to_csv(work / "magic-natural-fits.csv", index=False)
        balanced[[*MAGIC_KEY, "test_mse"]].to_csv(work / "magic-balanced-fits.csv", index=False)
    keys = MAGIC_KEY[:2]
    cells = predictions.set_index(keys, verify_integrity=True)[["pred_mse_primary"]].rename(
        columns={"pred_mse_primary": "prediction"})
    scores = []
    for arm, rows in (("balanced", balanced), ("natural", natural)):
        groups = rows.groupby(keys)
        if len(rows) != 300 or rows.duplicated(MAGIC_KEY).any() or not (groups.seed.nunique() == 25).all():
            raise RuntimeError(f"Incomplete MAGIC fits for {arm}")
        cells[arm] = groups.test_mse.mean()
        cells[arm + "_signed"] = (cells.prediction - cells[arm]) / cells[arm]
        cells[arm + "_abs"] = cells[arm + "_signed"].abs()
        observed = np.log(cells[arm])
        sst = ((observed - observed.mean()) ** 2).sum()
        sse = ((observed - np.log(cells.prediction)) ** 2).sum()
        scores.append((arm, sse, sst, 1 - sse / sst))
    cells["delta_abs"] = cells.natural_abs - cells.balanced_abs
    compare(cells.reset_index(), pd.read_csv(source / "cells.csv"), keys, list(cells), 1e-8)
    cells.to_csv(work / "magic-training-proportions.csv")
    pd.DataFrame(scores, columns=["arm", "SSE", "SST", "R2"]).to_csv(work / "magic-log-r2.csv", index=False)


def holm(values):
    order = np.argsort(values)
    adjusted = np.empty(len(values))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(np.asarray(values)[order] *
                                                          np.arange(len(values), 0, -1)))
    return adjusted


def claims(results, work, reference):
    from scipy.stats import binom, wilcoxon

    paths = {
        "primary": "results/tier1/runs_all.parquet",
        "widened": "results/robustness_bandwidth/tier1/runs_all.parquet",
        "overlap_matched": "results/r39/r4/runs_all.parquet",
    }
    keys = [*FIT_KEY, "label_mode", "test_auc"]
    tables = {name: pd.read_parquet(results / path, columns=keys).query("label_mode == 'true'")
              for name, path in paths.items()}

    def curve(grid, dataset, d, model):
        rows = tables[grid].query("dataset == @dataset and d == @d and model == @model")
        frame = rows.pivot(index="seed", columns="N", values="test_auc")
        if list(frame.index) != list(range(25)) or list(frame.columns) != [8, 16, 32, 64, 128, 256, 512, 1024]:
            raise RuntimeError(f"Incomplete {grid} learning curve for {dataset} d={d} {model}")
        return frame.to_numpy()

    controls = [(grid, d, np.median(np.trapezoid(curve(grid, "adhoc_zz", d, "QSVM-ZZ"), axis=1) / 7))
                for grid, d in (("primary", 4), ("widened", 4), ("overlap_matched", 4), ("primary", 8))]
    if [round(float(row[2]), 3) for row in controls] != [.871, .872, .510, .538]:
        raise RuntimeError("Ad-hoc control scores differ from the paper")
    pd.DataFrame(controls, columns=["grid", "d", "median_AULC"]).to_csv(work / "control-aulc.csv", index=False)

    labels = np.load(reference / "data/processed/magic_d4/y_test.npy", allow_pickle=False)
    if labels.shape != (5000,):
        raise RuntimeError("The reference MAGIC test split has the wrong size")
    positive = int((labels == 1).sum())
    equivalence = []
    for dataset in sorted(tables["primary"].dataset.unique()):
        denominator = 2 * positive * (5000 - positive) if dataset == "magic" else 2_000_000
        for d in (4, 8):
            for angle, rbf in (("QSVM-Angle", "RBF-SVM"), ("QKRR-Angle", "RBF-KRR")):
                a, b = (curve("primary", dataset, d, model) for model in (angle, rbf))
                delta = np.trapezoid(a, axis=1) / 7 - np.trapezoid(b, axis=1) / 7
                signed = max(wilcoxon(delta + .01, alternative="greater").pvalue,
                             wilcoxon(delta - .01, alternative="less").pvalue)
                # Scale test AUC onto the integer rank lattice so ties
                # at exactly a margin count in neither strict tail.
                ticks = np.rint(a * denominator).astype("int64") - np.rint(b * denominator).astype("int64")
                numerator = 100 * (ticks[:, 0] + ticks[:, -1] + 2 * ticks[:, 1:-1].sum(axis=1))
                threshold = 14 * denominator
                tails = max(binom.sf(int((numerator > -threshold).sum()) - 1, 25, .5),
                            binom.sf(int((numerator < threshold).sum()) - 1, 25, .5))
                equivalence.append((dataset, d, angle, rbf, np.median(delta), signed, tails))
    report = pd.DataFrame(equivalence, columns=["dataset", "d", "angle", "rbf", "median_delta",
                                                "signed_rank_p", "median_tail_p"])
    for name in ("signed_rank", "median_tail"):
        report[name + "_holm"] = holm(report[name + "_p"])
        report[name + "_equivalent"] = report[name + "_holm"] < .05
    fail_signed = set(report.loc[~report.signed_rank_equivalent, ["dataset", "d", "angle"]].itertuples(index=False, name=None))
    fail_tails = set(report.loc[~report.median_tail_equivalent, ["dataset", "d", "angle"]].itertuples(index=False, name=None))
    if fail_signed != {("two_curves", 4, model) for model in ("QSVM-Angle", "QKRR-Angle")} or (
        fail_tails != fail_signed | {("two_curves", 8, "QKRR-Angle")}
    ):
        raise RuntimeError("Angle–RBF equivalence decisions differ from the paper")
    report.to_csv(work / "angle-rbf-equivalence.csv", index=False)
    strict_summary(results, work, reference)


def strict_summary(results, work, reference):
    from importlib.util import module_from_spec, spec_from_file_location

    original = reference / "audit/phase7_2026-11-11"
    spec = spec_from_file_location("strict_preprocessing_reconcile", original / "reconcile.py")
    script = module_from_spec(spec)
    spec.loader.exec_module(script)
    strict = work / "strict.csv" if results != reference else reference / PHASE3 / "core_corrected/runs.csv"
    script.compute_tables(baseline_path=results / "results/tier1/runs_all.parquet", strict_path=strict,
                          output_directory=work)
    actual = pd.read_csv(work / "restricted_aulc.csv")
    saved = pd.read_csv(original / "restricted_aulc.csv")
    compare(actual, saved, ["dataset", "d", "model"], [
        "pool", "strict", "change", "pool_lo", "pool_hi", "strict_lo", "strict_hi", "change_lo", "change_hi"
    ], 5e-5)
    extension = reference / PHASE3 / "extension/reduced_classical"
    spec = spec_from_file_location("strict_classical_analysis", extension / "analyse.py")
    analysis = module_from_spec(spec)
    spec.loader.exec_module(analysis)
    analysis.main(output_directory=work, pool_path=results / "results/tier1/runs_all.parquet",
                  core_path=strict, runs_path=work / "strict-classical.csv" if results != reference else extension / "runs.csv",
                  status_path=extension / "status.json")
    contrasts = pd.read_csv(work / "zz_contrasts.csv")
    fields = [column for column in contrasts if column.startswith(("pool", "strict", "change")) and
              column not in {"pool_model", "strict_model"}]
    compare(contrasts, pd.read_csv(extension / "zz_contrasts.csv"),
            ["dataset", "d", "N", "comparator", "pool_model", "strict_model"], fields, 5e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quick", "full", "claims"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    if args.mode == "claims":
        claims(args.results, args.work, args.reference)
        return
    if args.mode == "full":
        fit_strict(args.reference, args.work, args.jobs)
    magic_summary(args.work, args.reference, fit=args.mode == "full")


if __name__ == "__main__":
    main()
