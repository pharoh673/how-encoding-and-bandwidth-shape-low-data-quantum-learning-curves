"""Audit item A1 (post hoc, not registered): the MAGIC class-balance check of scripts/magic_balance_check.py
repeated over 5 random subsamples.

    python scripts/magic_balance_subsamples.py

Subsample 0 is the original draw (SeedSequence([base, 3, d, 4404])); subsamples 1-4 use
SeedSequence([base, 3, d, 4404, k]). Each draw picks a balanced eigen-sample (2,000 + 2,000 pool points) and a
balanced test subset (all hadron points + as many random gamma points). The fixed-alpha KRR fits (Tier 1 H2
settings, 25 seeds) do not depend on the draw, so they are fitted once and scored on each test subset.
Rule from the audit: if the spread (max - min over the 5 draws) of the like-for-like median signed relative error
exceeds 0.02, the class-balance result is kept as an illustration only.
-> results/followup/m2_spectral/magic_balanced_subsamples.csv, magic_balanced_subsamples_summary.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import load_followup, out_dir, write_provenance  # noqa: E402

N_DRAWS = 5


def draw(cfg, d, k, yp, yt):
    ent = [cfg["base_seed"], 3, d, 4404] + ([k] if k > 0 else [])
    rng = np.random.default_rng(np.random.SeedSequence(ent))
    eig_idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(yp == c), 2000, replace=False) for c in (1, -1)]))
    neg = np.flatnonzero(yt == -1)
    tb = np.sort(np.concatenate([neg, rng.choice(np.flatnonzero(yt == 1), neg.size, replace=False)]))
    return eig_idx, tb


def main():
    import pandas as pd
    from sklearn.kernel_ridge import KernelRidge
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from qlowdata.h2 import _grams, _test_gram, eigenlearning, h2_specs, spectrum
    from qlowdata.kernels import StateCache
    fcfg, cfg = load_followup()
    od = out_dir(fcfg, "m2_spectral")
    alpha = float(cfg["h2"]["alpha"])
    Ns = sorted(cfg["grid"]["N"])
    rows = []
    for d in cfg["grid"]["d"]:
        data = load_dataset(cfg, "magic", d)
        fp = dataset_fingerprint(cfg, "magic", d)
        cache = StateCache(cfg)
        getter = lambda kind, gamma, split: cache.get(data, "magic", d, kind, gamma, split, fp, build=True)
        yp, yt = data["y_pool"], data["y_test"]
        draws = [draw(cfg, d, k, yp, yt) for k in range(N_DRAWS)]
        perms = {s: class_permutations(cfg, "magic", d, s, yp) for s in range(int(cfg["h2"]["seeds"]))}
        for kernel, param in h2_specs(cfg):
            t = time.perf_counter()
            sq = {N: [] for N in Ns}            # squared errors on the full test set, per seed
            for s, pm in perms.items():
                for N in Ns:
                    idx = training_indices(pm, N)
                    est = KernelRidge(kernel="precomputed", alpha=alpha).fit(_grams(kernel, param, data, getter, idx),
                                                                            yp[idx].astype(float))
                    sq[N].append((est.predict(_test_gram(kernel, param, data, getter, idx)) - yt) ** 2)
            for k, (eig_idx, tb) in enumerate(draws):
                lam, v = spectrum(_grams(kernel, param, data, getter, eig_idx), yp[eig_idx])
                for N in Ns:
                    e = np.stack(sq[N])
                    rows.append({"draw": k, "d": d, "kernel": kernel, "param": param, "N": N,
                                 "pred_balanced_eigen_sample": eigenlearning(lam, v, N, alpha, M=None)["pred_mse_raw"],
                                 "test_mse_full": float(e.mean()), "test_mse_balanced": float(e[:, tb].mean())})
            print(time.strftime("%H:%M:%S"), f"d={d} {kernel} {param} ({time.perf_counter() - t:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(od / "magic_balanced_subsamples.csv", index=False)

    def summ(g, pred, meas):
        rel = (g[pred] - g[meas]) / g[meas]
        y, p = np.log(g[meas]), np.log(g[pred])
        return {"median_signed_rel_err": float(rel.median()), "median_abs_rel_err": float(rel.abs().median()),
                "R2_log": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}

    srows = []
    for k, g in out.groupby("draw"):
        srows.append({"draw": k, "comparison": "balanced eigen-sample / balanced test subset",
                      **summ(g, "pred_balanced_eigen_sample", "test_mse_balanced")})
        srows.append({"draw": k, "comparison": "balanced eigen-sample / full test set",
                      **summ(g, "pred_balanced_eigen_sample", "test_mse_full")})
    s = pd.DataFrame(srows)
    spread = s.groupby("comparison").agg(rel_min=("median_signed_rel_err", "min"), rel_max=("median_signed_rel_err", "max"),
                                         R2_min=("R2_log", "min"), R2_max=("R2_log", "max")).reset_index()
    spread["rel_spread"] = spread.rel_max - spread.rel_min
    spread["R2_spread"] = spread.R2_max - spread.R2_min
    like = spread[spread.comparison.str.contains("balanced test")].iloc[0]
    verdict = "illustration only (spread > 0.02)" if like.rel_spread > 0.02 else "stable (spread <= 0.02)"
    spread["A1_verdict"] = verdict
    s.to_csv(od / "magic_balanced_subsamples_summary.csv", index=False)
    spread.to_csv(od / "magic_balanced_subsamples_spread.csv", index=False)
    write_provenance(od / "magic_balanced_subsamples_provenance.json", fcfg, {"registered": False, "audit_item": "A1"})
    print(s.round(4).to_string(index=False))
    print(spread.round(4).to_string(index=False))
    print("A1:", verdict)


if __name__ == "__main__":
    main()
