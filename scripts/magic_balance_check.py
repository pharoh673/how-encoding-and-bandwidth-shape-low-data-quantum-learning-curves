"""Post-hoc diagnostic for the MAGIC eigenlearning gap (NOT registered in DECISIONS.md #37; reported as post hoc).

    python scripts/magic_balance_check.py

Hypothesis: the H2 training sets are class-balanced (N/2 per class) while the MAGIC eigen-sample and test set keep the
natural class ratio (about 65 % gamma), so training and test distributions differ; the synthetic pools are balanced
and have no such mismatch. Check: eigenlearning on a class-balanced eigen-sample (2,000 + 2,000 pool points) compared
with the measured mean test MSE of the same fixed-alpha KRR fits (Tier 1 H2 settings, 25 seeds) on a class-balanced
subset of the test set (all 1,758 hadron points + 1,758 random gamma points). The unbalanced measurement is
recomputed as a check against h2_theory_vs_measured.csv.
-> results/followup/m2_spectral/magic_balanced.csv, magic_balanced_summary.csv
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import load_followup, out_dir, write_provenance  # noqa: E402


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
        rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], 3, d, 4404]))
        yp, yt = data["y_pool"], data["y_test"]
        eig_idx = np.sort(np.concatenate([rng.choice(np.flatnonzero(yp == c), 2000, replace=False) for c in (1, -1)]))
        neg = np.flatnonzero(yt == -1)
        tb = np.sort(np.concatenate([neg, rng.choice(np.flatnonzero(yt == 1), neg.size, replace=False)]))
        perms = {s: class_permutations(cfg, "magic", d, s, yp) for s in range(int(cfg["h2"]["seeds"]))}
        for kernel, param in h2_specs(cfg):
            t = time.perf_counter()
            lam, v = spectrum(_grams(kernel, param, data, getter, eig_idx), yp[eig_idx])
            meas = {N: ([], []) for N in Ns}
            for s, pm in perms.items():
                for N in Ns:
                    idx = training_indices(pm, N)
                    est = KernelRidge(kernel="precomputed", alpha=alpha).fit(_grams(kernel, param, data, getter, idx),
                                                                            yp[idx].astype(float))
                    pred = est.predict(_test_gram(kernel, param, data, getter, idx))
                    meas[N][0].append(np.mean((pred - yt) ** 2))
                    meas[N][1].append(np.mean((pred[tb] - yt[tb]) ** 2))
            for N in Ns:
                r = eigenlearning(lam, v, N, alpha, M=None)
                rows.append({"d": d, "kernel": kernel, "param": param, "N": N,
                             "pred_balanced_eigen_sample": r["pred_mse_raw"],
                             "test_mse_full": float(np.mean(meas[N][0])), "test_mse_balanced": float(np.mean(meas[N][1]))})
            print(time.strftime("%H:%M:%S"), f"d={d} {kernel} {param} ({time.perf_counter() - t:.0f}s)", flush=True)
    out = pd.DataFrame(rows)
    from qlowdata.utils import PROJECT_ROOT
    ref = pd.read_csv(PROJECT_ROOT / "results" / "tier1" / "analysis" / "h2_theory_vs_measured.csv")
    ref = ref[ref.dataset == "magic"][["d", "kernel", "param", "N", "test_mse_mean", "pred_mse_primary"]]
    out = out.merge(ref, on=["d", "kernel", "param", "N"], how="left")
    out.to_csv(od / "magic_balanced.csv", index=False)

    def summ(pred, meas):
        rel = (out[pred] - out[meas]) / out[meas]
        y, p = np.log(out[meas]), np.log(out[pred])
        return {"prediction": pred, "measured_on": meas, "median_signed_rel_err": float(rel.median()),
                "median_abs_rel_err": float(rel.abs().median()),
                "R2_log": float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))}

    s = pd.DataFrame([summ("pred_mse_primary", "test_mse_mean"), summ("pred_balanced_eigen_sample", "test_mse_balanced"),
                      summ("pred_balanced_eigen_sample", "test_mse_full")])
    s["check_max_abs_diff_full_vs_h2"] = float((out.test_mse_full - out.test_mse_mean).abs().max())
    s.to_csv(od / "magic_balanced_summary.csv", index=False)
    write_provenance(od / "magic_balanced_provenance.json", fcfg, {"registered": False})
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
