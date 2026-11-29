"""Follow-up M2 (DECISIONS.md #37): spectral diagnostics of the Tier 1 kernel runs + the MAGIC eigenlearning check.

    python scripts/spectral_diagnostics.py [--part runs|magic|all] [--n-jobs 2]

Part "runs": for every true-label run of the 6 kernel models, rebuild the training Gram at the selected
hyperparameter (statevector cache; RBF from the recorded gamma_rbf), and compute from its eigenpairs
  d_eff(lambda) = sum mu_i / (mu_i + lambda)   (lambda = alpha for KRR, 1/(2C) for SVM, as for s_K)
  centred KTA, target power p_i = (u_i^T y)^2 / N (cumulative, top-k, k_90),
  s_K / N = sum p_i / (mu_i + lambda), residual power sum p_i lambda / (mu_i + lambda).
-> results/followup/m2_spectral/runs.parquet, correlations.csv

Part "magic": eigenlearning for MAGIC with eigen-samples of M = 2,000 / 4,000 / 8,000 nested random pool points and
(diagnostic only) the 5,000-point test set, plus a label-noise variant (noise power sigma^2 estimated by a
cross-fitted GBDT on the pool, removed from the eigen-sample target power and added as unlearnable noise).
-> results/followup/m2_spectral/magic_eigen.csv, magic_summary.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import load_followup, out_dir, write_provenance  # noqa: E402

KERNELS = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"]


# ----------------------------------------------------------------------------- per-run measures
def spectral_measures(K: np.ndarray, y: np.ndarray, lam: float, ks) -> dict:
    N = K.shape[0]
    y = np.asarray(y, float)
    mu, U = np.linalg.eigh(0.5 * (K + K.T))
    order = np.argsort(mu)[::-1]
    mu, U = np.clip(mu[order], 0.0, None), U[:, order]
    p = (U.T @ y) ** 2 / N                          # sums to mean(y^2) = 1
    cum = np.cumsum(p)
    H = np.eye(N) - 1.0 / N
    Kc = H @ K @ H
    nkc = np.linalg.norm(Kc, "fro")
    out = {
        "d_eff": float(np.sum(mu / (mu + lam))), "lam": float(lam),
        "kta_uncentred": float(y @ K @ y / (N * np.linalg.norm(K, "fro"))),
        "kta_centred": float(y @ Kc @ y / (N * nkc)) if nkc > 0 else np.nan,
        "sK_over_N": float(np.sum(p / (mu + lam))),
        "residual_power": float(np.sum(p * lam / (mu + lam))),
        "learnable_power": float(np.sum(p * mu / (mu + lam))),
        "k90": int(np.searchsorted(cum, 0.9 * cum[-1]) + 1),
        "eff_rank_K": float(mu.sum() ** 2 / np.sum(mu ** 2)),
        "mu_top": float(mu[0]),
    }
    out["d_eff_over_N"] = out["d_eff"] / N
    out["k90_over_N"] = out["k90"] / N
    for k in ks:
        out[f"power_top{k}"] = float(cum[min(k, N) - 1])
    return out


def runs_task(cfg: dict, dataset: str, d: int, seed: int, rows: list[dict], ks) -> list[dict]:
    from qlowdata.utils import limit_threads
    limit_threads(1)
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from qlowdata.kernels import EMBEDDING_OF, StateCache, fidelity_gram, rbf_gram
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    perms = class_permutations(cfg, dataset, d, seed, data["y_pool"])
    out = []
    for r in rows:
        N, model = int(r["N"]), r["model"]
        idx = training_indices(perms, N)
        y = data["y_pool"][idx]
        if model.startswith("Q"):
            S = np.asarray(cache.get(data, dataset, d, EMBEDDING_OF[model], float(r["hp_gamma"]), "pool", fp,
                                     build=False)[idx])
            K = fidelity_gram(S)
        else:
            K = rbf_gram(data["X_pool"][idx], None, float(r["gamma_rbf"]))
        lam = float(r["hp_alpha"]) if "KRR" in model else 1.0 / (2.0 * float(r["hp_C"]))
        m = spectral_measures(K, y, lam, ks)
        m.update({k: r[k] for k in ("dataset", "d", "N", "seed", "model", "gap_auc", "train_auc", "test_auc",
                                    "kdiag_sqrt_sK_over_N_sel", "kdiag_kta", "n_params")})
        out.append(m)
    return out


def part_runs(fcfg, cfg, n_jobs, log):
    import pandas as pd
    from joblib import Parallel, delayed
    from qlowdata.data import dataset_fingerprint, load_dataset
    from qlowdata.kernels import StateCache
    from qlowdata.utils import PROJECT_ROOT
    od = out_dir(fcfg, "m2_spectral")
    df = pd.read_parquet(PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet")
    df = df[(df.label_mode == "true") & df.model.isin(KERNELS)]
    # statevector caches for the selected gammas (built here, in the parent process)
    cache = StateCache(cfg)
    for (ds, d), g in df[df.model.str.startswith("Q")].groupby(["dataset", "d"]):
        data = load_dataset(cfg, ds, int(d))
        fp = dataset_fingerprint(cfg, ds, int(d))
        for kind in ("zz", "angle"):
            for gm in sorted(g.hp_gamma.dropna().unique()):
                cache.get(data, ds, int(d), kind, float(gm), "pool", fp, build=True)
    groups = [(ds, int(d), int(s), g.to_dict("records")) for (ds, d, s), g in df.groupby(["dataset", "d", "seed"])]
    log(f"[m2] {len(df)} kernel runs in {len(groups)} (dataset, d, seed) groups")
    t0 = time.perf_counter()
    res = []
    for i, part in enumerate(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
            delayed(runs_task)(cfg, ds, d, s, rows, fcfg["m2_spectral"]["target_power_k"])
            for ds, d, s, rows in groups), 1):
        res += part
        if i % 20 == 0 or i == len(groups):
            log(f"[m2] {i}/{len(groups)} groups ({(time.perf_counter() - t0) / 60:.1f} min)")
    out = pd.DataFrame(res)
    out.to_parquet(od / "runs.parquet", index=False)
    correlations(out).to_csv(od / "correlations.csv", index=False)
    write_provenance(od / "runs_provenance.json", fcfg, {"n_runs": len(out)})
    log(f"[m2] wrote {od / 'runs.parquet'}")


def correlations(t):
    import warnings
    import pandas as pd
    from scipy.stats import spearmanr
    t = t.copy()
    t["sqrt_sK_over_N"] = np.sqrt(t.sK_over_N)
    t["sqrt_T_over_N"] = np.sqrt(t.n_params / t.N)
    measures = ["sqrt_sK_over_N", "sqrt_T_over_N", "d_eff_over_N", "k90_over_N", "kta_centred", "kta_uncentred",
                "residual_power", "learnable_power", "power_top10"]

    def rho(f, x):
        f = f[[x, "gap_auc"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(f) < 4 or f[x].nunique() < 2 or f.gap_auc.nunique() < 2:
            return np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(spearmanr(f[x], f.gap_auc).statistic)

    rows = []
    for scope, sub in [("all kernels", t), ("quantum kernels", t[t.model.str.startswith("Q")]),
                       ("SVMs", t[t.model.str.contains("SVM")]), ("KRRs", t[t.model.str.contains("KRR")])]:
        for x in measures:
            within = [rho(g, x) for _, g in sub.groupby(["dataset", "d", "N"])]
            rows.append({"scope": scope, "measure": x, "rho_pooled": rho(sub, x),
                         "rho_within_cell_mean": float(np.nanmean(within)) if np.isfinite(within).any() else np.nan,
                         "n_cells": int(np.isfinite(within).sum())})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- MAGIC eigenlearning check
def part_magic(fcfg, cfg, log):
    import pandas as pd
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    from qlowdata.data import dataset_fingerprint, load_dataset
    from qlowdata.h2 import _grams, eigen_sample_indices, eigenlearning, h2_specs, pool_rbf_gamma, spectrum
    from qlowdata.kernels import StateCache, fidelity_gram, rbf_gram
    from qlowdata.utils import PROJECT_ROOT
    m2 = fcfg["m2_spectral"]
    od = out_dir(fcfg, "m2_spectral")
    meas = pd.read_csv(PROJECT_ROOT / "results" / "tier1" / "analysis" / "h2_theory_vs_measured.csv")
    meas = meas[meas.dataset == "magic"]
    alpha = float(m2["h2_alpha"])
    Ns = sorted(cfg["grid"]["N"])
    rows = []
    for d in cfg["grid"]["d"]:
        data = load_dataset(cfg, "magic", d)
        fp = dataset_fingerprint(cfg, "magic", d)
        cache = StateCache(cfg)
        getter = lambda kind, gamma, split: cache.get(data, "magic", d, kind, gamma, split, fp, build=True)
        n_pool = len(data["y_pool"])
        perm = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], 3, d, int(m2["magic_eigen_sample_seed"])])
                                     ).permutation(n_pool)
        samples = {"tier1_M2000": (eigen_sample_indices(cfg, "magic", d, n_pool)[0], "pool")}
        for M in m2["magic_eigen_sample_sizes"]:
            samples[f"M{M}"] = (np.sort(perm[:M]), "pool")
        if m2.get("magic_test_set_as_eigen_sample"):
            samples["test_set_M5000"] = (np.arange(len(data["y_test"])), "test")
        # label-noise power sigma^2 = E[1 - f*(x)^2], f* = 2 p(y=1|x) - 1 from a 5-fold cross-fitted GBDT on the pool
        p_oof = np.zeros(n_pool)
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=7).split(data["X_pool"], data["y_pool"]):
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=7)
            clf.fit(data["X_pool"][tr], data["y_pool"][tr])
            p_oof[va] = clf.predict_proba(data["X_pool"][va])[:, list(clf.classes_).index(1)]
        sigma2 = float(np.mean(1.0 - (2 * p_oof - 1) ** 2))
        log(f"[m2-magic] d={d}: estimated label-noise power sigma^2 = {sigma2:.3f}")
        for kernel, param in h2_specs(cfg):
            for name, (idx, split) in samples.items():
                t = time.perf_counter()
                if split == "pool":
                    K = _grams(kernel, param, data, getter, idx)
                    y = data["y_pool"][idx]
                elif kernel == "RBF-KRR":
                    K = rbf_gram(data["X_test"], None, pool_rbf_gamma(param, data["X_pool"]))
                    y = data["y_test"]
                else:
                    kind = "zz" if kernel == "QKRR-ZZ" else "angle"
                    K = fidelity_gram(np.asarray(getter(kind, param, "test")))
                    y = data["y_test"]
                M = K.shape[0]
                lam, v = spectrum(K, y)
                del K
                v2_noise_removed = np.clip(v ** 2 - sigma2 / M, 0.0, None)
                for N in Ns:
                    if N >= M:
                        continue
                    r = eigenlearning(lam, v, N, alpha, M=None)
                    rn = eigenlearning(lam, np.sqrt(v2_noise_removed), N, alpha, M=None)
                    E_noise = rn["E0"] * (np.sum((1 - lam / (lam + rn["kappa"])) ** 2 * v2_noise_removed) + sigma2)
                    rows.append({"d": d, "kernel": kernel, "param": param, "eigen_sample": name, "M": M, "N": N,
                                 "pred_raw": r["pred_mse_raw"], "pred_noise_floor": float(E_noise), "sigma2": sigma2})
                log(f"[m2-magic] d={d} {kernel} {param} {name} (M={M}) {time.perf_counter() - t:.0f}s")
    th = pd.DataFrame(rows)
    th = th.merge(meas[["d", "kernel", "param", "N", "test_mse_mean"]], on=["d", "kernel", "param", "N"], how="left")
    th.to_csv(od / "magic_eigen.csv", index=False)

    def r2(y, p):
        y, p = np.log(y), np.log(p)
        return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

    summ = []
    for (name,), g in th.groupby(["eigen_sample"]):
        for col in ("pred_raw", "pred_noise_floor"):
            rel = (g[col] - g.test_mse_mean) / g.test_mse_mean
            summ.append({"eigen_sample": name, "prediction": col, "median_signed_rel_err": float(rel.median()),
                         "median_abs_rel_err": float(rel.abs().median()), "R2_log": r2(g.test_mse_mean, g[col]),
                         "n_points": len(g)})
    pd.DataFrame(summ).to_csv(od / "magic_summary.csv", index=False)
    write_provenance(od / "magic_provenance.json", fcfg)
    log(pd.DataFrame(summ).round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--part", default="all", choices=["runs", "magic", "all"])
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.part in ("runs", "all"):
        part_runs(fcfg, cfg, a.n_jobs, log)
    if a.part in ("magic", "all"):
        part_magic(fcfg, cfg, log)


if __name__ == "__main__":
    main()
