"""H2: fixed-hyperparameter KRR learning curves and the eigenlearning prediction of their test MSE.

Eigenlearning (Simon, Dickens, Karkada & DeWeese, TMLR 2023, arXiv:2110.03922; equivalent to Canatar,
Bordelon & Pehlevan, Nat. Commun. 12, 2914 (2021)), checked against the paper on 2026-10-16:

  KRR      f_hat(x) = k_xD (K_DD + delta I_n)^-1 y            (Eq. 1; delta = sklearn KernelRidge alpha)
  kappa    n = sum_i lambda_i / (lambda_i + kappa) + delta / kappa                       (Eq. 6)
  L_i      = lambda_i / (lambda_i + kappa)                                               (Eq. 7)
  E_0      = n / (n - sum_i L_i^2)                                                       (Eq. 8)
  E        = E_0 * sum_i (1 - L_i)^2 v_i^2          (Eq. 9; label noise lives in the finite eigenbasis)
  E_tr     = delta^2 / (n^2 kappa^2) * E                                                 (Eq. 12)

lambda_i are the eigenvalues of K/M on an M-point sample of the data distribution, the eigenfunctions are
phi_i(x_m) = sqrt(M) u_im (orthonormal under the empirical measure), and v_i = <y, phi_i> = u_i^T y / sqrt(M),
so sum_i v_i^2 = mean(y^2) = 1 for +-1 labels.

E averages over the M sample points. When the training points are part of that sample (synthetic datasets:
the 2,000-point pool is the eigen-sample), the paper's Appendix B.2 correction gives the off-training-set error
E_OTS = (M E - n E_tr) / (M - n), which is what an independent test set measures. MAGIC trains on a
14,020-point pool and uses a fixed 2,000-point random subset as eigen-sample, so its primary prediction is E.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .utils import TAG_H2_SAMPLE, limit_threads, path_of


# ----------------------------------------------------------------------------- theory
def solve_kappa(lam: np.ndarray, n: int, delta: float) -> float:
    """Unique kappa > 0 with sum lam/(lam+kappa) + delta/kappa = n (LHS strictly decreasing in kappa)."""
    lam = np.clip(np.asarray(lam, float), 0.0, None)
    if delta <= 0:
        raise ValueError("delta must be > 0")
    f = lambda k: np.sum(lam / (lam + k)) + delta / k - n
    lo, hi = 1e-300, 1.0
    while f(hi) > 0:
        hi *= 10.0
    lo = hi / 10.0
    while f(lo) < 0:
        lo /= 10.0
    for _ in range(200):                      # bisection in log space
        mid = np.sqrt(lo * hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi / lo < 1 + 1e-13:
            break
    return float(np.sqrt(lo * hi))


def eigenlearning(lam: np.ndarray, v: np.ndarray, n: int, delta: float, M: int | None = None) -> dict:
    kappa = solve_kappa(lam, n, delta)
    L = lam / (lam + kappa)
    denom = n - np.sum(L ** 2)
    E0 = n / denom
    E = E0 * np.sum((1 - L) ** 2 * v ** 2)
    E_tr = (delta / (n * kappa)) ** 2 * E
    out = {"kappa": kappa, "E0": E0, "pred_mse_raw": E, "pred_train_mse": E_tr,
           "learnability_target": float(np.sum(L * v ** 2))}
    out["pred_mse_ots"] = (M * E - n * E_tr) / (M - n) if (M is not None and M > n) else np.nan
    return out


def spectrum(K: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    M = K.shape[0]
    w, U = np.linalg.eigh(0.5 * (K + K.T) / M)
    order = np.argsort(w)[::-1]
    w, U = np.clip(w[order], 0.0, None), U[:, order]
    v = U.T @ np.asarray(y, float) / np.sqrt(M)
    return w, v


# ----------------------------------------------------------------------------- shared setup
def h2_specs(cfg: dict) -> list[tuple[str, float]]:
    h = cfg["h2"]
    return ([("QKRR-ZZ", float(g)) for g in h["gamma"]] + [("QKRR-Angle", float(g)) for g in h["gamma"]]
            + [("RBF-KRR", float(c)) for c in h["rbf_c"]])


def pool_rbf_gamma(c: float, X_pool: np.ndarray) -> float:
    """Fixed bandwidth for H2: gamma_rbf = c / (d * Var(pool))."""
    return float(c / (X_pool.shape[1] * np.var(X_pool)))


def eigen_sample_indices(cfg: dict, dataset: str, d: int, n_pool: int) -> tuple[np.ndarray, bool]:
    """Synthetic: the whole pool (training sets are inside it). MAGIC: a fixed random subset."""
    M = int(cfg["h2"]["eigen_sample_size"])
    if n_pool <= M:
        return np.arange(n_pool), True
    rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], cfg["datasets"][dataset]["id"], d,
                                                        TAG_H2_SAMPLE]))
    return np.sort(rng.choice(n_pool, M, replace=False)), False


def _grams(kernel, param, data, getter, idx):
    """Training Gram matrix on pool points idx with the fixed H2 kernel."""
    from .kernels import fidelity_gram, rbf_gram
    if kernel == "RBF-KRR":
        return rbf_gram(data["X_pool"][idx], None, pool_rbf_gamma(param, data["X_pool"]))
    kind = "zz" if kernel == "QKRR-ZZ" else "angle"
    return fidelity_gram(np.asarray(getter(kind, param, "pool")[idx]))


# ----------------------------------------------------------------------------- measured curves
def h2_task(cfg: dict, dataset: str, d: int, seed: int, Ns, root_str: str) -> dict:
    """All fixed-hyperparameter KRR fits for one (dataset, d, seed): 9 kernels x len(Ns) sizes, true labels."""
    limit_threads(1)
    import pyarrow as pa
    import pyarrow.parquet as pq
    from sklearn.kernel_ridge import KernelRidge
    from .data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from .kernels import StateCache
    from .metrics import auc

    t0 = time.perf_counter()
    out_path = Path(root_str) / f"{dataset}__d{d}__s{seed}.parquet"
    if out_path.exists():
        return {"dataset": dataset, "d": d, "seed": seed, "skipped": True, "seconds": 0.0}
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp, build=False)
    perms = class_permutations(cfg, dataset, d, seed, data["y_pool"])
    alpha = float(cfg["h2"]["alpha"])
    rows = []
    for kernel, param in h2_specs(cfg):
        for N in sorted(Ns):
            idx = training_indices(perms, N)
            y = data["y_pool"][idx].astype(float)
            K = _grams(kernel, param, data, getter, idx)
            Kt = _test_gram(kernel, param, data, getter, idx)
            est = KernelRidge(kernel="precomputed", alpha=alpha).fit(K, y)
            p_tr, p_te = est.predict(K), est.predict(Kt)
            rows.append({"dataset": dataset, "d": d, "seed": seed, "N": N, "kernel": kernel, "param": param,
                         "alpha": alpha, "train_mse": float(np.mean((p_tr - y) ** 2)),
                         "test_mse": float(np.mean((p_te - data["y_test"]) ** 2)),
                         "test_auc": auc(data["y_test"], p_te), "data_fingerprint": fp})
    tmp = out_path.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp)
    tmp.replace(out_path)
    return {"dataset": dataset, "d": d, "seed": seed, "skipped": False, "seconds": time.perf_counter() - t0}


def _test_gram(kernel, param, data, getter, idx):
    """Test x train kernel (rows = full test set, columns = training points idx of the pool)."""
    from .kernels import fidelity_gram, rbf_gram
    if kernel == "RBF-KRR":
        return rbf_gram(data["X_test"], data["X_pool"][idx], pool_rbf_gamma(param, data["X_pool"]))
    kind = "zz" if kernel == "QKRR-ZZ" else "angle"
    return fidelity_gram(np.asarray(getter(kind, param, "test")), np.asarray(getter(kind, param, "pool")[idx]))


# ----------------------------------------------------------------------------- theory table
def h2_theory(cfg: dict, dataset: str, d: int, Ns) -> list[dict]:
    from .data import dataset_fingerprint, load_dataset
    from .kernels import StateCache
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp, build=False)
    idx, train_inside = eigen_sample_indices(cfg, dataset, d, len(data["y_pool"]))
    M = len(idx)
    y = data["y_pool"][idx]
    alpha = float(cfg["h2"]["alpha"])
    rows = []
    for kernel, param in h2_specs(cfg):
        lam, v = spectrum(_grams(kernel, param, data, getter, idx), y)
        for N in sorted(Ns):
            if N >= M:
                continue
            r = eigenlearning(lam, v, N, alpha, M=M if train_inside else None)
            r.update({"dataset": dataset, "d": d, "kernel": kernel, "param": param, "N": N, "alpha": alpha, "M": M,
                      "train_inside_eigen_sample": train_inside,
                      "pred_mse_primary": r["pred_mse_ots"] if train_inside else r["pred_mse_raw"],
                      "top_eig": float(lam[0]), "eff_rank": float(lam.sum() ** 2 / np.sum(lam ** 2)),
                      "data_fingerprint": fp})
            rows.append(r)
    return rows


def run_h2(cfg: dict, n_jobs: int, log=print) -> Path:
    import pandas as pd
    from joblib import Parallel, delayed
    root = path_of(cfg, "results") / "tier1" / "h2_runs"
    root.mkdir(parents=True, exist_ok=True)
    g = cfg["grid"]
    tasks = [(ds, d, s) for ds in g["datasets"] for d in g["d"] for s in range(int(cfg["h2"]["seeds"]))
             if not (root / f"{ds}__d{d}__s{s}.parquet").exists()]
    log(f"[h2] {len(tasks)} (dataset, d, seed) KRR-curve tasks pending")
    t0 = time.perf_counter()
    for i, r in enumerate(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
            delayed(h2_task)(cfg, ds, d, s, g["N"], str(root)) for ds, d, s in tasks), 1):
        if i % 20 == 0 or i == len(tasks):
            log(f"[h2] {i}/{len(tasks)} done ({(time.perf_counter() - t0) / 60:.1f} min)")
    rows = []
    for ds in g["datasets"]:
        for d in g["d"]:
            rows += h2_theory(cfg, ds, d, g["N"])
            log(f"[h2] theory {ds} d={d} done")
    out = path_of(cfg, "results") / "tier1" / "h2_theory.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out
