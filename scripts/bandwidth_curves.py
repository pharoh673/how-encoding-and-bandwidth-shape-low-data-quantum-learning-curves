"""Follow-up M1b (DECISIONS.md #37): dense fixed-bandwidth KRR curves and the small-gamma analysis of the ZZ map.

    python scripts/bandwidth_curves.py [--part curves|smallgamma|all] [--n-jobs 2]

curves     : KRR with alpha chosen by the Tier 1 inner CV (shared folds, pooled OOF AUC) from {1e-4, 1e-2, 1} at each
             fixed bandwidth: ZZ and Angle at gamma = 2^-6 ... 2^1, RBF at c = 0.01 ... 30 (gamma_rbf = c / (d Var)).
             All 8 panels, N = 8 ... 1024, 25 seeds, true labels.  -> results/followup/m1_dense/curves.parquet
smallgamma : with u = gamma x the ZZ pair phases are (pi - u_i)(pi - u_j) = pi^2 - pi (u_i + u_j) + u_i u_j, so to first
             order the state moves along x-independent generators around the fixed state Phi(0) and
             K(x, x') = 1 - gamma^2 (x - x')^T G (x - x') + O(gamma^3), G = Fubini-Study metric of Phi at u = 0.
             Compares the exact ZZ kernel with exp(-gamma^2 Delta^T G Delta) and with the best isotropic RBF on 500 pool
             points.  -> results/followup/m1_dense/zz_small_gamma.csv, zz_metric_G.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import (krr_select_alpha, load_followup, out_dir, shared_folds,  # noqa: E402
                               write_provenance)


def curves_task(cfg, dense, dataset, d, seed, out_path):
    from qlowdata.utils import limit_threads
    limit_threads(1)
    import pandas as pd
    from sklearn.kernel_ridge import KernelRidge
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from qlowdata.kernels import StateCache, fidelity_gram, rbf_gamma, rbf_gram
    from qlowdata.metrics import auc
    if Path(out_path).exists():
        return 0
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    perms = class_permutations(cfg, dataset, d, seed, data["y_pool"])
    alphas = [float(a) for a in dense["alpha"]]
    specs = ([("zz", float(g)) for g in dense["gamma"]] + [("angle", float(g)) for g in dense["gamma"]]
             + [("rbf", float(c)) for c in dense["rbf_c"]])
    rows = []
    for kind, bw in specs:
        if kind != "rbf":
            Sp = cache.get(data, dataset, d, kind, bw, "pool", fp, build=False)
            St = np.asarray(cache.get(data, dataset, d, kind, bw, "test", fp, build=False))
        for N in sorted(cfg["grid"]["N"]):
            idx = training_indices(perms, N)
            y = data["y_pool"][idx]
            if kind == "rbf":
                g_rbf = rbf_gamma(bw, data["X_pool"][idx])
                K = rbf_gram(data["X_pool"][idx], None, g_rbf)
                Kt = rbf_gram(data["X_test"], data["X_pool"][idx], g_rbf)
            else:
                S = np.asarray(Sp[idx])
                K, Kt = fidelity_gram(S), fidelity_gram(St, S)
            folds = shared_folds(cfg, dataset, d, seed, N, y)
            a_sel, cv = krr_select_alpha(K, y, alphas, folds)
            est = KernelRidge(kernel="precomputed", alpha=a_sel).fit(K, y.astype(float))
            rows.append({"dataset": dataset, "d": d, "seed": seed, "N": N, "family": kind, "bandwidth": bw,
                         "alpha_sel": a_sel, "cv_auc_sel": float(np.max(cv)), "train_auc": auc(y, est.predict(K)),
                         "test_auc": auc(data["y_test"], est.predict(Kt)),
                         "offdiag_mean": float((K.sum() - np.trace(K)) / (N * (N - 1)))})
    tmp = Path(str(out_path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return len(rows)


def part_curves(fcfg, cfg, n_jobs, log):
    import pandas as pd
    from joblib import Parallel, delayed
    from qlowdata.data import dataset_fingerprint, load_dataset
    from qlowdata.kernels import StateCache
    dense = fcfg["m1_dense_bandwidth"]
    od = out_dir(fcfg, "m1_dense")
    parts = out_dir(fcfg, "m1_dense", "parts")
    cache = StateCache(cfg)
    t0 = time.perf_counter()
    for ds in cfg["grid"]["datasets"]:
        for d in cfg["grid"]["d"]:
            data = load_dataset(cfg, ds, d)
            fp = dataset_fingerprint(cfg, ds, d)
            for kind in ("zz", "angle"):
                for g in dense["gamma"]:
                    for split in ("pool", "test"):
                        cache.get(data, ds, d, kind, float(g), split, fp, build=True)
    log(f"[m1-dense] statevector caches ready ({time.perf_counter() - t0:.0f}s)")
    tasks = [(ds, d, s) for ds in cfg["grid"]["datasets"] for d in cfg["grid"]["d"] for s in range(int(dense["seeds"]))]
    t0 = time.perf_counter()
    for i, _ in enumerate(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
            delayed(curves_task)(cfg, dense, ds, d, s, str(parts / f"{ds}__d{d}__s{s}.parquet")) for ds, d, s in tasks), 1):
        if i % 20 == 0 or i == len(tasks):
            log(f"[m1-dense] {i}/{len(tasks)} tasks ({(time.perf_counter() - t0) / 60:.1f} min)")
    df = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
    df.to_parquet(od / "curves.parquet", index=False)
    write_provenance(od / "curves_provenance.json", fcfg, {"n_rows": len(df)})
    log(f"[m1-dense] wrote {od / 'curves.parquet'} ({len(df)} rows)")


# ----------------------------------------------------------------------------- small-gamma analysis of the ZZ map
def fubini_study_metric(d: int, reps: int, h: float) -> np.ndarray:
    """G_ij = Re[<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>] of the ZZ state at u = 0 (central differences)."""
    from qlowdata.embeddings import statevectors
    E = np.eye(d)
    U = np.vstack([np.zeros(d)] + [h * E[i] for i in range(d)] + [-h * E[i] for i in range(d)])
    S = statevectors("zz", U, gamma=1.0, reps=reps)
    psi = S[0]
    D = (S[1:d + 1] - S[d + 1:]) / (2 * h)                       # rows: d_i psi
    A = D.conj() @ D.T                                           # <d_i psi | d_j psi>
    b = D.conj() @ psi                                           # <d_i psi | psi>
    return np.real(A - np.outer(b, b.conj()))


def part_smallgamma(fcfg, cfg, log):
    import pandas as pd
    from qlowdata.data import load_dataset
    from qlowdata.embeddings import statevectors
    from qlowdata.kernels import fidelity_gram
    sg = fcfg["m1_dense_bandwidth"]["zz_small_gamma"]
    od = out_dir(fcfg, "m1_dense")
    reps = int(cfg["embeddings"]["zz_reps"])
    rows, metrics = [], {}
    gammas = sorted(set([float(g) for g in fcfg["m1_dense_bandwidth"]["gamma"]] + [2.0 ** -8, 2.0 ** -7]))
    for d in cfg["grid"]["d"]:
        G = fubini_study_metric(d, reps, float(sg["fd_step"]))
        w = np.linalg.eigvalsh(G)
        metrics[f"d{d}"] = {"G": G.tolist(), "eigenvalues": w.tolist(), "trace": float(np.trace(G)),
                            "offdiag_over_diag": float(np.abs(G - np.diag(np.diag(G))).sum() / np.abs(np.diag(G)).sum())}
        for ds in cfg["grid"]["datasets"]:
            data = load_dataset(cfg, ds, d)
            rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], 37, d]))
            X = data["X_pool"][np.sort(rng.choice(len(data["y_pool"]), int(sg["n_points"]), replace=False))]
            diff = X[:, None, :] - X[None, :, :]
            Q = np.einsum("abi,ij,abj->ab", diff, G, diff)          # Delta^T G Delta
            R2 = (diff ** 2).sum(-1)                                 # |Delta|^2
            iu = np.triu_indices(len(X), 1)
            for g in gammas:
                K = fidelity_gram(statevectors("zz", X, gamma=g, reps=reps))
                KG = np.exp(-g * g * Q)
                dev = 1.0 - K[iu]
                # best isotropic RBF exp(-s |Delta|^2): least squares on -log K over the off-diagonal pairs
                y = -np.log(np.clip(K[iu], 1e-300, None))
                s = float(np.dot(y, R2[iu]) / np.dot(R2[iu], R2[iu]))
                KR = np.exp(-s * R2)
                rows.append({"dataset": ds, "d": d, "gamma": g,
                             "mean_1_minus_K": float(dev.mean()),
                             "rel_err_metric_gaussian": float(np.linalg.norm(K[iu] - KG[iu]) / np.linalg.norm(dev)),
                             "max_abs_err_metric_gaussian": float(np.abs(K[iu] - KG[iu]).max()),
                             "rel_err_best_isotropic_rbf": float(np.linalg.norm(K[iu] - KR[iu]) / np.linalg.norm(dev)),
                             "corr_K_vs_metric_gaussian": float(np.corrcoef(K[iu], KG[iu])[0, 1])})
            log(f"[m1-smallgamma] d={d} {ds} done")
    pd.DataFrame(rows).to_csv(od / "zz_small_gamma.csv", index=False)
    (od / "zz_metric_G.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    write_provenance(od / "smallgamma_provenance.json", fcfg)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--part", default="all", choices=["curves", "smallgamma", "all"])
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.part in ("smallgamma", "all"):
        part_smallgamma(fcfg, cfg, log)
    if a.part in ("curves", "all"):
        part_curves(fcfg, cfg, a.n_jobs, log)


if __name__ == "__main__":
    main()
