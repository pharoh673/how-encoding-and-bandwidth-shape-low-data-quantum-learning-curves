"""Follow-up M4 (DECISIONS.md #37): location of the double-descent peak of fixed-alpha KRR.

    python scripts/double_descent.py [--part data|measure|theory|summary|all] [--n-jobs 2]

Fixed alpha = 0.01 KRR with QKRR-ZZ and QKRR-Angle at gamma in {0.5, 1, 2} and RBF-KRR at c in {0.3, 1, 3} (pool-variance
bandwidth, as in H2), all 4 datasets, d in {3, 4, 5}, 25 seeds, dense N around the rank bounds 4^d (ZZ) and 3^d (Angle).
d = 4 reuses the Tier 1 data; d = 3 (pool 2,000) and d = 5 (synthetic pool 4,000) are generated with the Tier 1 seed
pattern into data/followup/m4_d{d}/. Eigenlearning theory on the synthetic pool (OTS) or 4,000 MAGIC pool points (raw).
Predictions P1-P3 are scored in summary.csv.
-> results/followup/m4_double_descent/{measured.parquet, theory.csv, curves.csv, summary.csv}
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import (data_cfg, ensure_dataset, load_followup, out_dir, training_indices_any,  # noqa: E402
                               write_provenance)

DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]


def cfg_for(base_cfg: dict, m4: dict, d: int) -> dict:
    if d == 4:
        return base_cfg
    return data_cfg(base_cfg, d, tag=f"m4_d{d}", pool_size=int(m4["synthetic_pool_size"][d]),
                    test_size=int(m4["synthetic_test_size"]))


def specs(m4: dict):
    return ([("QKRR-ZZ", float(g)) for g in m4["zz_gamma"]] + [("QKRR-Angle", float(g)) for g in m4["angle_gamma"]]
            + [("RBF-KRR", float(c)) for c in m4["rbf_c"]])


def n_grid(m4: dict, d: int):
    return sorted(set(int(n) for n in m4["N"]) | (set(int(n) for n in m4["N_extra_d5"]) if d == 5 else set()))


def part_data(fcfg, base, log):
    from qlowdata.data import dataset_fingerprint
    from qlowdata.kernels import StateCache
    m4 = fcfg["m4_double_descent"]
    for d in m4["d"]:
        cfg = cfg_for(base, m4, d)
        for ds in DATASETS:
            data = ensure_dataset(cfg, ds, d, log)
            fp = dataset_fingerprint(cfg, ds, d)
            cache = StateCache(cfg)
            for kernel, g in specs(m4):
                if kernel == "RBF-KRR":
                    continue
                for split in ("pool", "test"):
                    cache.get(data, ds, d, "zz" if kernel == "QKRR-ZZ" else "angle", g, split, fp, build=True)
            log(f"[m4-data] d={d} {ds}: pool {len(data['y_pool'])}, test {len(data['y_test'])}")


def measure_task(cfg, m4, dataset, d, seed, out_path):
    from qlowdata.utils import limit_threads
    limit_threads(1)
    import pandas as pd
    from sklearn.kernel_ridge import KernelRidge
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset
    from qlowdata.h2 import pool_rbf_gamma
    from qlowdata.kernels import StateCache, fidelity_gram, rbf_gram
    from qlowdata.metrics import auc
    if Path(out_path).exists():
        return 0
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    perms = class_permutations(cfg, dataset, d, seed, data["y_pool"])
    alpha = float(m4["alpha"])
    yt = data["y_test"].astype(float)
    rows = []
    for kernel, p in specs(m4):
        if kernel != "RBF-KRR":
            kind = "zz" if kernel == "QKRR-ZZ" else "angle"
            Sp = cache.get(data, dataset, d, kind, p, "pool", fp, build=False)
            St = np.asarray(cache.get(data, dataset, d, kind, p, "test", fp, build=False))
        else:
            g_rbf = pool_rbf_gamma(p, data["X_pool"])
        for N in n_grid(m4, d):
            idx = training_indices_any(perms, N)
            y = data["y_pool"][idx].astype(float)
            if kernel == "RBF-KRR":
                K = rbf_gram(data["X_pool"][idx], None, g_rbf)
                Kt = rbf_gram(data["X_test"], data["X_pool"][idx], g_rbf)
            else:
                S = np.asarray(Sp[idx])
                K, Kt = fidelity_gram(S), fidelity_gram(St, S)
            est = KernelRidge(kernel="precomputed", alpha=alpha).fit(K, y)
            ptr, pte = est.predict(K), est.predict(Kt)
            rows.append({"dataset": dataset, "d": d, "seed": seed, "N": N, "kernel": kernel, "param": p,
                         "train_mse": float(np.mean((ptr - y) ** 2)), "test_mse": float(np.mean((pte - yt) ** 2)),
                         "test_auc": auc(data["y_test"], pte), "n_pool": len(data["y_pool"])})
    tmp = Path(str(out_path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return len(rows)


def part_measure(fcfg, base, n_jobs, log):
    import pandas as pd
    from joblib import Parallel, delayed
    m4 = fcfg["m4_double_descent"]
    od = out_dir(fcfg, "m4_double_descent")
    parts = out_dir(fcfg, "m4_double_descent", "parts")
    tasks = [(d, ds, s) for d in m4["d"] for ds in DATASETS for s in range(int(m4["seeds"]))]
    tasks.sort(key=lambda t: -t[0])                                   # d = 5 (largest N) first
    t0 = time.perf_counter()
    for i, _ in enumerate(Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
            delayed(measure_task)(cfg_for(base, m4, d), m4, ds, d, s, str(parts / f"{ds}__d{d}__s{s}.parquet"))
            for d, ds, s in tasks), 1):
        if i % 25 == 0 or i == len(tasks):
            log(f"[m4] {i}/{len(tasks)} tasks ({(time.perf_counter() - t0) / 60:.1f} min)")
    df = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
    df.to_parquet(od / "measured.parquet", index=False)
    write_provenance(od / "measured_provenance.json", fcfg, {"n_rows": len(df)})


def part_theory(fcfg, base, log):
    import pandas as pd
    from qlowdata.data import dataset_fingerprint, load_dataset
    from qlowdata.h2 import _grams, eigenlearning, spectrum
    from qlowdata.kernels import StateCache
    m4 = fcfg["m4_double_descent"]
    od = out_dir(fcfg, "m4_double_descent")
    alpha = float(m4["alpha"])
    rows = []
    for d in m4["d"]:
        cfg = cfg_for(base, m4, d)
        for ds in DATASETS:
            data = load_dataset(cfg, ds, d)
            fp = dataset_fingerprint(cfg, ds, d)
            cache = StateCache(cfg)
            getter = lambda kind, gamma, split: cache.get(data, ds, d, kind, gamma, split, fp, build=False)
            n_pool = len(data["y_pool"])
            M_max = int(m4["magic_eigen_sample_size"])
            if n_pool <= M_max:
                idx, inside = np.arange(n_pool), True
            else:
                rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], 3, d, 4403]))
                idx, inside = np.sort(rng.choice(n_pool, M_max, replace=False)), False
            M = len(idx)
            for kernel, p in specs(m4):
                t = time.perf_counter()
                lam, v = spectrum(_grams(kernel, p, data, getter, idx), data["y_pool"][idx])
                for N in n_grid(m4, d):
                    if N >= M:
                        continue
                    r = eigenlearning(lam, v, N, alpha, M=M if inside else None)
                    rows.append({"dataset": ds, "d": d, "kernel": kernel, "param": p, "N": N, "M": M,
                                 "pred_mse": r["pred_mse_ots"] if inside else r["pred_mse_raw"],
                                 "pred_mse_raw": r["pred_mse_raw"], "kappa": r["kappa"], "E0": r["E0"],
                                 "eff_rank": float(lam.sum() ** 2 / np.sum(lam ** 2)),
                                 "n_eig_above_1e-6": int(np.sum(lam > 1e-6 * lam[0]))})
                log(f"[m4-theory] d={d} {ds} {kernel} {p} (M={M}, {time.perf_counter() - t:.0f}s)")
    pd.DataFrame(rows).to_csv(od / "theory.csv", index=False)
    write_provenance(od / "theory_provenance.json", fcfg)


def part_summary(fcfg, log):
    import pandas as pd
    m4 = fcfg["m4_double_descent"]
    od = out_dir(fcfg, "m4_double_descent")
    meas = pd.read_parquet(od / "measured.parquet")
    cur = (meas.groupby(["dataset", "d", "kernel", "param", "N"])
           .agg(test_mse_mean=("test_mse", "mean"), test_mse_sem=("test_mse", lambda s: s.std(ddof=1) / np.sqrt(len(s))),
                train_mse_mean=("train_mse", "mean"), test_auc_median=("test_auc", "median"), n_seeds=("seed", "nunique"))
           .reset_index())
    if (od / "theory.csv").exists():
        th = pd.read_csv(od / "theory.csv")
        cur = cur.merge(th[["dataset", "d", "kernel", "param", "N", "pred_mse"]], on=["dataset", "d", "kernel", "param", "N"],
                        how="left")
    cur.to_csv(od / "curves.csv", index=False)
    rows = []
    for (ds, d, k, p), g in cur.groupby(["dataset", "d", "kernel", "param"]):
        g = g.sort_values("N")
        n_meas = int(g.loc[g.test_mse_mean.idxmax(), "N"])
        n_th = int(g.loc[g.pred_mse.idxmax(), "N"]) if "pred_mse" in g and g.pred_mse.notna().any() else np.nan
        r = {"dataset": ds, "d": d, "kernel": k, "param": p, "argmax_N_measured": n_meas, "argmax_N_theory": n_th,
             "peak_mse": float(g.test_mse_mean.max()), "rank_bound_4d": 4 ** d, "rank_bound_3d": 3 ** d}
        if k == "QKRR-ZZ" and p in (1.0, 2.0) and not (ds == "adhoc_zz" and p == 2.0):
            r["prediction"], r["met"] = "P1: argmax = 4^d", n_meas == 4 ** d
        elif k == "QKRR-ZZ" and ds == "adhoc_zz" and p == 2.0:
            r["prediction"], r["met"] = "P1 (oracle): no interior peak", bool(n_meas == g.N.min())
        elif k == "QKRR-Angle":
            r["prediction"], r["met"] = "P2: argmax <= 3^d", n_meas <= 3 ** d
        elif k == "RBF-KRR":
            r["prediction"], r["met"] = "P3: argmax != 4^d", n_meas != 4 ** d
        else:
            r["prediction"], r["met"] = "", np.nan
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(od / "summary.csv", index=False)
    log(s.to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--part", default="all", choices=["data", "measure", "theory", "summary", "all"])
    ap.add_argument("--n-jobs", type=int, default=2)
    a = ap.parse_args(argv)
    fcfg, base = load_followup(a.config)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.part in ("data", "all"):
        part_data(fcfg, base, log)
    if a.part in ("measure", "all"):
        part_measure(fcfg, base, a.n_jobs, log)
    if a.part in ("theory", "all"):
        part_theory(fcfg, base, log)
    if a.part in ("summary", "all"):
        part_summary(fcfg, log)


if __name__ == "__main__":
    main()
