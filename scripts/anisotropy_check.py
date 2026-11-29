"""Post-hoc check of the small-gamma mechanism behind the M1 "mixed" branch (NOT registered in DECISIONS.md #37).

    python scripts/anisotropy_check.py [--n-jobs 2]

M1 found that as gamma -> 0 the ZZ kernel approaches the anisotropic Gaussian exp(-gamma^2 Delta^T G Delta) with
G = a I + b 11^T (zz_metric_G.json). If that limit explains the residual ZZ deficit, then
  (i)  ZZ at gamma below the dense grid (2^-8, 2^-7) should not beat its best dense-grid AULC by much, and should
       approach the AULC of a Gaussian kernel with the same anisotropy;
  (ii) the AULC lost by imposing that anisotropy on an otherwise tuned RBF ("metric RBF") should be about the
       residual ZZ - RBF deficit.
Same protocol as the dense curves of M1 (scripts/bandwidth_curves.py): fixed bandwidth, KRR alpha from {1e-4, 1e-2, 1}
by the Tier 1 inner CV, all 8 panels, N = 8 ... 1024, 25 seeds, true labels.
Families:
  zz          gamma in {2^-8, 2^-7}                       (extends the dense grid 2^-6 ... 2)
  rbf         c in {0.001, 0.003}                         (extends the dense grid 0.01 ... 30)
  metric_rbf  c in {0.001, 0.003, 0.01, ..., 30}           RBF on Z = X (I + (b/a) 11^T)^(1/2), gamma_rbf = c / (d Var(Z))
-> results/followup/m1_anisotropy/curves.parquet, best_bandwidth.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import aulc, krr_select_alpha, load_followup, out_dir, shared_folds, write_provenance  # noqa: E402

ZZ_GAMMA = [2.0 ** -8, 2.0 ** -7]
RBF_C_EXTRA = [0.001, 0.003]
METRIC_C = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0]


def metric_sqrt(d: int, G: np.ndarray) -> np.ndarray:
    """(I + beta 11^T)^(1/2) with beta = b / a from G = a I + b 11^T."""
    off = G[~np.eye(d, dtype=bool)].mean()
    a = float(np.diag(G).mean() - off)
    beta = float(off / a)
    return np.eye(d) + (np.sqrt(1 + d * beta) - 1) / d * np.ones((d, d))


def task(cfg, dense, Gs, dataset, d, seed, out_path):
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
    S_half = metric_sqrt(d, np.asarray(Gs[f"d{d}"]["G"]))
    Zp, Zt = data["X_pool"] @ S_half, data["X_test"] @ S_half
    specs = ([("zz", g) for g in ZZ_GAMMA] + [("rbf", c) for c in RBF_C_EXTRA] + [("metric_rbf", c) for c in METRIC_C])
    rows = []
    for kind, bw in specs:
        if kind == "zz":
            Sp = cache.get(data, dataset, d, "zz", bw, "pool", fp, build=False)
            St = np.asarray(cache.get(data, dataset, d, "zz", bw, "test", fp, build=False))
        Xp, Xt = (Zp, Zt) if kind == "metric_rbf" else (data["X_pool"], data["X_test"])
        for N in sorted(cfg["grid"]["N"]):
            idx = training_indices(perms, N)
            y = data["y_pool"][idx]
            if kind == "zz":
                S = np.asarray(Sp[idx])
                K, Kt = fidelity_gram(S), fidelity_gram(St, S)
            else:
                g_rbf = rbf_gamma(bw, Xp[idx])
                K, Kt = rbf_gram(Xp[idx], None, g_rbf), rbf_gram(Xt, Xp[idx], g_rbf)
            folds = shared_folds(cfg, dataset, d, seed, N, y)
            a_sel, cv = krr_select_alpha(K, y, alphas, folds)
            est = KernelRidge(kernel="precomputed", alpha=a_sel).fit(K, y.astype(float))
            rows.append({"dataset": dataset, "d": d, "seed": seed, "N": N, "family": kind, "bandwidth": bw,
                         "alpha_sel": a_sel, "cv_auc_sel": float(np.max(cv)), "train_auc": auc(y, est.predict(K)),
                         "test_auc": auc(data["y_test"], est.predict(Kt))})
    tmp = Path(str(out_path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return len(rows)


def summarise(fcfg, cfg, od, log):
    import pandas as pd
    from qlowdata.utils import PROJECT_ROOT
    Ns = sorted(cfg["grid"]["N"])
    new = pd.read_parquet(od / "curves.parquet")
    old = pd.read_parquet(PROJECT_ROOT / fcfg["results"] / "m1_dense" / "curves.parquet")
    cur = pd.concat([old[old.family.isin(["zz", "rbf"])][new.columns.intersection(old.columns)], new], ignore_index=True)
    per = []
    for (ds, d, fam, bw, s), g in cur.groupby(["dataset", "d", "family", "bandwidth", "seed"]):
        g = g.sort_values("N")
        if list(g.N) == Ns:
            per.append({"dataset": ds, "d": d, "family": fam, "bandwidth": bw, "seed": s, "aulc": aulc(g.N, g.test_auc)})
    per = pd.DataFrame(per)
    med = (per.groupby(["dataset", "d", "family", "bandwidth"]).aulc
           .agg(aulc="median", aulc_q1=lambda x: x.quantile(.25), aulc_q3=lambda x: x.quantile(.75)).reset_index())
    med.to_csv(od / "aulc_by_bandwidth.csv", index=False)
    best = med.loc[med.groupby(["dataset", "d", "family"]).aulc.idxmax()]
    zz_dense = med[(med.family == "zz") & (med.bandwidth >= 2.0 ** -6)]
    zz_dense = zz_dense.loc[zz_dense.groupby(["dataset", "d"]).aulc.idxmax()]
    piv = best.pivot_table(index=["dataset", "d"], columns="family", values="aulc")
    piv["zz_dense_grid_best"] = zz_dense.set_index(["dataset", "d"]).aulc
    piv["zz_minus_rbf"] = piv["zz"] - piv["rbf"]
    piv["metric_minus_rbf"] = piv["metric_rbf"] - piv["rbf"]
    piv["zz_minus_metric"] = piv["zz"] - piv["metric_rbf"]
    piv["zz_gain_below_dense_grid"] = piv["zz"] - piv["zz_dense_grid_best"]
    piv = piv.reset_index()
    piv.to_csv(od / "summary.csv", index=False)
    best.to_csv(od / "best_bandwidth.csv", index=False)
    log("[aniso] best fixed bandwidth per family (descriptive, chosen on test AULC):\n"
        + best.round(4).to_string(index=False) + "\n" + piv.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    od = out_dir(fcfg, "m1_anisotropy")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if not a.summary_only:
        import pandas as pd
        from joblib import Parallel, delayed
        from qlowdata.data import dataset_fingerprint, load_dataset
        from qlowdata.kernels import StateCache
        from qlowdata.utils import PROJECT_ROOT
        dense = fcfg["m1_dense_bandwidth"]
        Gs = json.loads((PROJECT_ROOT / fcfg["results"] / "m1_dense" / "zz_metric_G.json").read_text(encoding="utf-8"))
        parts = out_dir(fcfg, "m1_anisotropy", "parts")
        cache = StateCache(cfg)
        for ds in cfg["grid"]["datasets"]:
            for d in cfg["grid"]["d"]:
                data = load_dataset(cfg, ds, d)
                fp = dataset_fingerprint(cfg, ds, d)
                for g in ZZ_GAMMA:
                    for split in ("pool", "test"):
                        cache.get(data, ds, d, "zz", g, split, fp, build=True)
        tasks = [(ds, d, s) for ds in cfg["grid"]["datasets"] for d in cfg["grid"]["d"] for s in range(int(dense["seeds"]))]
        t0 = time.perf_counter()
        for i, _ in enumerate(Parallel(n_jobs=a.n_jobs, backend="loky", return_as="generator_unordered")(
                delayed(task)(cfg, dense, Gs, ds, d, s, str(parts / f"{ds}__d{d}__s{s}.parquet")) for ds, d, s in tasks), 1):
            if i % 20 == 0 or i == len(tasks):
                log(f"[aniso] {i}/{len(tasks)} tasks ({(time.perf_counter() - t0) / 60:.1f} min)")
        df = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
        df.to_parquet(od / "curves.parquet", index=False)
        write_provenance(od / "curves_provenance.json", fcfg, {"registered": False, "n_rows": len(df)})
    summarise(fcfg, cfg, od, log)


if __name__ == "__main__":
    main()
