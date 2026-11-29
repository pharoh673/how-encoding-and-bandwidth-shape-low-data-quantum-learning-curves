"""Follow-up O1 (DECISIONS.md #37): classical models given the explicit ZZ phase features on Ad-hoc (d in {4, 8}).

    python scripts/phase_features.py [--n-jobs 2]

At the generating scale (raw coordinates u = 2x in [0, 2pi], i.e. the ZZ map at gamma = 2) the features are
  phases      : u_i (d) and (pi - u_i)(pi - u_j) for i < j (d(d-1)/2)
  trig_phases : cos and sin of each of those phases
scaled to [0, pi] with the Tier 1 robust min-max fitted on the pool (standardise -> 1st/99th percentile).
The 5 classical models are tuned exactly as in Tier 1 (12 configs, shared folds, pooled OOF AUC, same seeds and N grid).
The MLP keeps its Tier 1 width (8 at d = 4, 10 at d = 8); only its input layer follows the feature count.
-> results/followup/o1_phase_features/runs.parquet, comparison.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import load_followup, out_dir, write_provenance  # noqa: E402


def phase_features(X: np.ndarray, scale: float, kind: str) -> np.ndarray:
    U = scale * np.asarray(X, float)
    d = U.shape[1]
    ph = [U[:, i] for i in range(d)] + [(np.pi - U[:, i]) * (np.pi - U[:, j]) for i, j in combinations(range(d), 2)]
    P = np.stack(ph, axis=1)
    if kind == "phases":
        return P
    if kind == "trig_phases":
        return np.concatenate([np.cos(P), np.sin(P)], axis=1)
    raise KeyError(kind)


def _patch_mlp_input_dim():
    """MLPFamily passes ctx.d (the qubit count, also used for seeds and folds) as the input size; here the input size
    is the feature count, so the MLP initialiser reads it from the data instead (width unchanged)."""
    import qlowdata.models as M
    orig = M.train_mlp

    def train_mlp(X, y, d, h, lr, wd, seed, steps):
        return orig(X, y, int(np.asarray(X).shape[1]), h, lr, wd, seed, steps)

    M.train_mlp = train_mlp


def task(cfg, o1, d, seed, model, kind, out_path):
    from qlowdata.utils import limit_threads
    limit_threads(1)
    _patch_mlp_input_dim()
    import pandas as pd
    import torch
    from qlowdata.data import class_permutations, load_dataset, training_indices
    from qlowdata.preprocess import Preprocessor
    from qlowdata.tuning import RunContext, tune_and_fit
    if Path(out_path).exists():
        return 0
    data = load_dataset(cfg, o1["dataset"], d)
    Fp, Ft = (phase_features(data[k], float(o1["scale"]), kind) for k in ("X_pool", "X_test"))
    pre = Preprocessor("phase_features", Fp.shape[1], percentiles=tuple(cfg["preprocess"]["percentiles"]),
                       target_range=tuple(cfg["preprocess"]["target_range"])).fit(Fp)
    Fp, Ft = pre.transform(Fp), pre.transform(Ft)
    perms = class_permutations(cfg, o1["dataset"], d, seed, data["y_pool"])
    rows = []
    for N in sorted(cfg["grid"]["N"]):
        idx = training_indices(perms, N)
        ctx = RunContext(cfg=cfg, dataset=o1["dataset"], d=d, seed=seed, N=N, X_train=Fp[idx],
                         y_train=data["y_pool"][idx], X_test=Ft, y_test=data["y_test"], train_idx=idx)
        r = tune_and_fit(ctx, model)["row"]
        rows.append({"dataset": o1["dataset"], "d": d, "seed": seed, "N": N, "model": model, "feature_set": kind,
                     "n_features": Fp.shape[1], "test_auc": r["test_auc"], "train_auc": r["train_auc"],
                     "cv_auc_selected": r["cv_auc_selected"], "selected_config_id": r["selected_config_id"],
                     "wall_s": r["wall_time_tuning_s"] + r["wall_time_fit_s"]})
    tmp = Path(str(out_path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return len(rows)


def compare(fcfg, cfg, od, log):
    """Paired per-seed AULC: best classical-on-phase-features vs QSVM-ZZ / QKRR-ZZ (Tier 1 runs)."""
    import pandas as pd
    from qlowdata.followup import aulc
    from qlowdata.utils import PROJECT_ROOT
    o1 = fcfg["o1_phase_features"]
    f = pd.read_parquet(od / "runs.parquet")
    t1 = pd.read_parquet(PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet")
    t1 = t1[(t1.dataset == o1["dataset"]) & (t1.label_mode == "true") & t1.d.isin(o1["d"])]
    Ns = sorted(cfg["grid"]["N"])

    def per_seed(df, keys):
        out = []
        for k, g in df.groupby(keys + ["seed"]):
            g = g.sort_values("N")
            if list(g.N) == Ns:
                out.append(dict(zip(keys + ["seed"], k)) | {"aulc": aulc(g.N, g.test_auc)})
        return pd.DataFrame(out)

    a_f = per_seed(f, ["d", "model", "feature_set"])
    a_q = per_seed(t1[t1.model.isin(["QSVM-ZZ", "QKRR-ZZ", "RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"])],
                   ["d", "model"]).assign(feature_set="tier1_inputs")
    rows = []
    for d in o1["d"]:
        q = a_q[a_q.d == d]
        for qm in ("QSVM-ZZ", "QKRR-ZZ"):
            qa = q[q.model == qm].set_index("seed").aulc
            for (m, fs), g in pd.concat([a_f[a_f.d == d], q[~q.model.str.contains("ZZ")]]).groupby(["model", "feature_set"]):
                ga = g.set_index("seed").aulc
                diff = (ga - qa).dropna()
                rows.append({"d": d, "zz_model": qm, "classical_model": m, "feature_set": fs,
                             "median_aulc_classical": float(ga.median()), "median_aulc_zz": float(qa.median()),
                             "median_paired_diff": float(diff.median()), "n_seeds": int(diff.size)})
    c = pd.DataFrame(rows)
    c.to_csv(od / "comparison.csv", index=False)
    best = c[c.feature_set != "tier1_inputs"].sort_values("median_paired_diff", ascending=False).groupby(["d", "zz_model"]).head(1)
    log("[o1] best classical on phase features vs ZZ kernel:\n" + best.round(4).to_string(index=False))
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--compare-only", action="store_true")
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    o1 = fcfg["o1_phase_features"]
    od = out_dir(fcfg, "o1_phase_features")
    parts = out_dir(fcfg, "o1_phase_features", "parts")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if not a.compare_only:
        import pandas as pd
        from joblib import Parallel, delayed
        cost = {"MLP": 3, "GBDT": 2}
        tasks = [(d, s, m, k) for d in o1["d"] for s in range(int(o1["seeds"])) for m in o1["models"]
                 for k in o1["feature_sets"]]
        tasks.sort(key=lambda t: (-cost.get(t[2], 1), -t[0]))
        t0 = time.perf_counter()
        for i, _ in enumerate(Parallel(n_jobs=a.n_jobs, backend="loky", return_as="generator_unordered")(
                delayed(task)(cfg, o1, d, s, m, k, str(parts / f"d{d}__{m}__{k}__s{s}.parquet")) for d, s, m, k in tasks), 1):
            if i % 25 == 0 or i == len(tasks):
                log(f"[o1] {i}/{len(tasks)} tasks ({(time.perf_counter() - t0) / 60:.1f} min)")
        df = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
        df.to_parquet(od / "runs.parquet", index=False)
        write_provenance(od / "runs_provenance.json", fcfg, {"n_rows": len(df)})
    compare(fcfg, cfg, od, log)


if __name__ == "__main__":
    main()
