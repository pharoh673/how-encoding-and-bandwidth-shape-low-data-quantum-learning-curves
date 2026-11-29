"""Post-hoc check of the VQC-L1 light-cone caveat (DECISIONS.md #38; NOT registered in #37).

    python scripts/light_cone_check.py [--n-jobs 2]

VQC-L1 cannot depend on x_0 (the CNOT ring maps Z_0 to Z_1 ... Z_{d-1}). Part of the H2b depth gain L4 - L1 could
therefore be the value of feature x_0, not of depth. Measure that value with classical models: RBF-SVM and RBF-KRR,
tuned exactly as in Tier 1 (12 configs, shared folds, same seeds and N grid, true labels), on the inputs without x_0
and, as a control, without x_{d-1}. AULC loss = Tier 1 AULC (all features) - AULC without the feature, per seed.
The RunContext keeps d (the qubit count), so seeds and folds are those of the Tier 1 runs.
-> results/followup/light_cone/runs.parquet, feature_drop.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import aulc, load_followup, out_dir, write_provenance  # noqa: E402

MODELS = ["RBF-SVM", "RBF-KRR"]
DROPS = {"drop_x0": 0, "drop_last": -1}


def task(cfg, dataset, d, seed, model, drop, out_path):
    from qlowdata.utils import limit_threads
    limit_threads(1)
    import pandas as pd
    from qlowdata.data import class_permutations, load_dataset, training_indices
    from qlowdata.tuning import RunContext, tune_and_fit
    if Path(out_path).exists():
        return 0
    data = load_dataset(cfg, dataset, d)
    keep = np.delete(np.arange(d), DROPS[drop])
    Xp, Xt = data["X_pool"][:, keep], data["X_test"][:, keep]
    perms = class_permutations(cfg, dataset, d, seed, data["y_pool"])
    rows = []
    for N in sorted(cfg["grid"]["N"]):
        idx = training_indices(perms, N)
        ctx = RunContext(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=Xp[idx], y_train=data["y_pool"][idx],
                         X_test=Xt, y_test=data["y_test"], train_idx=idx)
        r = tune_and_fit(ctx, model)["row"]
        rows.append({"dataset": dataset, "d": d, "seed": seed, "N": N, "model": model, "drop": drop,
                     "test_auc": r["test_auc"], "train_auc": r["train_auc"], "selected_config_id": r["selected_config_id"]})
    tmp = Path(str(out_path) + ".tmp")
    pd.DataFrame(rows).to_parquet(tmp, index=False)
    tmp.replace(out_path)
    return len(rows)


def summarise(fcfg, cfg, od, log):
    import pandas as pd
    from qlowdata.utils import PROJECT_ROOT
    Ns = sorted(cfg["grid"]["N"])
    f = pd.read_parquet(od / "runs.parquet")
    t1 = pd.read_parquet(PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet")
    t1 = t1[(t1.label_mode == "true") & t1.model.isin(MODELS)].assign(drop="none")
    t1["model"] = t1.model.astype(str)
    both = pd.concat([f, t1[f.columns]], ignore_index=True)
    per = []
    for (ds, d, m, dr, s), g in both.groupby(["dataset", "d", "model", "drop", "seed"]):
        g = g.sort_values("N")
        if list(g.N) == Ns:
            per.append({"dataset": ds, "d": d, "model": m, "drop": dr, "seed": s, "aulc": aulc(g.N, g.test_auc)})
    per = pd.DataFrame(per)
    wide = per.pivot_table(index=["dataset", "d", "model", "seed"], columns="drop", values="aulc").reset_index()
    rows = []
    rng = np.random.default_rng(2026)
    for (ds, d, m), g in wide.groupby(["dataset", "d", "model"]):
        for dr in DROPS:
            loss = (g["none"] - g[dr]).dropna().values
            meds = np.median(loss[rng.integers(0, loss.size, (10000, loss.size))], axis=1)
            rows.append({"dataset": ds, "d": d, "model": m, "drop": dr, "median_aulc_all": float(g["none"].median()),
                         "median_aulc_dropped": float(g[dr].median()), "median_loss": float(np.median(loss)),
                         "ci_lo": float(np.quantile(meds, 0.025)), "ci_hi": float(np.quantile(meds, 0.975)),
                         "n_seeds": int(loss.size)})
    out = pd.DataFrame(rows)
    gain = pd.read_csv(PROJECT_ROOT / "results" / "tier1" / "analysis" / "h2_vqc_depth_gain.csv")
    out = out.merge(gain[["d", "dataset", "median_gain_L4_minus_L1"]], on=["d", "dataset"], how="left")
    out.to_csv(od / "feature_drop.csv", index=False)
    log("[light-cone] AULC lost by dropping one feature (RBF models, Tier 1 protocol) vs H2b depth gain:\n"
        + out.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--n-jobs", type=int, default=2)
    ap.add_argument("--summary-only", action="store_true")
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    od = out_dir(fcfg, "light_cone")
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if not a.summary_only:
        import pandas as pd
        from joblib import Parallel, delayed
        parts = out_dir(fcfg, "light_cone", "parts")
        tasks = [(ds, d, s, m, dr) for ds in cfg["grid"]["datasets"] for d in cfg["grid"]["d"]
                 for s in range(int(cfg["grid"]["seeds"]))
                 for m in MODELS for dr in DROPS]
        t0 = time.perf_counter()
        for i, _ in enumerate(Parallel(n_jobs=a.n_jobs, backend="loky", return_as="generator_unordered")(
                delayed(task)(cfg, ds, d, s, m, dr, str(parts / f"{ds}__d{d}__{m}__{dr}__s{s}.parquet"))
                for ds, d, s, m, dr in tasks), 1):
            if i % 50 == 0 or i == len(tasks):
                log(f"[light-cone] {i}/{len(tasks)} tasks ({(time.perf_counter() - t0) / 60:.1f} min)")
        df = pd.concat([pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))], ignore_index=True)
        df.to_parquet(od / "runs.parquet", index=False)
        write_provenance(od / "runs_provenance.json", fcfg, {"registered": False, "n_rows": len(df)})
    summarise(fcfg, cfg, od, log)


if __name__ == "__main__":
    main()
