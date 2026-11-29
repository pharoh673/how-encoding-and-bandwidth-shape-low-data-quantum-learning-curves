"""Follow-up M1 analysis (DECISIONS.md #37): widened-grid kernel rerun + dense fixed-bandwidth curves.

    python scripts/robustness_analysis.py

Reads results/robustness_bandwidth/tier1/runs.parquet (qlowdata.run --config configs/robustness_bandwidth.yaml) and
results/followup/m1_dense/curves.parquet. Writes results/followup/m1_robustness/:
  aulc_per_seed.csv   per-seed AULC (N = 8 ... 1024) of the 6 kernel models on the widened grid
  contrasts.csv       paired AULC contrasts (widened ZZ vs widened RBF, widened vs preregistered, Angle vs RBF, ...)
  branch.json         the registered branch rule applied to the 12 contrasts
  grid_edges.csv      share of runs selecting each end of the widened grids
  dense_aulc.csv      dense fixed-bandwidth curves: median AULC per (panel, family, bandwidth)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import aulc, load_followup, out_dir, write_provenance  # noqa: E402

PANELS_OFF_ADHOC = [(ds, d) for ds in ("hidden_manifold", "magic", "two_curves") for d in (4, 8)]


def boot_ci(x, B=10000, seed=2026, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    rng = np.random.default_rng(seed)
    meds = np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def main(argv=None):
    import argparse
    import pandas as pd
    from qlowdata import analysis as A
    from qlowdata.utils import PROJECT_ROOT, load_config
    ap = argparse.ArgumentParser()
    ap.add_argument("--rb-results", default="results/robustness_bandwidth/tier1")
    ap.add_argument("--out", default="m1_robustness")
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup()
    rcfg = load_config("configs/robustness_bandwidth.yaml")
    od = out_dir(fcfg, a.out)
    rb = A.load_runs(PROJECT_ROOT / a.rb_results)
    A.consolidate(PROJECT_ROOT / a.rb_results)
    t1 = pd.read_parquet(PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet")
    t1 = t1[t1.label_mode == "true"]
    a_rb = A.aulc_table(rb, cfg=rcfg).assign(grid="widened")
    a_t1 = A.aulc_table(t1[t1.model.isin(rb.model.astype(str).unique())], cfg=cfg).assign(grid="preregistered")
    a_all = pd.concat([a_rb, a_t1], ignore_index=True)
    a_all.to_csv(od / "aulc_per_seed.csv", index=False)
    a_cls = A.aulc_table(t1[t1.model.isin(A.CLASSICAL_MODELS)], cfg=cfg)
    best_cls = A.best_classical(a_cls)

    def vec(ds, d, model, grid):
        src = a_cls if grid == "tier1_classical" else a_all[a_all.grid == grid]
        s = src[(src.dataset == ds) & (src.d == d) & (src.model == model)].set_index("seed").aulc
        return s

    rows = []
    specs = [("branch", "QSVM-ZZ", "widened", "RBF-SVM", "widened"), ("branch", "QKRR-ZZ", "widened", "RBF-KRR", "widened"),
             ("zz_gain_from_widening", "QSVM-ZZ", "widened", "QSVM-ZZ", "preregistered"),
             ("zz_gain_from_widening", "QKRR-ZZ", "widened", "QKRR-ZZ", "preregistered"),
             ("rbf_gain_from_widening", "RBF-SVM", "widened", "RBF-SVM", "preregistered"),
             ("rbf_gain_from_widening", "RBF-KRR", "widened", "RBF-KRR", "preregistered"),
             ("angle_vs_rbf_widened", "QSVM-Angle", "widened", "RBF-SVM", "widened"),
             ("angle_vs_rbf_widened", "QKRR-Angle", "widened", "RBF-KRR", "widened"),
             ("zz_vs_angle_widened", "QSVM-ZZ", "widened", "QSVM-Angle", "widened"),
             ("zz_vs_angle_widened", "QKRR-ZZ", "widened", "QKRR-Angle", "widened")]
    for ds in ("hidden_manifold", "two_curves", "adhoc_zz", "magic"):
        for d in (4, 8):
            for fam, ma, ga, mb, gb in specs + [("zz_widened_vs_best_classical", "QSVM-ZZ", "widened",
                                                  best_cls[(ds, d)], "tier1_classical"),
                                                 ("zz_widened_vs_best_classical", "QKRR-ZZ", "widened",
                                                  best_cls[(ds, d)], "tier1_classical")]:
                xa, xb = vec(ds, d, ma, ga), vec(ds, d, mb, gb)
                diff = (xa - xb).dropna()
                lo, hi = boot_ci(diff.values)
                rows.append({"family": fam, "dataset": ds, "d": d, "model_a": ma, "grid_a": ga, "model_b": mb,
                             "grid_b": gb, "median_a": float(xa.median()), "median_b": float(xb.median()),
                             "median_diff": float(diff.median()), "ci_lo": lo, "ci_hi": hi, "n_seeds": int(diff.size),
                             "off_adhoc": (ds, d) in PANELS_OFF_ADHOC})
    c = pd.DataFrame(rows)
    c.to_csv(od / "contrasts.csv", index=False)
    br = c[(c.family == "branch") & c.off_adhoc]
    n_ok = int((br.median_diff >= -0.01).sum())
    n_bad = int((br.median_diff < -0.01).sum())
    branch = "A (collapse)" if n_ok >= 10 else "B (misaligned)" if n_bad >= 10 else "mixed"
    info = {"rule": "DECISIONS.md #37: 12 contrasts (QSVM-ZZ vs RBF-SVM, QKRR-ZZ vs RBF-KRR; widened grid; 6 non-Ad-hoc "
                    "panels); A if median paired AULC difference >= -0.01 in >= 10/12, B if < -0.01 in >= 10/12",
            "n_contrasts": len(br), "n_within_0.01_or_better": n_ok, "n_below_minus_0.01": n_bad, "branch": branch,
            "contrasts": br[["dataset", "d", "model_a", "model_b", "median_diff", "ci_lo", "ci_hi"]].to_dict("records")}
    (od / "branch.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in info.items() if k != "contrasts"}, indent=1))
    print(br[["dataset", "d", "model_a", "median_a", "median_b", "median_diff", "ci_lo", "ci_hi"]].round(4).to_string(index=False))

    # grid edges on the widened grid
    rbt = rb[rb.label_mode == "true"]
    edges = []
    for m, g in rbt.groupby("model", observed=True):
        m = str(m)
        cols = (["hp_gamma"] if m.startswith("Q") else ["hp_rbf_c"]) + (["hp_C"] if "SVM" in m else ["hp_alpha"])
        for col in cols:
            grid = sorted(rcfg["tuning"]["grids"][{"hp_gamma": "gamma", "hp_rbf_c": "rbf_c", "hp_C": "C",
                                                    "hp_alpha": "alpha"}[col]])
            for (ds, d), h in g.groupby(["dataset", "d"]):
                edges.append({"model": m, "param": col[3:], "dataset": ds, "d": d,
                              "share_min": float((h[col] == grid[0]).mean()), "share_max": float((h[col] == grid[-1]).mean()),
                              "share_min_N_ge_256": float((h[h.N >= 256][col] == grid[0]).mean()),
                              "share_max_N_ge_256": float((h[h.N >= 256][col] == grid[-1]).mean())})
    pd.DataFrame(edges).to_csv(od / "grid_edges.csv", index=False)

    # dense fixed-bandwidth curves
    dpath = PROJECT_ROOT / fcfg["results"] / "m1_dense" / "curves.parquet"
    if dpath.exists():
        cur = pd.read_parquet(dpath)
        Ns = sorted(cfg["grid"]["N"])
        per = []
        for (ds, d, fam, bw, s), g in cur.groupby(["dataset", "d", "family", "bandwidth", "seed"]):
            g = g.sort_values("N")
            if list(g.N) == Ns:
                per.append({"dataset": ds, "d": d, "family": fam, "bandwidth": bw, "seed": s, "aulc": aulc(g.N, g.test_auc),
                            "offdiag_mean_N256": float(g[g.N == 256].offdiag_mean.iloc[0])})
        per = pd.DataFrame(per)
        dense = (per.groupby(["dataset", "d", "family", "bandwidth"])
                 .agg(aulc_median=("aulc", "median"), aulc_q1=("aulc", lambda s: s.quantile(.25)),
                      aulc_q3=("aulc", lambda s: s.quantile(.75)), offdiag_mean_N256=("offdiag_mean_N256", "median"))
                 .reset_index())
        dense.to_csv(od / "dense_aulc.csv", index=False)
        best = dense.loc[dense.groupby(["dataset", "d", "family"]).aulc_median.idxmax()]
        piv = best.pivot_table(index=["dataset", "d"], columns="family", values="aulc_median")
        piv["zz_minus_rbf"] = piv["zz"] - piv["rbf"]
        piv["angle_minus_rbf"] = piv["angle"] - piv["rbf"]
        best.to_csv(od / "dense_best_bandwidth.csv", index=False)
        print("dense curves, best fixed bandwidth per family (descriptive, chosen on test AULC):")
        print(best[["dataset", "d", "family", "bandwidth", "aulc_median"]].round(4).to_string(index=False))
        print(piv.round(4).to_string())
    write_provenance(od / "provenance.json", fcfg)


if __name__ == "__main__":
    main()
