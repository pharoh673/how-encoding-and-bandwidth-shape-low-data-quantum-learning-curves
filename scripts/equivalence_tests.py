"""Follow-up M5 (DECISIONS.md #37): TOST equivalence tests and per-N tables on the Tier 1 runs.

    python scripts/equivalence_tests.py

TOST, margin 0.01 AULC, on per-seed AULC (VQC at d = 8 on the common range N <= 512, Amendment 1):
  angle_vs_rbf : QSVM-Angle vs RBF-SVM, QKRR-Angle vs RBF-KRR       (16 contrasts, Holm)
  angle_vs_vqc : QSVM-Angle vs VQC-L4, QKRR-Angle vs VQC-L4         (16 contrasts, Holm)
Two one-sided Wilcoxon signed-rank tests (H0: diff <= -margin; H0: diff >= +margin), p_TOST = max; equivalence if the
Holm-adjusted p_TOST < 0.05. 90 % percentile-bootstrap CI of the median difference.
Per-N tables: median test AUC with 95 % bootstrap CI for every model, panel and N; paired per-N differences for the
same contrasts (median, 95 % CI, Wilcoxon p; descriptive).
-> results/followup/m5_equivalence/{tost.csv, per_N_auc.csv, per_N_contrasts.csv}
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import load_followup, out_dir, write_provenance  # noqa: E402


def boot_ci(x, rng, B, level):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    meds = np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def tost_wilcoxon(diff, margin):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    p_lo = wilcoxon(diff + margin, alternative="greater").pvalue          # H0: median <= -margin
    p_hi = wilcoxon(diff - margin, alternative="less").pvalue             # H0: median >= +margin
    return float(p_lo), float(p_hi), float(max(p_lo, p_hi))


def main():
    import pandas as pd
    from scipy.stats import wilcoxon
    from qlowdata import analysis as A
    from qlowdata.utils import PROJECT_ROOT
    fcfg, cfg = load_followup()
    m5 = fcfg["m5_equivalence"]
    od = out_dir(fcfg, "m5_equivalence")
    df_all = pd.read_parquet(PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet")
    df_all["model"] = pd.Categorical(df_all.model, categories=A.MODELS, ordered=True)
    df, _ = A.split_budget(df_all, cfg)
    aul = A.aulc_table(df, cfg=cfg)
    pair = A.PairAULC(aul, df, cfg)
    rng = np.random.default_rng(int(m5["bootstrap_seed"]))
    rows = []
    for fam, pairs in m5["contrasts"].items():
        for ma, mb in pairs:
            for ds, d in pair.panels():
                xa, xb, nmax = pair(ds, d, ma, mb)
                diff = (xa - xb).dropna().values
                p_lo, p_hi, p = tost_wilcoxon(diff, float(m5["margin"]))
                lo, hi = boot_ci(diff, rng, int(m5["n_bootstrap"]), float(m5["ci_level"]))
                rows.append({"family": fam, "dataset": ds, "d": d, "model_a": ma, "model_b": mb, "N_max_aulc": nmax,
                             "n_seeds": diff.size, "median_diff": float(np.median(diff)), "ci90_lo": lo, "ci90_hi": hi,
                             "p_lower": p_lo, "p_upper": p_hi, "p_tost": p})
    t = pd.DataFrame(rows)
    t["p_tost_holm"] = np.nan
    for fam, idx in t.groupby("family").groups.items():
        t.loc[idx, "p_tost_holm"] = A.holm(t.loc[idx, "p_tost"].values)
    t["equivalent"] = t.p_tost_holm < float(m5["alpha_level"])
    t["ci90_within_margin"] = (t.ci90_lo > -float(m5["margin"])) & (t.ci90_hi < float(m5["margin"]))
    t.to_csv(od / "tost.csv", index=False)
    print(t.groupby(["family", "model_a", "model_b"]).equivalent.agg(["sum", "count"]).to_string())
    print(t[["family", "dataset", "d", "model_a", "model_b", "median_diff", "ci90_lo", "ci90_hi", "p_tost_holm",
             "equivalent"]].round(4).to_string(index=False))

    # per-N tables
    tr = df[df.label_mode == "true"]
    rng2 = np.random.default_rng(int(m5["bootstrap_seed"]) + 1)
    rows = []
    for (ds, d, m, N), g in tr.groupby(["dataset", "d", "model", "N"], observed=True):
        lo, hi = boot_ci(g.test_auc.values, rng2, 2000, 0.95)
        rows.append({"dataset": ds, "d": d, "model": str(m), "N": N, "test_auc_median": float(g.test_auc.median()),
                     "ci95_lo": lo, "ci95_hi": hi, "n_seeds": g.seed.nunique()})
    pd.DataFrame(rows).to_csv(od / "per_N_auc.csv", index=False)
    rows = []
    wide = tr.pivot_table(index=["dataset", "d", "N", "seed"], columns="model", values="test_auc", observed=True)
    for fam, pairs in m5["contrasts"].items():
        for ma, mb in pairs:
            for (ds, d, N), g in wide.groupby(level=[0, 1, 2]):
                if ma not in g or mb not in g:
                    continue
                diff = (g[ma] - g[mb]).dropna().values
                if diff.size == 0:
                    continue
                lo, hi = boot_ci(diff, rng2, 2000, 0.95)
                p = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
                rows.append({"family": fam, "dataset": ds, "d": d, "N": N, "model_a": ma, "model_b": mb,
                             "median_diff": float(np.median(diff)), "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": p,
                             "n_seeds": diff.size})
    pd.DataFrame(rows).to_csv(od / "per_N_contrasts.csv", index=False)
    write_provenance(od / "provenance.json", fcfg)


if __name__ == "__main__":
    main()
