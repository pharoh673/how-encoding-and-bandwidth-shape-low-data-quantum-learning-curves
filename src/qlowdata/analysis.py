"""Scripted analysis (Section 4). Reads runs.parquet (+ the H2 and geometric outputs) only.

    python -m qlowdata.analysis --results results/tier1 --out figures/tier1          # full analysis
    python -m qlowdata.analysis --results results/smoke --out figures/smoke --basic  # learning curves + tables

Tables (CSV) go to <results>/analysis/, figures (PDF + PNG) to --out. The decision rules applied in
`verdicts()` are the ones fixed in PREREGISTRATION.md.

Compute-budget amendment (configs/compute_budget.yaml, DECISIONS.md #35): runs outside the capped grid (VQC at
d = 8, N > 512) are left out of every analysis and listed in analysis/outside_budget_runs.csv; a capped model's
AULC runs over N <= cap, and two models with different N ranges are compared on their common range. A
sensitivity analysis with every model truncated at the cap is written to analysis/sensitivity_N_le_<cap>/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import (MODELS, PROJECT_ROOT, QUANTUM_MODELS, budget_caps, in_caps, load_config, to_jsonable,
                    without_budget)

CLASSICAL_MODELS = ["RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"]
KERNEL_MODELS = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"]
DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]
DATASET_LABEL = {"hidden_manifold": "Hidden Manifold", "two_curves": "Two Curves", "adhoc_zz": "Ad-hoc ZZ",
                 "magic": "MAGIC"}
H1_PAIRS = [(q, v) for q in ("QSVM-ZZ", "QSVM-Angle") for v in ("VQC-L1", "VQC-L4")]
# Quantum kernels: blue/purple; VQC: warm, dashed; classical: greens / greys, dotted.
STYLE = {
    "QSVM-ZZ": ("#1f4e9c", "-", "o"), "QKRR-ZZ": ("#4f86d6", "-", "s"),
    "QSVM-Angle": ("#7a3fa0", "-", "o"), "QKRR-Angle": ("#b07fd1", "-", "s"),
    "VQC-L1": ("#c4452c", "--", "^"), "VQC-L4": ("#e8893a", "--", "v"),
    "RBF-SVM": ("#2e7d4f", "-", "o"), "RBF-KRR": ("#6bb38a", "-", "s"),
    "GBDT": ("#6b6b6b", ":", "D"), "MLP": ("#a08a3c", ":", "P"), "LogReg": ("#9e9e9e", ":", "x"),
}


# ============================================================================= loading
def load_runs(results: Path) -> pd.DataFrame:
    import pyarrow.dataset as pads
    results = Path(results)
    src = results / "runs.parquet" if (results / "runs.parquet").exists() else results
    df = pads.dataset(src, format="parquet").to_table().to_pandas()
    df["model"] = pd.Categorical(df["model"], categories=MODELS, ordered=True)
    return df.sort_values(["dataset", "d", "model", "N", "seed", "label_mode"]).reset_index(drop=True)


def split_budget(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(runs inside the compute-budget grid, runs outside it). Without an amendment everything is inside."""
    caps = budget_caps(cfg)
    if not caps or df.empty:
        return df, df.iloc[0:0]
    keep = np.array([in_caps(caps, m, d, n) for m, d, n in zip(df.model.astype(str), df.d, df.N)], dtype=bool)
    return df[keep].reset_index(drop=True), df[~keep].reset_index(drop=True)


def outside_budget_table(df_out: pd.DataFrame) -> pd.DataFrame:
    """Runs finished before the compute-budget amendment that lie outside the capped grid (descriptive only)."""
    if df_out.empty:
        return pd.DataFrame()
    return (df_out.groupby(["dataset", "d", "model", "N", "label_mode"], observed=True)
            .agg(n_seeds=("seed", "nunique"), seeds=("seed", lambda s: " ".join(map(str, sorted(s)))),
                 test_auc_median=("test_auc", "median"), train_auc_median=("train_auc", "median"))
            .reset_index())


def consolidate(results: Path) -> Path:
    """One parquet file with every run (convenient for sharing; the part files stay the source of truth)."""
    df = load_runs(results)
    out = Path(results) / "runs_all.parquet"
    df.assign(model=df.model.astype(str)).to_parquet(out, index=False)
    return out


def panels(df: pd.DataFrame) -> list[tuple[str, int]]:
    return [(ds, int(d)) for ds in DATASETS for d in sorted(df.d.unique()) if ((df.dataset == ds) & (df.d == d)).any()]


def _save(fig, out: Path, name: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.spines.top": False, "axes.spines.right": False})
    return plt


# ============================================================================= statistics helpers
def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    pv = p[ok]
    m = pv.size
    if m == 0:
        return out
    order = np.argsort(pv)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * pv[i])
        adj[i] = min(1.0, run)
    out[ok] = adj
    return out


def boot_median_ci(x: np.ndarray, B: int, rng: np.random.Generator, level: float = 0.95) -> tuple[float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    meds = np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def wilcoxon_p(diff: np.ndarray) -> tuple[float, float]:
    from scipy.stats import wilcoxon
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0 or np.all(diff == 0):
        return (np.nan, 1.0)
    res = wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


# ============================================================================= AULC
def aulc_table(df: pd.DataFrame, max_N: int | None = None, cfg: dict | None = None) -> pd.DataFrame:
    """AULC per (dataset, d, model, seed): trapezoid of test AUC over log2 N, divided by the log2 N range.

    With cfg the expected N values are the config grid (N <= max_N) restricted by the compute-budget caps, so a
    capped model's AULC runs over N <= cap ('N_max'); a seed missing any expected N gets NaN."""
    t = df[df.label_mode == "true"]
    if max_N is not None:
        t = t[t.N <= max_N]
    if cfg is not None:
        allN = np.array(sorted(n for n in cfg["grid"]["N"] if max_N is None or n <= max_N))
    else:
        allN = np.sort(t.N.unique())
    caps = budget_caps(cfg) if cfg is not None else []
    rows = []
    for (ds, d, m, s), g in t.groupby(["dataset", "d", "model", "seed"], observed=True):
        g = g.sort_values("N")
        expN = np.array([n for n in allN if in_caps(caps, str(m), int(d), n)])
        if len(expN) < 2 or not np.array_equal(g.N.values, expN):
            val = np.nan
        else:
            x = np.log2(g.N.values.astype(float))
            val = float(np.trapezoid(g.test_auc.values, x) / (x[-1] - x[0]))
        rows.append({"dataset": ds, "d": int(d), "model": str(m), "seed": int(s),
                     "N_max": int(expN[-1]) if len(expN) else np.nan, "aulc": val})
    return pd.DataFrame(rows)


class PairAULC:
    """Per-seed AULC of two models of one panel on their common N range.

    A model capped by the compute budget (DECISIONS.md #35) has its AULC over N <= cap. When the two models of a
    pair have different ranges, both are recomputed on the common range (N <= the smaller N_max); otherwise the
    AULC of the table is used as it is."""

    def __init__(self, aulc: pd.DataFrame, df: pd.DataFrame | None = None, cfg: dict | None = None):
        self.wide = aulc.pivot_table(index=["dataset", "d", "seed"], columns="model", values="aulc")
        self.nmax = aulc.groupby(["dataset", "d", "model"]).N_max.max().to_dict() if "N_max" in aulc else {}
        self.df, self.cfg, self.cache = df, cfg, {}

    def panels(self) -> list[tuple[str, int]]:
        return sorted({(k[0], k[1]) for k in self.wide.index})

    def __call__(self, ds: str, d: int, ma: str, mb: str):
        """(AULC of ma, AULC of mb, N_max used) as seed-indexed Series, or None if a model is missing."""
        w = self.wide.loc[(ds, d)]
        if ma not in w or mb not in w:
            return None
        na, nb = self.nmax.get((ds, d, ma), np.nan), self.nmax.get((ds, d, mb), np.nan)
        if self.df is None or not (np.isfinite(na) and np.isfinite(nb)) or na == nb:
            return w[ma], w[mb], (int(na) if np.isfinite(na) else np.nan)
        nm = int(min(na, nb))
        if nm not in self.cache:
            self.cache[nm] = aulc_table(self.df, max_N=nm, cfg=self.cfg).pivot_table(
                index=["dataset", "d", "seed"], columns="model", values="aulc")
        wc = self.cache[nm].loc[(ds, d)]
        return wc[ma], wc[mb], nm


def best_classical(aulc: pd.DataFrame) -> dict:
    """Best tuned classical model per panel = highest median AULC among the five classical models."""
    c = aulc[aulc.model.isin(CLASSICAL_MODELS)].groupby(["dataset", "d", "model"]).aulc.median().reset_index()
    return {(ds, d): g.sort_values("aulc", ascending=False).model.iloc[0] for (ds, d), g in c.groupby(["dataset", "d"])}


def paired_tests(aulc: pd.DataFrame, cfg: dict, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Paired Wilcoxon on per-seed AULC; Holm within each family; median paired difference + bootstrap CI.
    With df, pairs of models with different N ranges (compute budget) are compared on their common range."""
    a = cfg["analysis"]
    rng = np.random.default_rng(a["bootstrap_seed"])
    best = best_classical(aulc)
    pair = PairAULC(aulc, df, cfg)
    rows = []
    for (ds, d) in pair.panels():
        fam = []
        for q in QUANTUM_MODELS:
            fam.append(("quantum_vs_RBF-SVM", q, "RBF-SVM"))
            if (ds, d) in best:
                fam.append(("quantum_vs_best_classical", q, best[(ds, d)]))
        for q, v in H1_PAIRS:
            fam.append(("QSVM_vs_VQC", q, v))
        for family, ma, mb in fam:
            got = pair(ds, d, ma, mb)
            if got is None:
                continue
            xa, xb, nmax = got
            diff = (xa - xb).values
            stat, p = wilcoxon_p(diff)
            lo, hi = boot_median_ci(diff, a["n_bootstrap"], rng)
            rows.append({"family": family, "dataset": ds, "d": int(d), "model_a": ma, "model_b": mb,
                         "N_max_aulc": nmax, "n_seeds": int(np.isfinite(diff).sum()),
                         "median_a": float(np.nanmedian(xa)), "median_b": float(np.nanmedian(xb)),
                         "median_diff": float(np.nanmedian(diff)), "ci_lo": lo, "ci_hi": hi, "wilcoxon_W": stat,
                         "p": p})
    res = pd.DataFrame(rows)
    if res.empty:
        return res
    res["p_holm"] = np.nan
    for fam, idx in res.groupby("family").groups.items():
        res.loc[idx, "p_holm"] = holm(res.loc[idx, "p"].values)
    al = a["alpha_level"]
    res["verdict"] = np.where(res.p_holm < al, np.where(res.median_diff > 0, "A better", "B better"), "no difference")
    return res


# ============================================================================= H1
def h1_analysis(df: pd.DataFrame, cfg: dict) -> dict:
    a = cfg["analysis"]
    rng = np.random.default_rng(a["bootstrap_seed"] + 1)
    maxN = a["h1_max_N"]
    paulc = aulc_table(df, max_N=maxN, cfg=cfg)
    wide = paulc.pivot_table(index=["dataset", "d", "seed"], columns="model", values="aulc")
    t = df[df.label_mode == "true"]
    tests, iqr_rows, cross_rows = [], [], []
    for (ds, d) in sorted({(k[0], k[1]) for k in wide.index}):
        w = wide.loc[(ds, d)]
        sub = t[(t.dataset == ds) & (t.d == d)]
        for q, v in H1_PAIRS:
            if q not in w or v not in w:
                continue
            diff = (w[q] - w[v]).values
            stat, p = wilcoxon_p(diff)
            lo, hi = boot_median_ci(diff, a["n_bootstrap"], rng)
            tests.append({"dataset": ds, "d": d, "qsvm": q, "vqc": v, "median_partial_aulc_qsvm": float(np.nanmedian(w[q])),
                          "median_partial_aulc_vqc": float(np.nanmedian(w[v])), "median_diff": float(np.nanmedian(diff)),
                          "ci_lo": lo, "ci_hi": hi, "p": p})
            # seed spread: IQR of test AUC across seeds, averaged over N <= maxN; paired bootstrap over seeds
            pq_ = sub[sub.model == q].pivot_table(index="seed", columns="N", values="test_auc")
            pv_ = sub[sub.model == v].pivot_table(index="seed", columns="N", values="test_auc")
            cols = [n for n in pq_.columns if n <= maxN and n in pv_.columns]
            seeds = pq_.index.intersection(pv_.index)
            A, B = pq_.loc[seeds, cols].values, pv_.loc[seeds, cols].values
            iqr = lambda M: np.mean(np.subtract(*np.nanquantile(M, [0.75, 0.25], axis=0)))
            boots = []
            for _ in range(min(a["n_bootstrap"], 2000)):
                ix = rng.integers(0, len(seeds), len(seeds))
                boots.append(iqr(A[ix]) - iqr(B[ix]))
            iqr_rows.append({"dataset": ds, "d": d, "qsvm": q, "vqc": v, "mean_iqr_qsvm": iqr(A), "mean_iqr_vqc": iqr(B),
                             "diff": iqr(A) - iqr(B), "ci_lo": float(np.quantile(boots, 0.025)),
                             "ci_hi": float(np.quantile(boots, 0.975))})
            # crossover N*: smallest N from which the median paired difference (VQC - QSVM) stays > 0
            allN = sorted(set(pq_.columns) & set(pv_.columns))
            med = {n: float(np.nanmedian(pv_.loc[seeds, n] - pq_.loc[seeds, n])) for n in allN}
            nstar = np.nan
            for n in allN:
                if all(med[m] > 0 for m in allN if m >= n):
                    nstar = n
                    break
            cross_rows.append({"dataset": ds, "d": d, "qsvm": q, "vqc": v, "N_star": nstar,
                               **{f"median_diff_vqc_minus_qsvm_N{n}": med[n] for n in allN}})
    tests = pd.DataFrame(tests)
    if not tests.empty:
        tests["p_holm"] = holm(tests.p.values)
    return {"partial_aulc_tests": tests, "iqr": pd.DataFrame(iqr_rows), "crossover": pd.DataFrame(cross_rows)}


# ============================================================================= power law and N_target
def _power_law_fit(N: np.ndarray, eps: np.ndarray):
    from scipy.optimize import curve_fit
    f = lambda n, a, al, e0: a * n ** (-al) + e0
    ok = np.isfinite(eps)
    if ok.sum() < 4:
        return (np.nan, np.nan, np.nan)
    N, eps = N[ok].astype(float), eps[ok]
    try:
        p, _ = curve_fit(f, N, eps, p0=[max(eps[0] - eps.min(), 1e-3) * N[0] ** 0.5, 0.5, max(eps.min() * 0.5, 0.0)],
                         bounds=([0, 0, 0], [np.inf, 5.0, 1.0]), maxfev=20000)
        return tuple(float(x) for x in p)
    except (RuntimeError, ValueError):
        return (np.nan, np.nan, np.nan)


def power_law_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """eps(N) = a N^-alpha + eps_inf fitted to eps = 1 - test AUC per seed; median + bootstrap CI over seeds."""
    rng = np.random.default_rng(cfg["analysis"]["bootstrap_seed"] + 2)
    B = cfg["analysis"]["n_bootstrap"]
    t = df[df.label_mode == "true"]
    fits = []
    for (ds, d, m, s), g in t.groupby(["dataset", "d", "model", "seed"], observed=True):
        g = g.sort_values("N")
        a, al, e0 = _power_law_fit(g.N.values, 1.0 - g.test_auc.values)
        fits.append({"dataset": ds, "d": int(d), "model": str(m), "seed": int(s), "N_max": int(g.N.max()),
                     "a": a, "alpha": al, "eps_inf": e0})
    fits = pd.DataFrame(fits)
    rows = []
    for (ds, d, m), g in fits.groupby(["dataset", "d", "model"]):
        r = {"dataset": ds, "d": d, "model": m, "N_max": int(g.N_max.max()), "n_fits": int(g.alpha.notna().sum())}
        for k in ("a", "alpha", "eps_inf"):
            r[f"{k}_median"] = float(np.nanmedian(g[k])) if g[k].notna().any() else np.nan
            r[f"{k}_ci_lo"], r[f"{k}_ci_hi"] = boot_median_ci(g[k].values, B, rng)
        rows.append(r)
    return pd.DataFrame(rows)


def n_target_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Smallest N at which a model's median test AUC reaches frac x (best model's median AUC at N = 512).
    Also reported chance-corrected: (AUC - 0.5) >= frac x (best - 0.5)."""
    a = cfg["analysis"]
    t = df[df.label_mode == "true"]
    med = t.groupby(["dataset", "d", "model", "N"], observed=True).test_auc.median().reset_index()
    rows = []
    for (ds, d), g in med.groupby(["dataset", "d"]):
        at = g[g.N == a["power_law_target_N"]]
        if at.empty:
            continue
        best = float(at.test_auc.max())
        best_model = str(at.sort_values("test_auc").model.iloc[-1])
        for m, gm in g.groupby("model", observed=True):
            gm = gm.sort_values("N")
            hit = gm[gm.test_auc >= a["n_target_fraction"] * best]
            hit_cc = gm[gm.test_auc - 0.5 >= a["n_target_fraction"] * (best - 0.5)]
            rows.append({"dataset": ds, "d": int(d), "model": str(m), "best_model_at_512": best_model,
                         "best_auc_at_512": best, "N_target": float(hit.N.min()) if len(hit) else np.nan,
                         "N_target_chance_corrected": float(hit_cc.N.min()) if len(hit_cc) else np.nan})
    return pd.DataFrame(rows)


# ============================================================================= H2
def load_h2(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    import pyarrow.dataset as pads
    runs_dir = Path(results) / "h2_runs"
    theory = Path(results) / "h2_theory.csv"
    if not runs_dir.exists() or not theory.exists():
        return pd.DataFrame(), pd.DataFrame()
    return pads.dataset(runs_dir, format="parquet").to_table().to_pandas(), pd.read_csv(theory)


def h2_analysis(results: Path, aulc: pd.DataFrame, cfg: dict, df: pd.DataFrame | None = None) -> dict:
    out = {}
    runs, theory = load_h2(results)
    if not runs.empty:
        meas = (runs.groupby(["dataset", "d", "kernel", "param", "N"]).agg(test_mse_mean=("test_mse", "mean"),
                test_mse_sem=("test_mse", lambda s: s.std(ddof=1) / np.sqrt(len(s))), n_seeds=("seed", "nunique"))
                .reset_index())
        m = meas.merge(theory, on=["dataset", "d", "kernel", "param", "N"], how="inner")

        def r2_log(g, col):
            y, p = np.log(g.test_mse_mean.values), np.log(g[col].values)
            ok = np.isfinite(y) & np.isfinite(p)
            y, p = y[ok], p[ok]
            return float(1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)) if y.size > 2 else np.nan

        r2 = [{"scope": "all", "group": "all", "R2_log_primary": r2_log(m, "pred_mse_primary"),
               "R2_log_raw": r2_log(m, "pred_mse_raw"), "n_points": len(m)}]
        for col in ("kernel", "dataset"):
            for k, g in m.groupby(col):
                r2.append({"scope": col, "group": k, "R2_log_primary": r2_log(g, "pred_mse_primary"),
                           "R2_log_raw": r2_log(g, "pred_mse_raw"), "n_points": len(g)})
        out["h2_theory_vs_measured"] = m
        out["h2_r2"] = pd.DataFrame(r2)
    # H2b: VQC L=4 minus L=1 AULC gain per dataset; Two Curves vs each other dataset (unpaired bootstrap)
    rng = np.random.default_rng(cfg["analysis"]["bootstrap_seed"] + 3)
    B = cfg["analysis"]["n_bootstrap"]
    pair = PairAULC(aulc, df, cfg)
    parts = []
    for ds, d in pair.panels():
        got = pair(ds, d, "VQC-L4", "VQC-L1")
        if got is not None:
            parts.append(pd.DataFrame({"dataset": ds, "d": d, "N_max_aulc": got[2], "gain": (got[0] - got[1])})
                         .reset_index(names="seed"))
    rows = []
    if parts:
        gain = pd.concat(parts, ignore_index=True)
        for d, gd in gain.groupby("d"):
            tc = gd[gd.dataset == "two_curves"].gain.dropna().values
            for ds, g in gd.groupby("dataset"):
                x = g.gain.dropna().values
                lo, hi = boot_median_ci(x, B, rng)
                r = {"d": d, "dataset": ds, "N_max_aulc": g.N_max_aulc.iloc[0],
                     "median_gain_L4_minus_L1": float(np.median(x)) if x.size else np.nan, "ci_lo": lo, "ci_hi": hi}
                if ds != "two_curves" and tc.size and x.size:
                    diffs = (np.median(tc[rng.integers(0, tc.size, (B, tc.size))], axis=1)
                             - np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1))
                    r.update({"tc_minus_this_median_gain": float(np.median(tc) - np.median(x)),
                              "tc_minus_this_ci_lo": float(np.quantile(diffs, 0.025)),
                              "tc_minus_this_ci_hi": float(np.quantile(diffs, 0.975))})
                rows.append(r)
    out["h2_vqc_depth_gain"] = pd.DataFrame(rows)
    return out


# ============================================================================= H3, H4
def h3_table(tests: pd.DataFrame) -> pd.DataFrame:
    t = tests[tests.family == "quantum_vs_best_classical"].copy()
    if t.empty:
        return t
    t["result"] = t.verdict.map({"A better": "win", "B better": "loss", "no difference": "tie"})
    cols = ["dataset", "d", "model_a", "model_b"] + (["N_max_aulc"] if "N_max_aulc" in t else [])
    return t[cols + ["median_diff", "ci_lo", "ci_hi", "p_holm", "result"]].rename(
        columns={"model_a": "quantum_model", "model_b": "best_classical"})


def h4_analysis(df: pd.DataFrame, cfg: dict) -> dict:
    from scipy.stats import spearmanr
    rng = np.random.default_rng(cfg["analysis"]["bootstrap_seed"] + 4)
    r = df[df.label_mode == "random"]
    rl = (r.groupby(["dataset", "d", "N", "model"], observed=True)
          .agg(train_acc_t0_median=("train_acc_t0", "median"), train_auc_median=("train_auc", "median"),
               train_acc_oof_threshold_median=("train_acc", "median"), test_auc_median=("test_auc", "median"),
               n_seeds=("seed", "nunique")).reset_index())
    t = df[(df.label_mode == "true") & (df.model.isin(KERNEL_MODELS))].copy()
    t["sqrt_sK_over_N"] = t["kdiag_sqrt_sK_over_N_sel"]
    t["sqrt_sK_over_N_ref"] = t["kdiag_sqrt_sK_over_N_ref"]
    t["sqrt_T_over_N"] = np.sqrt(t["n_params"] / t["N"])
    allm = df[df.label_mode == "true"].copy()
    allm["sqrt_T_over_N"] = np.sqrt(allm["n_params"] / allm["N"])

    def rho(frame, x, y="gap_auc"):
        import warnings
        f = frame[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(f) <= 3 or f[x].nunique() < 2 or f[y].nunique() < 2:
            return np.nan
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(spearmanr(f[x], f[y]).statistic)

    rows = []
    seeds = np.sort(t.seed.unique())
    groups = [("all", t, allm)] + [(ds, t[t.dataset == ds], allm[allm.dataset == ds]) for ds in DATASETS
                                   if (t.dataset == ds).any()]
    for name, tk, ta in groups:
        rs, rt, rref = rho(tk, "sqrt_sK_over_N"), rho(tk, "sqrt_T_over_N"), rho(tk, "sqrt_sK_over_N_ref")
        rt_all = rho(ta, "sqrt_T_over_N")
        boots = []
        by_seed = {s: g for s, g in tk.groupby("seed")}
        for _ in range(min(cfg["analysis"]["n_bootstrap"], 2000)):       # cluster bootstrap over seeds
            pick = rng.choice(seeds, seeds.size, replace=True)
            f = pd.concat([by_seed[s] for s in pick if s in by_seed])
            boots.append(rho(f, "sqrt_sK_over_N") - rho(f, "sqrt_T_over_N"))
        boots = np.asarray(boots, float)
        rows.append({"scope": name, "rho_gap_sqrt_sK_over_N": rs, "rho_gap_sqrt_T_over_N": rt,
                     "rho_gap_sqrt_sK_over_N_alpha_ref": rref, "rho_gap_sqrt_T_over_N_all_models": rt_all,
                     "rho_diff": rs - rt, "rho_diff_ci_lo": float(np.nanquantile(boots, 0.025)),
                     "rho_diff_ci_hi": float(np.nanquantile(boots, 0.975)), "n_runs_kernel": len(tk)})
    return {"h4_random_labels": rl, "h4_gap_correlations": pd.DataFrame(rows)}


# ============================================================================= cost, geometric
def cost_table(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Compute cost per (model, d, N), over every finished run (including runs outside the compute budget)."""
    t = df[df.label_mode == "true"]
    c = (t.groupby(["model", "d", "N"], observed=True)
         .agg(n_runs=("seed", "size"),
              wall_tuning_s_median=("wall_time_tuning_s", "median"), wall_fit_s_median=("wall_time_fit_s", "median"),
              sim_circuits_tuning_median=("sim_circuits_tuning", "median"),
              sim_circuits_final_median=("sim_circuits_final", "median"),
              hw_circuits_tuning_median=("hw_circuits_tuning", "median"),
              hw_circuits_final_median=("hw_circuits_final", "median")).reset_index())
    tot = (df.assign(cpu_s=df.wall_time_tuning_s + df.wall_time_fit_s).groupby("model", observed=True).cpu_s.sum()
           / 3600).rename("cpu_hours_total").reset_index()
    c = c.merge(tot, on="model")
    caps = budget_caps(cfg) if cfg is not None else []
    c["outside_budget"] = [not in_caps(caps, m, d, n) for m, d, n in zip(c.model.astype(str), c.d, c.N)]
    return c


def geometric_table(results: Path) -> pd.DataFrame:
    p = Path(results) / "geometric_difference.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# ============================================================================= figures
def budget_note(cfg: dict | None) -> str:
    caps = budget_caps(cfg) if cfg is not None else []
    return "; ".join(f"{', '.join(c['models'])} at d = {', '.join(map(str, c['d']))}: N <= {c['max_N']} "
                     f"(compute budget, DECISIONS.md #35)" for c in caps)


def fig_learning_curves(df: pd.DataFrame, out: Path, metric: str = "test_auc", name: str = "learning_curves",
                        note: str = "") -> None:
    plt = _plt()
    t = df[df.label_mode == "true"]
    P = panels(t)
    ncol = min(len(P), 4)
    nrow = int(np.ceil(len(P) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.2 * nrow), squeeze=False, sharey=True)
    for ax, (ds, d) in zip(axes.ravel(), P):
        sub = t[(t.dataset == ds) & (t.d == d)]
        for model in MODELS:
            m = sub[sub.model == model]
            if m.empty:
                continue
            g = m.groupby("N")[metric]
            med, q1, q3 = g.median(), g.quantile(0.25), g.quantile(0.75)
            c, ls, mk = STYLE[model]
            ax.plot(med.index, med.values, ls, color=c, marker=mk, ms=3.5, lw=1.4, label=model)
            ax.fill_between(med.index, q1.values, q3.values, color=c, alpha=0.12, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)}, d = {d}")
        ax.set_xlabel("training set size N")
        ax.axhline(0.5, color="#bbbbbb", lw=0.8, zorder=0)
        ax.grid(alpha=0.25, lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("test AUC (median, IQR)" if metric == "test_auc" else metric)
    for ax in axes.ravel()[len(P):]:
        ax.set_visible(False)
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.04))
    if note:
        fig.text(0.5, -0.07, note, ha="center", fontsize=7, color="#555555")
    fig.tight_layout(rect=(0, 0.07 if nrow == 1 else 0.04, 1, 1))
    _save(fig, out, name)
    plt.close(fig)


def fig_aulc(aulc: pd.DataFrame, out: Path, note: str = "") -> None:
    plt = _plt()
    P = panels(aulc)
    ncol = min(len(P), 4)
    nrow = int(np.ceil(len(P) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False, sharey=False)
    for ax, (ds, d) in zip(axes.ravel(), P):
        sub = aulc[(aulc.dataset == ds) & (aulc.d == d)]
        data = [sub[sub.model == m].aulc.dropna().values for m in MODELS]
        bp = ax.boxplot(data, vert=True, patch_artist=True, widths=0.6, showfliers=False)
        for patch, m in zip(bp["boxes"], MODELS):
            patch.set_facecolor(STYLE[m][0])
            patch.set_alpha(0.55)
        nmax = sub.groupby("model").N_max.max() if "N_max" in sub else pd.Series(dtype=float)
        top = nmax.max() if len(nmax) else np.nan
        labels = [m + ("*" if m in nmax and nmax[m] < top else "") for m in MODELS]
        ax.set_xticks(range(1, len(MODELS) + 1), labels, rotation=70, fontsize=7)
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)}, d = {d}")
        ax.grid(axis="y", alpha=0.25, lw=0.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("AULC (test AUC over log2 N)")
    for ax in axes.ravel()[len(P):]:
        ax.set_visible(False)
    if note:
        fig.text(0.5, -0.02, "* AULC over the capped N range only. " + note, ha="center", fontsize=7,
                 color="#555555")
    fig.tight_layout()
    _save(fig, out, "aulc_by_model")
    plt.close(fig)


def fig_h2(m: pd.DataFrame, r2: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    colors = {"QKRR-ZZ": STYLE["QKRR-ZZ"][0], "QKRR-Angle": STYLE["QKRR-Angle"][0], "RBF-KRR": STYLE["RBF-KRR"][0]}
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    for k, g in m.groupby("kernel"):
        ax.scatter(g.pred_mse_primary, g.test_mse_mean, s=8, alpha=0.6, color=colors.get(k, "k"), label=k)
    lo = np.nanmin([m.pred_mse_primary.min(), m.test_mse_mean.min()]) * 0.8
    hi = np.nanmax([m.pred_mse_primary.max(), m.test_mse_mean.max()]) * 1.2
    ax.plot([lo, hi], [lo, hi], color="#888888", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("eigenlearning prediction (test MSE)")
    ax.set_ylabel("measured test MSE (mean of seeds)")
    r = r2[r2.scope == "all"].R2_log_primary.iloc[0]
    ax.set_title(f"H2: theory vs measurement, R² (log) = {r:.3f}")
    ax.legend(frameon=False)
    fig.tight_layout()
    _save(fig, out, "h2_theory_vs_measured")
    plt.close(fig)
    # curves for the middle parameter
    P = sorted({(a, b) for a, b in zip(m.dataset, m.d)}, key=lambda x: (DATASETS.index(x[0]), x[1]))
    ncol = min(len(P), 4)
    nrow = int(np.ceil(len(P) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.0 * ncol, 3.0 * nrow), squeeze=False)
    for ax, (ds, d) in zip(axes.ravel(), P):
        sub = m[(m.dataset == ds) & (m.d == d)]
        for k, g in sub.groupby("kernel"):
            params = sorted(g.param.unique())
            g = g[g.param == params[len(params) // 2]].sort_values("N")
            ax.errorbar(g.N, g.test_mse_mean, yerr=g.test_mse_sem, fmt="o", ms=3, color=colors.get(k), label=f"{k} measured")
            ax.plot(g.N, g.pred_mse_primary, "-", color=colors.get(k), lw=1.2)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)}, d = {d}")
        ax.set_xlabel("N")
    for ax in axes[:, 0]:
        ax.set_ylabel("test MSE (dots) / theory (lines)")
    for ax in axes.ravel()[len(P):]:
        ax.set_visible(False)
    h, lab = axes.ravel()[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "h2_learning_curves_theory")
    plt.close(fig)


def fig_h4(rl: pd.DataFrame, df: pd.DataFrame, out: Path) -> None:
    plt = _plt()
    if not rl.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for ax, N in zip(axes, sorted(rl.N.unique())):
            sub = rl[rl.N == N]
            for i, m in enumerate(MODELS):
                vals = sub[sub.model == m].train_acc_t0_median.values
                ax.scatter(np.full(vals.size, i) + np.linspace(-0.2, 0.2, max(vals.size, 1))[:vals.size], vals,
                           s=12, color=STYLE[m][0])
            ax.set_xticks(range(len(MODELS)), MODELS, rotation=70, fontsize=7)
            ax.axhline(0.9, color="#bbbbbb", lw=0.8)
            ax.set_title(f"random labels, N = {N}")
        axes[0].set_ylabel("train accuracy at threshold 0\n(median over seeds; one dot per dataset x d)")
        fig.tight_layout()
        _save(fig, out, "h4_random_label_train_accuracy")
        plt.close(fig)
    t = df[(df.label_mode == "true") & (df.model.isin(KERNEL_MODELS))]
    if not t.empty:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
        for m in KERNEL_MODELS:
            s = t[t.model == m]
            axes[0].scatter(s.kdiag_sqrt_sK_over_N_sel, s.gap_auc, s=4, alpha=0.35, color=STYLE[m][0], label=m)
            axes[1].scatter(np.sqrt(s.n_params / s.N), s.gap_auc, s=4, alpha=0.35, color=STYLE[m][0])
        axes[0].set_xlabel("sqrt(s_K / N)")
        axes[1].set_xlabel("sqrt(T / N)")
        axes[0].set_ylabel("generalization gap (train - test AUC)")
        axes[0].set_xscale("log")
        axes[0].legend(frameon=False, fontsize=7, markerscale=3)
        fig.tight_layout()
        _save(fig, out, "h4_gap_vs_complexity")
        plt.close(fig)


def fig_geometric(geo: pd.DataFrame, out: Path) -> None:
    if geo.empty:
        return
    plt = _plt()
    sub = geo[(geo["lambda"] == 1e-3) & (geo.rbf_c == 1.0)]
    P = sorted({(a, b) for a, b in zip(sub.dataset, sub.d)}, key=lambda x: (DATASETS.index(x[0]), x[1]))
    fig, axes = plt.subplots(1, len(P), figsize=(2.6 * len(P), 2.8), squeeze=False, sharey=True)
    for ax, (ds, d) in zip(axes.ravel(), P):
        g = sub[(sub.dataset == ds) & (sub.d == d)]
        for emb, col in (("zz", STYLE["QSVM-ZZ"][0]), ("angle", STYLE["QSVM-Angle"][0])):
            e = g[g.embedding == emb].sort_values("gamma")
            ax.plot(e.gamma, e.g_CQ, "o-", color=col, ms=3, label=emb)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title(f"{DATASET_LABEL.get(ds, ds)}\nd = {d}", fontsize=8)
        ax.set_xlabel("gamma")
    axes[0, 0].set_ylabel("g_CQ vs RBF (c=1, lambda=1e-3)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    _save(fig, out, "geometric_difference")
    plt.close(fig)


# ============================================================================= verdicts (PREREGISTRATION.md rules)
def verdicts(tests, h1, h2, h3, h4, cfg) -> dict:
    al = cfg["analysis"]["alpha_level"]
    V = {}
    # H1
    pt, iq = h1["partial_aulc_tests"], h1["iqr"]
    if not pt.empty:
        vqc_better = int(((pt.p_holm < al) & (pt.median_diff < 0)).sum())
        frac_nonneg = float((pt.median_diff >= 0).mean())
        frac_lower_iqr = float((iq["diff"] < 0).mean()) if not iq.empty else np.nan
        V["H1"] = {"contrasts": len(pt), "vqc_significantly_better": vqc_better,
                   "fraction_qsvm_median_diff_nonnegative": frac_nonneg,
                   "fraction_qsvm_lower_seed_iqr": frac_lower_iqr,
                   "H1a_supported": bool(vqc_better == 0 and frac_nonneg >= 0.75),
                   "H1b_supported": bool(frac_lower_iqr >= 0.75) if np.isfinite(frac_lower_iqr) else None,
                   "crossover_N_star": h1["crossover"][["dataset", "d", "qsvm", "vqc", "N_star"]].to_dict("records")}
    # H2
    if "h2_r2" in h2:
        r2 = float(h2["h2_r2"].query("scope == 'all'").R2_log_primary.iloc[0])
        V["H2a"] = {"R2_log_all": r2, "supported": bool(r2 >= 0.9)}
    g = h2.get("h2_vqc_depth_gain", pd.DataFrame())
    if not g.empty:
        ok = True
        for d, gd in g.groupby("d"):
            tc = gd[gd.dataset == "two_curves"].median_gain_L4_minus_L1
            others = gd[gd.dataset != "two_curves"]
            if tc.empty or others.empty:
                ok = False
                continue
            ok &= bool((tc.iloc[0] > others.median_gain_L4_minus_L1).all() and (others.tc_minus_this_ci_lo > 0).all())
        V["H2b"] = {"supported": bool(ok), "table": g.to_dict("records")}
    # H3
    if not h3.empty:
        adhoc_wins = {d: bool(((h3.dataset == "adhoc_zz") & (h3.d == d) & (h3.result == "win")).any())
                      for d in sorted(h3.d.unique())}
        other_wins = int(((h3.dataset != "adhoc_zz") & (h3.result == "win")).sum())
        V["H3"] = {"adhoc_quantum_win_by_d": adhoc_wins, "quantum_wins_on_other_datasets": other_wins,
                   "supported": bool(all(adhoc_wins.values()) and other_wins == 0)}
    # H4
    rl = h4["h4_random_labels"]
    if not rl.empty:
        n16 = rl[rl.N == rl.N.min()]
        frac = float((n16.train_acc_t0_median >= 0.9).mean())
        V["H4a"] = {"N": int(rl.N.min()), "fraction_model_panels_fit_random_labels": frac,
                    "models_failing": sorted(set(n16[n16.train_acc_t0_median < 0.9].model.astype(str))),
                    "supported": bool(frac == 1.0)}
    gc = h4["h4_gap_correlations"]
    if not gc.empty:
        a = gc[gc.scope == "all"].iloc[0]
        V["H4b"] = {"rho_sK": a.rho_gap_sqrt_sK_over_N, "rho_T": a.rho_gap_sqrt_T_over_N,
                    "diff_ci": [a.rho_diff_ci_lo, a.rho_diff_ci_hi],
                    "supported": bool(a.rho_gap_sqrt_sK_over_N > a.rho_gap_sqrt_T_over_N and a.rho_diff_ci_lo > 0)}
    return V


# ============================================================================= main
def _confirmatory(df: pd.DataFrame, results: Path, cfg: dict, max_N: int | None = None) -> dict:
    """AULC, paired tests, H1-H4 and the verdicts on one set of runs (optionally truncated at N <= max_N)."""
    if max_N is not None:
        df = df[df.N <= max_N]
    aulc = aulc_table(df, max_N=max_N, cfg=cfg)
    tests = paired_tests(aulc, cfg, df=df)
    h1 = h1_analysis(df, cfg)
    h2 = h2_analysis(results, aulc, cfg, df=df)
    h3 = h3_table(tests)
    h4 = h4_analysis(df, cfg)
    return {"aulc": aulc, "tests": tests, "h1": h1, "h2": h2, "h3": h3, "h4": h4,
            "verdicts": verdicts(tests, h1, h2, h3, h4, cfg)}


def _supported(V: dict) -> dict:
    out = {}
    for k, v in V.items():
        if k == "H1":
            out["H1a"], out["H1b"] = v.get("H1a_supported"), v.get("H1b_supported")
        elif isinstance(v, dict) and "supported" in v:
            out[k] = v["supported"]
    return out


def sensitivity_common_cap(df: pd.DataFrame, results: Path, cfg: dict, tab: Path, main_V: dict) -> pd.DataFrame | None:
    """Pre-specified sensitivity analysis of the compute-budget amendment (DECISIONS.md #35): every model and panel
    truncated at the smallest cap, so all AULCs run over the same N range (this includes d = 4, where the VQC has
    the full range). Writes analysis/sensitivity_N_le_<cap>/ and a verdict comparison."""
    caps = budget_caps(cfg)
    if not caps:
        return None
    cap = min(int(c["max_N"]) for c in caps)
    res = _confirmatory(df, results, cfg, max_N=cap)
    sdir = tab / f"sensitivity_N_le_{cap}"
    sdir.mkdir(parents=True, exist_ok=True)
    res["aulc"].to_csv(sdir / "aulc_per_seed.csv", index=False)
    res["tests"].to_csv(sdir / "paired_tests_aulc.csv", index=False)
    res["h3"].to_csv(sdir / "h3_win_loss.csv", index=False)
    res["h1"]["crossover"].to_csv(sdir / "h1_crossover.csv", index=False)
    res["h2"].get("h2_vqc_depth_gain", pd.DataFrame()).to_csv(sdir / "h2_vqc_depth_gain.csv", index=False)
    res["h4"]["h4_gap_correlations"].to_csv(sdir / "h4_gap_correlations.csv", index=False)
    with open(sdir / "verdicts.json", "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(res["verdicts"]), fh, indent=1, default=str)
    a, b = _supported(main_V), _supported(res["verdicts"])
    comp = pd.DataFrame([{"hypothesis": k, "main_analysis": a.get(k), f"all_models_N_le_{cap}": b.get(k),
                          "same": a.get(k) == b.get(k)} for k in sorted(set(a) | set(b))])
    comp.to_csv(tab / "sensitivity_verdict_comparison.csv", index=False)
    return comp


def run_full(results: Path, out: Path, cfg: dict) -> dict:
    tab = results / "analysis"
    tab.mkdir(parents=True, exist_ok=True)
    df_all = load_runs(results)
    consolidate(results)                     # every finished run, inside or outside the compute budget
    df, df_out = split_budget(df_all, cfg)
    print(f"loaded {len(df_all)} runs ({(df_all.label_mode == 'true').sum()} true-label); "
          f"{len(df_out)} outside the compute budget (not analysed)")
    if not df_out.empty:
        outside_budget_table(df_out).to_csv(tab / "outside_budget_runs.csv", index=False)
    note = budget_note(cfg)
    fig_learning_curves(df, out, note=note)
    core = _confirmatory(df, results, cfg)
    aulc, tests, h1, h2, h3, h4, V = (core[k] for k in ("aulc", "tests", "h1", "h2", "h3", "h4", "verdicts"))
    aulc.to_csv(tab / "aulc_per_seed.csv", index=False)
    fig_aulc(aulc, out, note=note)
    tests.to_csv(tab / "paired_tests_aulc.csv", index=False)
    for k, v in h1.items():
        v.to_csv(tab / f"h1_{k}.csv", index=False)
    pl = power_law_table(df, cfg)
    pl.to_csv(tab / "power_law_fits.csv", index=False)
    nt = n_target_table(df, cfg)
    nt.to_csv(tab / "n_target.csv", index=False)
    for k, v in h2.items():
        v.to_csv(tab / f"{k}.csv", index=False)
    if "h2_r2" in h2:
        fig_h2(h2["h2_theory_vs_measured"], h2["h2_r2"], out)
    h3.to_csv(tab / "h3_win_loss.csv", index=False)
    if not h3.empty:
        h3.pivot_table(index="quantum_model", columns=["dataset", "d"], values="result", aggfunc="first").to_csv(
            tab / "h3_win_loss_matrix.csv")
    for k, v in h4.items():
        v.to_csv(tab / f"{k}.csv", index=False)
    fig_h4(h4["h4_random_labels"], df, out)
    cost_table(df_all, cfg).to_csv(tab / "cost_table.csv", index=False)
    geo = geometric_table(results)
    if not geo.empty:
        geo.to_csv(tab / "geometric_difference.csv", index=False)
        fig_geometric(geo, out)
    if budget_caps(cfg):
        V["compute_budget"] = {"amendment": (cfg.get("_budget") or {}).get("amendment"),
                               "date": str((cfg.get("_budget") or {}).get("date")), "caps": budget_caps(cfg),
                               "runs_outside_budget_not_analysed": int(len(df_out)),
                               "decisions_entry": "DECISIONS.md #35"}
    with open(tab / "verdicts.json", "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(V), fh, indent=1, default=str)
    print(json.dumps({k: v.get("supported", v.get("H1a_supported")) for k, v in V.items() if k != "compute_budget"},
                     indent=1))
    comp = sensitivity_common_cap(df, results, cfg, tab, V)
    if comp is not None:
        print("sensitivity (every model truncated at the cap):\n" + comp.to_string(index=False))
    return V


def run_basic(results: Path, out: Path) -> None:
    df = load_runs(results)
    print(f"loaded {len(df)} runs from {results}")
    fig_learning_curves(df, out)
    out.mkdir(parents=True, exist_ok=True)
    t = df[df.label_mode == "true"]
    (t.groupby(["dataset", "d", "N", "model"], observed=True)
     .agg(test_auc_median=("test_auc", "median"), test_auc_q1=("test_auc", lambda s: s.quantile(0.25)),
          test_auc_q3=("test_auc", lambda s: s.quantile(0.75)), train_auc_median=("train_auc", "median"),
          failed_runs=("failed_run", "sum"), n_seeds=("seed", "nunique")).reset_index()
     .to_csv(out / "summary_true_labels.csv", index=False))
    r = df[df.label_mode == "random"]
    (r.groupby(["dataset", "d", "N", "model"], observed=True)
     .agg(train_acc_t0_median=("train_acc_t0", "median"), train_auc_median=("train_auc", "median"),
          train_acc_median=("train_acc", "median"), test_auc_median=("test_auc", "median"),
          n_seeds=("seed", "nunique")).reset_index().to_csv(out / "summary_random_labels.csv", index=False))
    cost_table(df).to_csv(out / "cost_smoke.csv", index=False)
    print(f"wrote learning curves and tables to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/tier1.yaml")
    ap.add_argument("--results", default="results/tier1")
    ap.add_argument("--out", default="figures/tier1")
    ap.add_argument("--basic", action="store_true", help="learning curves + summary tables only (smoke)")
    ap.add_argument("--no-budget", action="store_true",
                    help="ignore configs/compute_budget.yaml (analyse the preregistered grid as it is)")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.no_budget:
        cfg = without_budget(cfg)
    res, out = PROJECT_ROOT / args.results, PROJECT_ROOT / args.out
    if args.basic:
        run_basic(res, out)
    else:
        run_full(res, out, cfg)


if __name__ == "__main__":
    main()
