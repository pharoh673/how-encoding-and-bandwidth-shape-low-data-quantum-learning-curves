"""Analysis of the registered follow-ups R2-R6 under the rules of DECISIONS.md #39 (written after the runs; the rules
are applied exactly as registered, nothing is tuned to the results).

    python scripts/r39_analysis.py

Inputs: results/r39/<experiment>/runs_all.parquet (the R2-R6 runs) and results/tier1/runs_all.parquet (Tier 1 arms).
Outputs: results/r39/analysis/*.csv and summary.json.

Common protocol (#39): per-seed AULC = trapezoid of test AUC over log2 N divided by the log2 range; paired by seed;
median paired difference with a percentile bootstrap 95 % CI (10,000 resamples, seed 2026); two-sided Wilcoxon;
Holm within the family named. TOST: margin 0.01 (registered), two one-sided Wilcoxon tests, p = max, Holm within
the family, equivalence at adjusted p < 0.05; margins 0.005 and 0.02 as sensitivity; 90 % bootstrap CIs reported
(as M5).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qlowdata.analysis import holm  # noqa: E402
from qlowdata.followup import aulc  # noqa: E402

OUT = ROOT / "results" / "r39" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)
B, SEED = 10_000, 2026
rng = np.random.default_rng(SEED)
CLASSICAL = ["RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"]
QK = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle"]
ALLP = [(ds, d) for ds in ("hidden_manifold", "two_curves", "magic", "adhoc_zz") for d in (4, 8)]
ORD6 = [(ds, d) for ds in ("hidden_manifold", "two_curves", "magic") for d in (4, 8)]
SHORT = {"hidden_manifold": "HM", "two_curves": "TC", "magic": "MAGIC", "adhoc_zz": "Ad-hoc"}


def load(path):
    t = pd.read_parquet(path)
    t = t[t.label_mode == "true"].copy()
    t["model"] = t.model.astype(str)
    return t


T1 = load(ROOT / "results" / "tier1" / "runs_all.parquet")
T1 = T1[~(T1.model.str.startswith("VQC") & (T1.d == 8) & (T1.N > 512))]          # Amendment 1 cap
R = {e: load(ROOT / "results" / "r39" / e / "runs_all.parquet")
     for e in ("r2", "r3_s100", "r3_s1000", "r3_s10000", "r4", "r5_k1", "r5_k2", "r6")}


def per_seed_aulc(frame, nmax=None):
    rows = []
    for (ds, d, m, s), g in frame.groupby(["dataset", "d", "model", "seed"]):
        g = g if nmax is None else g[g.N <= nmax]
        g = g.sort_values("N")
        rows.append({"dataset": ds, "d": int(d), "model": m, "seed": int(s), "N_max": int(g.N.max()),
                     "n_N": int(g.N.nunique()), "aulc": aulc(g.N.values, g.test_auc.values)})
    return pd.DataFrame(rows)


def bci(x, level=0.95):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    meds = np.median(x[rng.integers(0, x.size, (B, x.size))], axis=1)
    a = (1 - level) / 2
    return float(np.quantile(meds, a)), float(np.quantile(meds, 1 - a))


def wil(diff):
    diff = np.asarray(diff, float)
    return float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0


def tost(diff, margin):
    diff = np.asarray(diff, float)
    p_lo = wilcoxon(diff + margin, alternative="greater").pvalue
    p_hi = wilcoxon(diff - margin, alternative="less").pvalue
    return float(max(p_lo, p_hi))


def paired(a, b):
    """a, b: per-seed AULC Series indexed by seed -> aligned difference array."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return (j.a - j.b).values, j.a.values, j.b.values


def contrast_row(ds, d, ma, mb, xa, xb, extra=None):
    diff, va, vb = paired(xa, xb)
    lo, hi = bci(diff)
    r = {"dataset": ds, "d": d, "panel": f"{SHORT[ds]} d={d}", "model_a": ma, "model_b": mb, "n_seeds": diff.size,
         "median_a": float(np.median(va)), "median_b": float(np.median(vb)), "median_diff": float(np.median(diff)),
         "ci95_lo": lo, "ci95_hi": hi, "wilcoxon_p": wil(diff)}
    r.update(extra or {})
    return r


def sel(tab, ds, d, m):
    return tab[(tab.dataset == ds) & (tab.d == d) & (tab.model == m)].set_index("seed").aulc


summary = {}

# ============================================================================= checks
chk = []
plan = {"r2": 975, "r3_s100": 6400, "r3_s1000": 6400, "r3_s10000": 6400, "r4": 9600, "r5_k1": 7200, "r5_k2": 7200, "r6": 200}
for e, t in R.items():
    chk.append({"experiment": e, "runs_done": len(t), "planned": plan[e], "unique_run_ids": t.run_id.nunique(),
                "config_hashes": ",".join(sorted(t.config_hash.unique())),
                "commits": ";".join(f"{k[:7]}:{v}" for k, v in t.git_commit.value_counts().items()),
                "dirty_runs": int(t.git_commit.str.endswith("dirty").sum()), "nan_test_auc": int(t.test_auc.isna().sum()),
                "failed_run_flag_trainAUC_lt_0.6": int(t.failed_run.sum()), "seeds": t.seed.nunique(),
                "N_values": ",".join(map(str, sorted(t.N.unique())))})
chk = pd.DataFrame(chk)
chk.to_csv(OUT / "run_checks.csv", index=False)
summary["checks"] = chk.to_dict(orient="records")
print(chk.to_string(index=False))

# ============================================================================= R2
r2 = R["r2"]
fb = json.loads((ROOT / "results" / "r39" / "r2_fallback.json").read_text())
nmax8 = 256 if fb["fallback"] else 512
a_r2 = pd.concat([per_seed_aulc(r2[r2.d == 4], 1024), per_seed_aulc(r2[r2.d == 8], nmax8)])
t1_vqc_zz_panels = [("hidden_manifold", 4), ("two_curves", 4), ("magic", 4), ("adhoc_zz", 4), ("adhoc_zz", 8)]
rows = []
for ds, d in t1_vqc_zz_panels:
    nmax = 1024 if d == 4 else nmax8
    t1a = per_seed_aulc(T1[(T1.dataset == ds) & (T1.d == d)], nmax)
    x = sel(a_r2, ds, d, "VQC-ZZ-L4")
    for mb, fam in (("QSVM-ZZ", "registered: VQC-ZZ-L4 - QSVM-ZZ"), ("VQC-L4", "descriptive: VQC-ZZ-L4 - VQC-L4"),
                    ("QKRR-ZZ", "descriptive: VQC-ZZ-L4 - QKRR-ZZ")):
        rows.append(contrast_row(ds, d, "VQC-ZZ-L4", mb, x, sel(t1a, ds, d, mb), {"family": fam, "N_max_aulc": nmax}))
    bc = t1a[t1a.model.isin(CLASSICAL)].groupby("model").aulc.median().idxmax()
    rows.append(contrast_row(ds, d, "VQC-ZZ-L4", bc, x, sel(t1a, ds, d, bc),
                             {"family": "descriptive: VQC-ZZ-L4 - best classical (H3 rule)", "N_max_aulc": nmax}))
r2c = pd.DataFrame(rows)
r2c["p_holm_in_family"] = np.nan
for fam, idx in r2c.groupby("family").groups.items():
    r2c.loc[idx, "p_holm_in_family"] = holm(r2c.loc[idx, "wilcoxon_p"].values)
r2c.to_csv(OUT / "r2_contrasts.csv", index=False)
reg = r2c[r2c.family.str.startswith("registered")]
d4 = reg[reg.d == 4]
ad8 = reg[(reg.dataset == "adhoc_zz") & (reg.d == 8)].iloc[0]
up = lambda r: (r.median_diff >= 0.02) and (r.ci95_lo > 0)
n_up4 = int(sum(up(r) for _, r in d4.iterrows()))
n_within4 = int((d4.median_diff.abs() <= 0.02).sum())
cond_a = (n_up4 >= 2) or up(ad8)
cond_b = (n_within4 >= 3) and (abs(ad8.median_diff) <= 0.02)
branch = "a: model family matters for the entangling encoding (title changes)" if cond_a else \
    ("b: title holds for both encodings" if cond_b else "c: mixed")
summary["R2"] = {"fallback_applied": bool(fb["fallback"]), "projection_h": fb["projection_h"], "N_max_d8": nmax8,
                 "n_d4_panels_up_0.02_ci_above_0": n_up4, "adhoc_d8_up": bool(up(ad8)),
                 "n_d4_panels_within_0.02": n_within4, "adhoc_d8_within_0.02": bool(abs(ad8.median_diff) <= 0.02),
                 "branch": branch,
                 "registered": reg[["panel", "median_diff", "ci95_lo", "ci95_hi", "median_a", "median_b"]].round(4).to_dict(orient="records")}
print("\nR2:", branch)
print(r2c[["family", "panel", "median_a", "median_b", "median_diff", "ci95_lo", "ci95_hi", "p_holm_in_family"]].round(4).to_string(index=False))

# per-N medians (test AUC, train-test gap, CV optimism) for the R2 figure rows
pern = []
for ds, d in t1_vqc_zz_panels:
    for src, frame in (("R2", r2[(r2.dataset == ds) & (r2.d == d)]),
                       ("Tier 1", T1[(T1.dataset == ds) & (T1.d == d) & T1.model.isin(["QSVM-ZZ", "QKRR-ZZ", "VQC-L4", "VQC-L1", "QSVM-Angle"] + CLASSICAL)])):
        for (m, N), g in frame.groupby(["model", "N"]):
            pern.append({"dataset": ds, "d": d, "model": m, "N": int(N), "source": src,
                         "test_auc_median": float(g.test_auc.median()), "test_auc_q1": float(g.test_auc.quantile(.25)),
                         "test_auc_q3": float(g.test_auc.quantile(.75)), "gap_auc_median": float(g.gap_auc.median()),
                         "cv_optimism_median": float((g.cv_auc_selected - g.test_auc).median())})
pern = pd.DataFrame(pern)
pern.to_csv(OUT / "r2_per_N.csv", index=False)
# paired per-N VQC-ZZ - QSVM-ZZ (descriptive)
pnr = []
for ds, d in t1_vqc_zz_panels:
    a = r2[(r2.dataset == ds) & (r2.d == d)].pivot_table(index="seed", columns="N", values="test_auc")
    b = T1[(T1.dataset == ds) & (T1.d == d) & (T1.model == "QSVM-ZZ")].pivot_table(index="seed", columns="N", values="test_auc")
    c = T1[(T1.dataset == ds) & (T1.d == d) & (T1.model == "VQC-L4")].pivot_table(index="seed", columns="N", values="test_auc")
    for N in a.columns:
        for name, other in (("QSVM-ZZ", b), ("VQC-L4", c)):
            if N in other.columns:
                dd = (a[N] - other[N]).dropna().values
                lo, hi = bci(dd)
                pnr.append({"dataset": ds, "d": d, "N": int(N), "vs": name, "median_diff": float(np.median(dd)),
                            "ci95_lo": lo, "ci95_hi": hi})
pnr = pd.DataFrame(pnr)
pnr.to_csv(OUT / "r2_per_N_contrasts.csv", index=False)
gsel = r2.groupby(["dataset", "d"]).apply(lambda g: g.hp_gamma.value_counts(normalize=True).round(2).to_dict(), include_groups=False)
summary["R2"]["selected_gamma_share"] = {f"{k[0]} d={k[1]}": v for k, v in gsel.items()}

# ============================================================================= R3
t1a_all = per_seed_aulc(T1[T1.model.isin(QK)], 1024)
r3rows = []
for S in (100, 1000, 10000):
    a = per_seed_aulc(R[f"r3_s{S}"], 1024)
    for ds, d in ALLP:
        for m in QK:
            loss, ex, sh = paired(sel(t1a_all, ds, d, m), sel(a, ds, d, m))
            lo, hi = bci(loss)
            r3rows.append({"shots": S, "dataset": ds, "d": d, "panel": f"{SHORT[ds]} d={d}", "model": m,
                           "aulc_exact_median": float(np.median(ex)), "aulc_shots_median": float(np.median(sh)),
                           "loss_median": float(np.median(loss)), "loss_ci95_lo": lo, "loss_ci95_hi": hi})
r3 = pd.DataFrame(r3rows)
r3.to_csv(OUT / "r3_aulc_vs_shots.csv", index=False)
p3a = r3[(r3.shots == 1000) & r3.model.isin(["QSVM-Angle", "QKRR-Angle"])]
p3b = r3[(r3.shots.isin([100, 1000])) & (r3.d == 8) & r3.model.isin(["QSVM-ZZ", "QKRR-ZZ"])]
summary["R3"] = {"P3a_cells_loss_lt_0.01": int((p3a.loss_median < 0.01).sum()), "P3a_cells": len(p3a),
                 "P3a_max_loss": float(p3a.loss_median.max()),
                 "P3b_cells_aulc_le_0.55": int((p3b.aulc_shots_median <= 0.55).sum()), "P3b_cells": len(p3b),
                 "P3b_aulc_range": [float(p3b.aulc_shots_median.min()), float(p3b.aulc_shots_median.max())]}
for S in (100, 1000, 10000):
    for m in QK:
        g = r3[(r3.shots == S) & (r3.model == m)]
        summary["R3"][f"loss_median_range_{m}_S{S}"] = [round(float(g.loss_median.min()), 4), round(float(g.loss_median.max()), 4)]
print("\nR3:", {k: v for k, v in summary["R3"].items() if k.startswith("P3")})
print(r3.pivot_table(index=["model", "panel"], columns="shots", values="loss_median").round(4).to_string())
print(p3b[["shots", "panel", "model", "aulc_exact_median", "aulc_shots_median"]].round(3).to_string(index=False))

# ============================================================================= R4
a4 = per_seed_aulc(R["r4"], 1024)
rows = []
for ds, d in ORD6:
    for ma, mb in (("QSVM-ZZ", "RBF-SVM"), ("QKRR-ZZ", "RBF-KRR")):
        rows.append(contrast_row(ds, d, ma, mb, sel(a4, ds, d, ma), sel(a4, ds, d, mb), {"family": "M1 branch rule on R4"}))
br = pd.DataFrame(rows)
nA = int((br.median_diff >= -0.01).sum())
nB = int((br.median_diff < -0.01).sum())
branch4 = "A (collapse)" if nA >= 10 else ("B (misaligned)" if nB >= 10 else "mixed")
br.to_csv(OUT / "r4_branch_contrasts.csv", index=False)
rows = []
for ds, d in ALLP:
    for ma, mb in (("QSVM-Angle", "RBF-SVM"), ("QKRR-Angle", "RBF-KRR")):
        diff, va, vb = paired(sel(a4, ds, d, ma), sel(a4, ds, d, mb))
        lo, hi = bci(diff, 0.90)
        rows.append({"dataset": ds, "d": d, "panel": f"{SHORT[ds]} d={d}", "model_a": ma, "model_b": mb,
                     "median_diff": float(np.median(diff)), "ci90_lo": lo, "ci90_hi": hi,
                     **{f"p_tost_{m}": tost(diff, m) for m in (0.005, 0.01, 0.02)}})
tt4 = pd.DataFrame(rows)
for m in (0.005, 0.01, 0.02):
    tt4[f"equiv_{m}"] = holm(tt4[f"p_tost_{m}"].values) < 0.05
tt4.to_csv(OUT / "r4_angle_vs_rbf_tost.csv", index=False)
tc4 = tt4[(tt4.dataset == "two_curves") & (tt4.d == 4)]
# R4 vs preregistered (Tier 1) and widened (M1) grids, per model and panel (descriptive)
m1 = pd.read_csv(ROOT / "results" / "followup" / "m1_robustness" / "aulc_per_seed.csv")
m1 = m1[m1.grid == "widened"]
comp = []
for ds, d in ALLP:
    for m in ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"]:
        r4m = sel(a4, ds, d, m)
        t1m = sel(t1a_all if m in QK else per_seed_aulc(T1[(T1.dataset == ds) & (T1.d == d) & (T1.model == m)], 1024), ds, d, m)
        m1m = m1[(m1.dataset == ds) & (m1.d == d) & (m1.model == m)].set_index("seed").aulc
        comp.append({"dataset": ds, "d": d, "model": m, "aulc_prereg": float(t1m.median()), "aulc_M1_widened": float(m1m.median()),
                     "aulc_R4_width_matched": float(r4m.median()),
                     "R4_minus_prereg": float(np.median(paired(r4m, t1m)[0])), "R4_minus_M1": float(np.median(paired(r4m, m1m)[0]))})
comp = pd.DataFrame(comp)
comp.to_csv(OUT / "r4_vs_other_grids.csv", index=False)
edges = []
for m, g in R["r4"][R["r4"].N >= 256].groupby("model"):
    col = "gamma_rbf" if m.startswith("RBF") else "hp_gamma"
    for (ds, d), h in g.groupby(["dataset", "d"]):
        vals = sorted(h[col].round(8).unique())
        edges.append({"model": m, "dataset": ds, "d": d, "share_smallest_bw": float((h[col].round(8) == vals[0]).mean()),
                      "share_largest_bw": float((h[col].round(8) == vals[-1]).mean())})
edges = pd.DataFrame(edges)
edges.to_csv(OUT / "r4_bandwidth_edges.csv", index=False)
summary["R4"] = {"branch": branch4, "n_ge_-0.01": nA, "n_lt_-0.01": nB,
                 "tc4_angle_vs_rbf": tc4[["model_a", "median_diff", "ci90_lo", "ci90_hi", "equiv_0.01"]].round(4).to_dict(orient="records"),
                 "tost_equiv_counts": {str(m): int(tt4[f"equiv_{m}"].sum()) for m in (0.005, 0.01, 0.02)},
                 "grid_edge_explanation": ("deleted" if (tc4.median_diff <= -0.01).any() else "kept"),
                 "stretched_gaussian": ("weakened" if branch4 != "A (collapse)" else "supported")}
print("\nR4 branch:", branch4, nA, nB)
print(br[["panel", "model_a", "median_a", "median_b", "median_diff", "ci95_lo", "ci95_hi"]].round(4).to_string(index=False))
print(tt4[["panel", "model_a", "median_diff", "ci90_lo", "ci90_hi", "equiv_0.005", "equiv_0.01", "equiv_0.02"]].round(4).to_string(index=False))
print(comp.round(4).to_string(index=False))
print(edges.groupby("model")[["share_smallest_bw", "share_largest_bw"]].agg(["min", "max"]).round(2).to_string())

# ============================================================================= R5
inst = {0: T1[T1.dataset.isin(["hidden_manifold", "two_curves"]) & ~T1.model.str.startswith("VQC")],
        1: R["r5_k1"], 2: R["r5_k2"]}
r5t, r5h = [], []
for k, fr in inst.items():
    a = per_seed_aulc(fr, 1024)
    rows = []
    for ds in ("hidden_manifold", "two_curves"):
        for d in (4, 8):
            for ma, mb in (("QSVM-Angle", "RBF-SVM"), ("QKRR-Angle", "RBF-KRR")):
                diff, va, vb = paired(sel(a, ds, d, ma), sel(a, ds, d, mb))
                lo, hi = bci(diff, 0.90)
                rows.append({"instance": k, "dataset": ds, "d": d, "panel": f"{SHORT[ds]} d={d}", "model_a": ma, "model_b": mb,
                             "median_diff": float(np.median(diff)), "ci90_lo": lo, "ci90_hi": hi,
                             **{f"p_tost_{m}": tost(diff, m) for m in (0.005, 0.01, 0.02)}})
    t = pd.DataFrame(rows)
    for m in (0.005, 0.01, 0.02):
        t[f"equiv_{m}"] = holm(t[f"p_tost_{m}"].values) < 0.05
    r5t.append(t)
    rows = []
    for ds in ("hidden_manifold", "two_curves"):
        for d in (4, 8):
            sub = a[(a.dataset == ds) & (a.d == d)]
            bc = sub[sub.model.isin(CLASSICAL)].groupby("model").aulc.median().idxmax()
            for q in QK:
                r = contrast_row(ds, d, q, bc, sel(a, ds, d, q), sel(a, ds, d, bc), {"instance": k, "best_classical": bc})
                rows.append(r)
    h = pd.DataFrame(rows)
    h["p_holm"] = holm(h.wilcoxon_p.values)
    h["verdict"] = np.where(h.p_holm < 0.05, np.where(h.median_diff > 0, "win", "loss"), "tie")
    r5h.append(h)
r5t = pd.concat(r5t)
r5h = pd.concat(r5h)
r5t.to_csv(OUT / "r5_angle_vs_rbf_tost.csv", index=False)
r5h.to_csv(OUT / "r5_quantum_vs_best_classical.csv", index=False)
spread_t = r5t.groupby(["panel", "model_a"]).median_diff.agg(["min", "max"]).reset_index()
spread_h = r5h.groupby(["panel", "model_a"]).median_diff.agg(["min", "max"]).reset_index()
spread_t.to_csv(OUT / "r5_spread_angle_vs_rbf.csv", index=False)
spread_h.to_csv(OUT / "r5_spread_quantum_vs_best_classical.csv", index=False)
summary["R5"] = {"tost_equiv_0.01_by_instance": r5t.groupby("instance")["equiv_0.01"].sum().astype(int).to_dict(),
                 "tost_equiv_0.005_by_instance": r5t.groupby("instance")["equiv_0.005"].sum().astype(int).to_dict(),
                 "tost_equiv_0.02_by_instance": r5t.groupby("instance")["equiv_0.02"].sum().astype(int).to_dict(),
                 "verdicts_by_instance": {int(k): g.verdict.value_counts().to_dict() for k, g in r5h.groupby("instance")},
                 "wins": r5h[r5h.verdict == "win"][["instance", "panel", "model_a", "median_diff"]].round(4).to_dict(orient="records"),
                 "best_classical": {f"k{int(k)} {p}": b for (k, p), b in r5h.groupby(["instance", "panel"]).best_classical.first().items()}}
print("\nR5:", json.dumps({k: v for k, v in summary["R5"].items() if k != "best_classical"}, default=str))
print(r5t[["instance", "panel", "model_a", "median_diff", "ci90_lo", "ci90_hi", "equiv_0.005", "equiv_0.01", "equiv_0.02"]].round(4).to_string(index=False))
print(r5h[["instance", "panel", "model_a", "model_b", "median_diff", "ci95_lo", "ci95_hi", "verdict"]].round(4).to_string(index=False))

# ============================================================================= R6
a6 = per_seed_aulc(R["r6"], 1024)
t1tc = per_seed_aulc(T1[(T1.dataset == "two_curves") & (T1.d == 4)], 1024)
x6 = sel(a6, "two_curves", 4, "VQC-L1-AllZ")
rows = [contrast_row("two_curves", 4, "VQC-L1-AllZ", "VQC-L1", x6, sel(t1tc, "two_curves", 4, "VQC-L1")),
        contrast_row("two_curves", 4, "VQC-L4", "VQC-L1-AllZ", sel(t1tc, "two_curves", 4, "VQC-L4"), x6),
        contrast_row("two_curves", 4, "VQC-L4", "VQC-L1", sel(t1tc, "two_curves", 4, "VQC-L4"), sel(t1tc, "two_curves", 4, "VQC-L1"))]
r6 = pd.DataFrame(rows)
r6.to_csv(OUT / "r6_contrasts.csv", index=False)
# depth gain at d = 8 and on the other datasets (Tier 1, for context)
dg = []
for ds, d in ALLP:
    nmax = 512 if d == 8 else 1024
    t = per_seed_aulc(T1[(T1.dataset == ds) & (T1.d == d) & T1.model.isin(["VQC-L1", "VQC-L4"])], nmax)
    diff, _, _ = paired(sel(t, ds, d, "VQC-L4"), sel(t, ds, d, "VQC-L1"))
    lo, hi = bci(diff)
    dg.append({"panel": f"{SHORT[ds]} d={d}", "depth_gain_median": float(np.median(diff)), "ci95_lo": lo, "ci95_hi": hi})
pd.DataFrame(dg).to_csv(OUT / "depth_gain_tier1.csv", index=False)
pern6 = R["r6"].groupby("N").test_auc.median()
summary["R6"] = {"contrasts": r6[["model_a", "model_b", "median_a", "median_b", "median_diff", "ci95_lo", "ci95_hi", "wilcoxon_p"]].round(4).to_dict(orient="records"),
                 "per_N_test_auc_median": {int(k): round(float(v), 4) for k, v in pern6.items()},
                 "depth_gain_tier1": pd.DataFrame(dg).round(4).to_dict(orient="records")}
print("\nR6:"); print(r6.round(4).to_string(index=False))
print(pd.DataFrame(dg).round(4).to_string(index=False))

# ============================================================================= extra descriptive tables for the paper figures
# Figure 2a: family effect at a fixed encoding vs encoding effect within a family (the five R2 panels)
rng_f = np.random.default_rng(SEED + 1)
fr = []
for ds, d in t1_vqc_zz_panels:
    nmax = 1024 if d == 4 else nmax8
    t1a = per_seed_aulc(T1[(T1.dataset == ds) & (T1.d == d)], nmax)
    zz = sel(a_r2, ds, d, "VQC-ZZ-L4")
    for name, kind, xa, xb in (("QSVM-Angle - VQC-L4", "family, angle encoding", sel(t1a, ds, d, "QSVM-Angle"), sel(t1a, ds, d, "VQC-L4")),
                               ("QSVM-ZZ - VQC-ZZ-L4", "family, ZZ encoding", sel(t1a, ds, d, "QSVM-ZZ"), zz),
                               ("VQC-ZZ-L4 - VQC-L4", "encoding, VQC", zz, sel(t1a, ds, d, "VQC-L4")),
                               ("QSVM-ZZ - QSVM-Angle", "encoding, QSVM", sel(t1a, ds, d, "QSVM-ZZ"), sel(t1a, ds, d, "QSVM-Angle"))):
        diff, _, _ = paired(xa, xb)
        meds = np.median(diff[rng_f.integers(0, diff.size, (B, diff.size))], axis=1)
        fr.append({"dataset": ds, "d": d, "panel": f"{SHORT[ds]} d={d}", "contrast": name, "kind": kind, "N_max_aulc": nmax,
                   "median_diff": float(np.median(diff)), "ci95_lo": float(np.quantile(meds, .025)), "ci95_hi": float(np.quantile(meds, .975))})
pd.DataFrame(fr).to_csv(OUT / "fig2a_family_vs_encoding.csv", index=False)
# VQC-ZZ vs the per-N best classical model on Ad-hoc ZZ (onset of the lead)
on = []
for d in (4, 8):
    a = r2[(r2.dataset == "adhoc_zz") & (r2.d == d)].pivot_table(index="seed", columns="N", values="test_auc")
    t = T1[(T1.dataset == "adhoc_zz") & (T1.d == d) & T1.model.isin(CLASSICAL)]
    for N in a.columns:
        g = t[t.N == N]
        bc = g.groupby("model").test_auc.median().idxmax()
        dd = (a[N] - g[g.model == bc].set_index("seed").test_auc).dropna().values
        lo, hi = bci(dd)
        on.append({"d": d, "N": int(N), "best_classical_at_N": bc, "median_diff": float(np.median(dd)), "ci95_lo": lo, "ci95_hi": hi})
pd.DataFrame(on).to_csv(OUT / "r2_vqczz_vs_best_classical_per_N.csv", index=False)
# R5: median AULC per model, panel and instance
lev = []
for k, frm in inst.items():
    a = per_seed_aulc(frm, 1024)
    for (ds, d, m), g in a.groupby(["dataset", "d", "model"]):
        lev.append({"instance": k, "dataset": ds, "d": d, "model": m, "aulc_median": float(g.aulc.median())})
pd.DataFrame(lev).to_csv(OUT / "r5_aulc_by_instance.csv", index=False)

# ============================================================================= A1 (already computed)
sp = pd.read_csv(ROOT / "results" / "followup" / "m2_spectral" / "magic_balanced_subsamples_spread.csv")
summary["A1"] = sp.round(4).to_dict(orient="records")

(OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
print("\nwrote", OUT)
