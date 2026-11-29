"""Post-hoc checks of the pre-writing audit (2026-10-27; not registered): shrink-with-N trend test, Holm test of quantum
leads over the best classical model, grid-edge rates, TOST margin sensitivity. Tier 1 and M1 runs only.

    python scripts/audit_posthoc_checks.py   -> results/r39/analysis/audit_posthoc/*.csv
"""
import sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from pathlib import Path as _P
ROOT = str(_P(__file__).resolve().parents[1])
OUT = _P(ROOT) / "results" / "r39" / "analysis" / "audit_posthoc"
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, ROOT + "/src")
from qlowdata.followup import aulc  # noqa: E402
from qlowdata.analysis import holm  # noqa: E402
from qlowdata.utils import load_config  # noqa: E402

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
cfg = load_config(ROOT + "/configs/tier1.yaml")
t1 = pd.read_parquet(ROOT + "/results/tier1/runs_all.parquet")
t1 = t1[t1.label_mode == "true"].copy()
t1["model"] = t1.model.astype(str)
t1 = t1[~(t1.model.str.startswith("VQC") & (t1.d == 8) & (t1.N > 512))]
rb = pd.read_parquet(ROOT + "/results/robustness_bandwidth/tier1/runs_all.parquet")
rb = rb[rb.label_mode == "true"].copy()
rb["model"] = rb.model.astype(str) + "*"
both = pd.concat([t1, rb[t1.columns.intersection(rb.columns)]], ignore_index=True)
C = ["RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"]
PAN6 = [(ds, d) for ds in ("hidden_manifold", "two_curves", "magic") for d in (4, 8)]
ALLP = PAN6 + [("adhoc_zz", 4), ("adhoc_zz", 8)]

# best classical per panel by AULC (the H3 rule), on the common range
def per_seed(frame, nmax):
    out = []
    for (ds, d, m, s), g in frame.groupby(["dataset", "d", "model", "seed"]):
        g = g[g.N <= nmax].sort_values("N")
        out.append({"dataset": ds, "d": d, "model": m, "seed": s, "aulc": aulc(g.N, g.test_auc)})
    return pd.DataFrame(out)
best = {}
for ds, d in ALLP:
    a = per_seed(t1[(t1.dataset == ds) & (t1.d == d) & t1.model.isin(C)], 1024)
    best[(ds, d)] = a.groupby("model").aulc.median().idxmax()
print("best classical by AULC:", best)

wide = both.pivot_table(index=["dataset", "d", "N", "seed"], columns="model", values="test_auc")

print("\n=== (a) does the shortfall shrink with N? per panel, per seed: mean diff over N in {8,16,32} vs N in {256,512} ===")
rows = []
for ds, d in PAN6:
    bc = best[(ds, d)]
    for q in ("QSVM-ZZ", "QSVM-ZZ*", "QKRR-ZZ", "QSVM-Angle", "QKRR-Angle", "VQC-L4", "VQC-L1"):
        sm, lg = [], []
        g = wide.loc[(ds, d)]
        diff = (g[q] - g[bc]).unstack("N") if q in g else None
        if diff is None:
            continue
        s_small = diff[[8, 16, 32]].mean(axis=1)
        s_large = diff[[256, 512]].mean(axis=1)
        delta = (s_large - s_small).dropna()
        p = wilcoxon(delta, alternative="greater").pvalue if np.any(delta != 0) else 1.0
        rows.append({"panel": f"{ds[:5]}{d}", "model": q, "small_N": s_small.median(), "large_N": s_large.median(),
                     "change": delta.median(), "p_one_sided": p})
tr = pd.DataFrame(rows)
tr["p_holm"] = holm(tr.p_one_sided.values)
print(tr.round(4).to_string(index=False))
tr.to_csv(OUT / "shrink_with_N.csv", index=False)
print("closes (Holm p<0.05) by model:")
print(tr.assign(sig=tr.p_holm < 0.05).groupby("model").sig.agg(["sum", "count"]))

print("\n=== (b) is any quantum model ahead of the best classical (by AULC) at any N? one-sided Wilcoxon, Holm over all cells ===")
rows = []
for ds, d in PAN6:
    bc = best[(ds, d)]
    g0 = wide.loc[(ds, d)]
    for q in ("QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "VQC-L1", "VQC-L4"):
        for N in sorted(set(g0.index.get_level_values(0))):
            g = g0.loc[N]
            if g[q].isna().all():
                continue
            dd = (g[q] - g[bc]).dropna().values
            p = wilcoxon(dd, alternative="greater").pvalue if np.any(dd != 0) else 1.0
            rows.append({"panel": f"{ds[:5]}{d}", "N": N, "model": q, "diff": np.median(dd), "p": p})
ah = pd.DataFrame(rows)
ah["p_holm"] = holm(ah.p.values)
print("cells:", len(ah), " uncorrected p<0.05:", int((ah.p < 0.05).sum()), " Holm p<0.05:", int((ah.p_holm < 0.05).sum()))
print(ah[ah.p < 0.05].round(4).to_string(index=False))
ah.to_csv(OUT / "quantum_ahead_of_best_classical.csv", index=False)

print("\n=== (c) grid edges on the preregistered grid, share of runs at N >= 256 selecting the min / max ===")
G = cfg["tuning"]["grids"]
spec = {"hp_C": sorted(G["C"]), "hp_alpha": sorted(G["alpha"]), "hp_gamma": sorted(G["gamma"]), "hp_rbf_c": sorted(G["rbf_c"]),
        "hp_lr": sorted(G["vqc_lr"])}
rows = []
big = t1[t1.N >= 256]
for m, g in big.groupby("model"):
    for col in ["hp_C", "hp_alpha", "hp_gamma", "hp_rbf_c", "hp_lr", "hp_weight_decay", "hp_max_depth", "hp_learning_rate",
                "hp_max_iter", "hp_min_samples_leaf"]:
        v = g[col].dropna()
        if v.empty or v.nunique() < 1:
            continue
        lo, hi = v.min(), v.max()
        grid = sorted(g[col].dropna().unique())
        rows.append({"model": m, "param": col[3:], "values_seen": len(grid), "share_min": float((v == grid[0]).mean()),
                     "share_max": float((v == grid[-1]).mean()), "min": grid[0], "max": grid[-1]})
ge = pd.DataFrame(rows)
print(ge.round(2).to_string(index=False))
ge.to_csv(OUT / "grid_edges_tier1.csv", index=False)
print("configs grids from tier1.yaml:", {k: v for k, v in G.items()})

print("\n=== (d) TOST margin sensitivity (Holm within each family of 16) ===")
cs = per_seed(t1, 512)
cf = per_seed(t1[~t1.model.str.startswith("VQC")], 1024)
def tost_count(a, b, margin, use):
    ps = []
    for ds, d in ALLP:
        tab = use if not (b.startswith("VQC") and d == 8) else cs
        if b.startswith("VQC") and d == 4:
            tab = per_seed(t1[(t1.dataset == ds) & (t1.d == d)], 1024)
        xa = tab[(tab.dataset == ds) & (tab.d == d) & (tab.model == a)].set_index("seed").aulc
        xb = tab[(tab.dataset == ds) & (tab.d == d) & (tab.model == b)].set_index("seed").aulc
        dd = (xa - xb).dropna().values
        p = max(wilcoxon(dd + margin, alternative="greater").pvalue, wilcoxon(dd - margin, alternative="less").pvalue)
        ps.append(p)
    return ps
sens = []
for fam, pairs in {"angle_vs_rbf": [("QSVM-Angle", "RBF-SVM"), ("QKRR-Angle", "RBF-KRR")],
                   "angle_vs_vqc": [("QSVM-Angle", "VQC-L4"), ("QKRR-Angle", "VQC-L4")]}.items():
    for m in (0.005, 0.01, 0.02):
        ps = sum([tost_count(a, b, m, cf) for a, b in pairs], [])
        print(fam, "margin", m, "equivalent:", int((holm(np.array(ps)) < 0.05).sum()), "of", len(ps))
        sens.append({"family": fam, "margin": m, "equivalent": int((holm(np.array(ps)) < 0.05).sum()), "of": len(ps)})

pd.DataFrame(sens).to_csv(OUT / "tost_margin_sensitivity.csv", index=False)
