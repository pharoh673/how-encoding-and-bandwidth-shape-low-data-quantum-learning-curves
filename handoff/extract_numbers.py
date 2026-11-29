#!/usr/bin/env python3
"""Build the handoff number bank from the results files of the qlowdata repository.

    python handoff/extract_numbers.py --repo . --out reproduction-output/numeric-evidence

Reads ONLY files that are tracked in the repository at the results commit (54da5d6): results/**, configs/**,
data/**/meta.json. Nothing is typed by hand: every value in number_bank.csv is read from a results file or computed
from one by the query recorded in the row. Outputs:

    number_bank.csv          one row per number (id, provenance, value, display string, CI, query, where used)
    tables/*.csv             compact tables behind every figure and table of the paper
    extract_log.txt          self-checks (recomputed values that must equal values stored in the results files)

Conventions used in the bank (see 01_DOSSIER_A for the full legend):
  run     T1 = Tier 1 (preregistered); M1..M5, O1 = second run (DECISIONS #37); R2..R6 = follow-ups (DECISIONS #39);
          PH = post hoc (DECISIONS #38, #41, or computed here for the handoff); DES = design constant read from a config.
  label   P = preregistered, R = registered follow-up, PH = post hoc, DES = design / bookkeeping (not a result).
  display the string to print in the paper. Never re-round: use `display` (and `display_ci`) verbatim.
New bootstrap CIs computed here use a fresh numpy default_rng(2026) per row, 10,000 resamples, percentile method.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[1]))
ap.add_argument("--out", required=True, help="write the regenerated evidence to a separate directory")
ap.add_argument("--commit", default=None, help="commit to record (default: git rev-parse HEAD of --repo)")
args = ap.parse_args()
REPO, OUT = Path(args.repo), Path(args.out)
if OUT.resolve() == (REPO / "handoff").resolve():
    ap.error("Choose an output directory separate from handoff/ to preserve the archived number bank.")
(OUT / "tables").mkdir(parents=True, exist_ok=True)
try:
    COMMIT = args.commit or subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                                                    text=True).strip()
except Exception:
    COMMIT = args.commit or "unknown"
RESULTS_COMMIT = "54da5d6"
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    LOG.append(s)
    print(s)


B, SEED = 10_000, 2026
SHORT = {"hidden_manifold": "HM", "two_curves": "TC", "magic": "MAGIC", "adhoc_zz": "ADHOC"}
LONG = {"hidden_manifold": "Hidden Manifold", "two_curves": "Two Curves", "magic": "MAGIC", "adhoc_zz": "Ad-hoc ZZ"}
DS = ["hidden_manifold", "two_curves", "magic", "adhoc_zz"]
ALLP = [(ds, d) for ds in DS for d in (4, 8)]
ORD6 = [(ds, d) for ds in DS[:3] for d in (4, 8)]
QUANTUM = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "VQC-L1", "VQC-L4"]
CLASSICAL = ["RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"]
T1_MODELS = QUANTUM + CLASSICAL
QK = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle"]
REF = {"T1": "PREREG 96c165a (+Amendment 1, DECISIONS #35)", "M": "DECISIONS #37 (cab97ec)",
       "PH38": "DECISIONS #38 (485be5c)", "R": "DECISIONS #39 (d4971be)", "PH41": "DECISIONS #41 (286725d)",
       "PHX": f"handoff extraction (results {RESULTS_COMMIT})", "DES": "configs / DECISIONS"}


def P(ds, d):
    return f"{SHORT[ds]}-{d}"


def mslug(m):
    return m.replace(" ", "")


# ----------------------------------------------------------------------------- formatting
def f3(x):
    return "" if x is None or not np.isfinite(x) else f"{x:.3f}"


def fs3(x):
    return "" if x is None or not np.isfinite(x) else f"{x:+.3f}"


def fmt(v, kind):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    if kind == "f3":
        return f"{v:.3f}"
    if kind == "s3":
        return f"{v:+.3f}"
    if kind == "f2":
        return f"{v:.2f}"
    if kind == "s2":
        return f"{v:+.2f}"
    if kind == "f1":
        return f"{v:.1f}"
    if kind == "f4":
        return f"{v:.4f}"
    if kind == "s4":
        return f"{v:+.4f}"
    if kind == "int":
        return f"{int(round(v)):,}"
    if kind == "pct0":
        return f"{100 * v:.0f} %"
    if kind == "pct1":
        return f"{100 * v:.1f} %"
    if kind == "p":
        return f"{v:.2g}" if v < 0.001 else f"{v:.3f}"
    if kind == "x2":
        return f"{v:.2f}"
    if kind == "g":
        return f"{v:g}"
    if kind == "sci":
        return f"{v:.1e}"
    return str(v)


ROWS: list[dict] = []
IDS: set = set()


def add(id_, value, *, run, ref, label, stat, source, query, rq="", panel="", d="", models="", N="", ci=(np.nan, np.nan),
        seeds="", used="", kind="f3", note="", display=None):
    if id_ in IDS:
        raise ValueError(f"duplicate id {id_}")
    IDS.add(id_)
    v = float(value) if value is not None and not isinstance(value, str) else value
    lo, hi = (float(ci[0]) if ci[0] is not None else np.nan), (float(ci[1]) if ci[1] is not None else np.nan)
    disp = display if display is not None else (fmt(v, kind) if not isinstance(v, str) else v)
    dci = ""
    if np.isfinite(lo) and np.isfinite(hi):
        k2 = {"s3": "s3", "f3": "f3", "s2": "s2", "f2": "f2", "s4": "s4", "f4": "f4"}.get(kind, "f3")
        dci = f"[{fmt(lo, k2)}, {fmt(hi, k2)}]"
    ROWS.append({"id": id_, "run": run, "ref": ref, "label": label, "rq": rq, "panel": panel, "d": d, "models": models,
                 "N": N, "statistic": stat, "value": v, "display": disp, "ci_low": lo, "ci_high": hi, "display_ci": dci,
                 "seeds": seeds, "source_file": source, "source_commit": RESULTS_COMMIT, "query": query,
                 "used_in": used, "note": note})


# ----------------------------------------------------------------------------- statistics helpers (as in the repo)
def aulc(Ns, aucs):
    x = np.log2(np.asarray(Ns, float))
    return float(np.trapezoid(np.asarray(aucs, float), x) / (x[-1] - x[0]))


def holm(p):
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


def bci(x, level=0.95, seed=SEED):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return (np.nan, np.nan)
    r = np.random.default_rng(seed)
    meds = np.median(x[r.integers(0, x.size, (B, x.size))], axis=1)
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


def per_seed_aulc(frame, nmax=None):
    rows = []
    for (ds, d, m, s), g in frame.groupby(["dataset", "d", "model", "seed"]):
        g = g if nmax is None else g[g.N <= nmax]
        g = g.sort_values("N")
        rows.append({"dataset": ds, "d": int(d), "model": m, "seed": int(s), "N_max": int(g.N.max()),
                     "aulc": aulc(g.N.values, g.test_auc.values)})
    return pd.DataFrame(rows)


def sel(tab, ds, d, m):
    return tab[(tab.dataset == ds) & (tab.d == d) & (tab.model == m)].set_index("seed").aulc


def paired(a, b):
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna()
    return (j.a - j.b).values


def rd(path):
    return pd.read_csv(REPO / path)


def load_runs(path):
    t = pd.read_parquet(REPO / path)
    t["model"] = t.model.astype(str)
    return t


# ============================================================================= load runs
T1ALL = load_runs("results/tier1/runs_all.parquet")
T1 = T1ALL[T1ALL.label_mode == "true"].copy()
T1 = T1[~(T1.model.str.startswith("VQC") & (T1.d == 8) & (T1.N > 512))]          # Amendment 1 cap
RB = load_runs("results/robustness_bandwidth/tier1/runs_all.parquet")
RB = RB[RB.label_mode == "true"]
REXP = ("r2", "r3_s100", "r3_s1000", "r3_s10000", "r4", "r5_k1", "r5_k2", "r6")
R = {e: load_runs(f"results/r39/{e}/runs_all.parquet") for e in REXP}
for t in [T1, RB] + list(R.values()):
    t["opt"] = t.cv_auc_selected - t.test_auc
SRC_T1 = "results/tier1/runs_all.parquet"
Q_T1 = "label_mode=='true'; VQC at d=8 restricted to N<=512 (Amendment 1)"

# ============================================================================= DES: design constants and bookkeeping
add("DES.runs.T1.analysed", len(T1ALL) - 24, run="DES", ref=REF["T1"], label="DES", stat="count of analysed Tier 1 runs",
    source=SRC_T1, query="all rows minus the 24 outside-budget runs (VQC-L4, d=8, N=1024)", kind="int",
    used="Setup 3.6; Contributions 1")
add("DES.runs.T1.true", int((T1ALL.label_mode == "true").sum()) - 24, run="DES", ref=REF["T1"], label="DES",
    stat="count of analysed true-label Tier 1 runs", source=SRC_T1, query="label_mode=='true' minus 24 outside budget",
    kind="int")
add("DES.runs.T1.random", int((T1ALL.label_mode == "random").sum()), run="DES", ref=REF["T1"], label="DES",
    stat="count of random-label Tier 1 runs (H4a)", source=SRC_T1, query="label_mode=='random'", kind="int")
add("DES.runs.T1.outside_budget", 24, run="DES", ref=REF["T1"], label="DES",
    stat="Tier 1 runs outside the Amendment 1 budget (kept, not analysed)",
    source="results/tier1/analysis/outside_budget_runs.csv", query="sum of n_seeds", kind="int",
    display=str(int(rd("results/tier1/analysis/outside_budget_runs.csv").n_seeds.sum())))
add("DES.runs.M1", len(RB), run="M1", ref=REF["M"], label="DES", stat="count of M1 widened-grid runs",
    source="results/robustness_bandwidth/tier1/runs_all.parquet", query="label_mode=='true'", kind="int",
    used="Contributions 1")
chk = rd("results/r39/analysis/run_checks.csv")
for e in REXP:
    r = chk[chk.experiment == e].iloc[0]
    add(f"DES.runs.{e.upper()}", r.runs_done, run=e.split("_")[0].upper(), ref=REF["R"], label="DES",
        stat=f"runs done ({e}); planned {r.planned}", source="results/r39/analysis/run_checks.csv",
        query=f"experiment=='{e}' -> runs_done", kind="int", note=f"planned {r.planned}; failed-run flags {r['failed_run_flag_trainAUC_lt_0.6']}")
add("DES.runs.R2R6.total", int(chk.runs_done.sum()), run="R", ref=REF["R"], label="DES", stat="R2-R6 runs, total",
    source="results/r39/analysis/run_checks.csv", query="sum runs_done", kind="int", used="Contributions 1; Follow-up checks")
add("DES.runs.R2R6.failflag", int(chk["failed_run_flag_trainAUC_lt_0.6"].sum()), run="R", ref=REF["R"], label="DES",
    stat="R2-R6 runs flagged train AUC < 0.6 (kept)", source="results/r39/analysis/run_checks.csv",
    query="sum failed_run_flag_trainAUC_lt_0.6", kind="int")
add("DES.runs.T1.failflag", int(T1.failed_run.sum()), run="T1",
    ref=REF["T1"], label="DES", stat="Tier 1 true-label runs flagged train AUC < 0.6 (kept)", source=SRC_T1,
    query=Q_T1 + "; failed_run==True", kind="int")
fb = json.load(open(REPO / "results/r39/r2_fallback.json"))
add("DES.runs.T1.failflag.all", int(T1ALL[~(T1ALL.model.str.startswith("VQC") & (T1ALL.d == 8) & (T1ALL.N > 512))].failed_run.sum()), run="T1",
    ref=REF["T1"], label="DES", stat="Tier 1 analysed runs (true and random labels) flagged train AUC < 0.6 (kept)", source=SRC_T1,
    query="all analysed rows (Amendment 1 cap applied); failed_run==True", kind="int")
add("DES.R2.projection_h", fb["projection_h"], run="R2", ref=REF["R"], label="DES", stat="projected R2 wall time (h)",
    source="results/r39/r2_fallback.json", query="projection_h", kind="f1", note=f"threshold {fb['threshold_h']} h; fallback={fb['fallback']}")
add("DES.R2.threshold_h", fb["threshold_h"], run="R2", ref=REF["R"], label="DES", stat="registered fallback threshold (h)",
    source="results/r39/r2_fallback.json", query="threshold_h", kind="g")
# compute (summed per-run wall time)
wt = lambda t: float((t.wall_time_tuning_s.fillna(0) + t.wall_time_fit_s.fillna(0) + t.wall_time_diag_s.fillna(0)).sum() / 3600)
add("DES.compute.T1.hours", wt(T1ALL), run="T1", ref=REF["T1"], label="DES",
    stat="summed per-run wall time, all 21,824 Tier 1 records (worker-hours)", source=SRC_T1,
    query="sum(wall_time_tuning_s+wall_time_fit_s+wall_time_diag_s)/3600 over all rows", kind="int", used="Discussion; App. G")
vq = T1ALL[T1ALL.model.str.startswith("VQC")]
add("DES.compute.T1.vqc_share", wt(vq) / wt(T1ALL), run="T1", ref=REF["T1"], label="DES", stat="VQC share of Tier 1 compute",
    source=SRC_T1, query="VQC rows / all rows, summed wall time", kind="pct0", used="Discussion; App. G")
tot = 0.0
for e in REXP:
    h = wt(R[e])
    tot += h
    add(f"DES.compute.{e.upper()}.hours", h, run=e.split("_")[0].upper(), ref=REF["R"], label="DES",
        stat=f"summed per-run wall time ({e}), run-hours", source=f"results/r39/{e}/runs_all.parquet",
        query="sum(wall_time_tuning_s+wall_time_fit_s+wall_time_diag_s)/3600", kind="f1")
add("DES.compute.R2R6.hours", tot, run="R", ref=REF["R"], label="DES", stat="R2-R6 summed per-run wall time (run-hours)",
    source="results/r39/*/runs_all.parquet", query="sum over the 8 experiment tables", kind="int", used="Discussion; App. G")
add("DES.compute.M1.hours", wt(RB), run="M1", ref=REF["M"], label="DES", stat="M1 widened-grid summed run time (run-hours)",
    source="results/robustness_bandwidth/tier1/runs_all.parquet", query="as above", kind="f1")
# shot arithmetic (R3)
for S in (100, 1000, 10000):
    N = 1024
    add(f"DES.shots.train_gram_N1024_S{S}", N * (N - 1) / 2 * S, run="R3", ref=REF["R"], label="DES",
        stat=f"shots for one training Gram at N=1,024 with S={S} per entry (N(N-1)/2 x S)", source="(arithmetic)",
        query="1024*1023/2*S", kind="sci", used="Discussion (shot cost)" if S == 1000 else "")
add("DES.shots.test_gram_N1024_S1000", 1024 * 2000 * 1000, run="R3", ref=REF["R"], label="DES",
    stat="shots for a 2,000 x 1,024 test Gram at S=1,000", source="(arithmetic)", query="1024*2000*1000", kind="sci")
# data constants
for ds in DS:
    for d in (4, 8):
        m = json.load(open(REPO / f"data/processed/{ds}_d{d}/meta.json"))
        if ds == "adhoc_zz":
            add(f"DES.data.{P(ds, d)}.delta", m["delta"], run="DES", ref="DECISIONS #4", label="DES",
                stat="Ad-hoc ZZ label margin Delta = median |m(x)|", source=f"data/processed/{ds}_d{d}/meta.json",
                query="delta", kind="f4", panel=P(ds, d), d=d)
        if ds == "magic":
            ev = m["preprocessor"]["pca_explained_variance_ratio"]
            add(f"DES.data.{P(ds, d)}.pca_var", sum(ev), run="DES", ref="DECISIONS #6", label="DES",
                stat="MAGIC: variance kept by PCA(d)", source=f"data/processed/{ds}_d{d}/meta.json",
                query="sum(preprocessor.pca_explained_variance_ratio)", kind="pct1", panel=P(ds, d), d=d,
                used="Setup 3.1")
            if d == 4:
                add("DES.data.MAGIC.pc1_var", ev[0], run="DES", ref="DECISIONS #6", label="DES",
                    stat="MAGIC: variance of PC1 (= x_0)", source=f"data/processed/{ds}_d{d}/meta.json",
                    query="pca_explained_variance_ratio[0]", kind="pct1")
            add(f"DES.data.{P(ds, d)}.n_pool", m.get("n_pool", np.nan), run="DES", ref="DECISIONS #5", label="DES",
                stat="MAGIC pool size", source=f"data/processed/{ds}_d{d}/meta.json", query="n_pool", kind="int")
            add(f"DES.data.{P(ds, d)}.n_test", m.get("n_test", np.nan), run="DES", ref="DECISIONS #5", label="DES",
                stat="MAGIC test size", source=f"data/processed/{ds}_d{d}/meta.json", query="n_test", kind="int")

# ============================================================================= DES: design constants read from the configs
import yaml  # noqa: E402

CFG = yaml.safe_load(open(REPO / "configs/tier1.yaml"))
CFG_RB = yaml.safe_load(open(REPO / "configs/robustness_bandwidth.yaml"))
CFG_FU = yaml.safe_load(open(REPO / "configs/followup.yaml"))
CFG_R4 = yaml.safe_load(open(REPO / "configs/r39/r4.yaml"))
Ngrid = CFG["grid"]["N"]
desc = [
    ("DES.N.min", min(Ngrid), "smallest training-set size N", "grid.N", "int"),
    ("DES.N.max", max(Ngrid), "largest training-set size N", "grid.N", "int"),
    ("DES.N.count", len(Ngrid), "number of N values (8, 16, ..., 1024)", "len(grid.N)", "int"),
    ("DES.seeds", CFG["grid"]["seeds"], "seeds (training subsets) per cell", "grid.seeds", "int"),
    ("DES.base_seed", str(CFG["base_seed"]), "base seed of every SeedSequence", "base_seed", "str"),
    ("DES.configs", CFG["tuning"]["n_configs"], "hyperparameter configurations per model (equal budget)", "tuning.n_configs", "int"),
    ("DES.k_small", CFG["tuning"]["k_small"], "inner CV folds for N<=16: k=min(5, N/2)", "tuning.k_small", "int"),
    ("DES.k_large", CFG["tuning"]["k_large"], "inner CV folds for N>=32", "tuning.k_large", "int"),
    ("DES.adam_steps", CFG["training"]["steps"], "full-batch Adam steps (VQC and MLP)", "training.steps", "int"),
    ("DES.bootstrap_B", CFG["analysis"]["n_bootstrap"], "bootstrap resamples", "analysis.n_bootstrap", "int"),
    ("DES.bootstrap_seed", CFG["analysis"]["bootstrap_seed"], "bootstrap seed", "analysis.bootstrap_seed", "g"),
    ("DES.alpha_level", CFG["analysis"]["alpha_level"], "significance level", "analysis.alpha_level", "g"),
    ("DES.pool_synth", CFG["synthetic_pool_size"], "synthetic pool size (balanced)", "synthetic_pool_size", "int"),
    ("DES.test_synth", CFG["synthetic_test_size"], "synthetic test size (balanced)", "synthetic_test_size", "int"),
    ("DES.magic_test", CFG["datasets"]["magic"]["test_size"], "MAGIC stratified test size", "datasets.magic.test_size", "int"),
    ("DES.zz_reps", CFG["embeddings"]["zz_reps"], "ZZ feature-map repetitions", "embeddings.zz_reps", "int"),
    ("DES.failed_auc", CFG["diagnostics"]["failed_auc"], "train-AUC threshold of the failed-run flag", "diagnostics.failed_auc", "g"),
    ("DES.h2_alpha", CFG["h2"]["alpha"], "fixed KRR regulariser of the H2 / M4 curves", "h2.alpha", "g"),
    ("DES.tost_margin", CFG_FU["m5_equivalence"]["margin"], "registered TOST margin (AULC)", "configs/followup.yaml m5_equivalence.margin", "g"),
    ("DES.r4_npoints", CFG_R4["tuning"]["width_matched"]["n_points"], "R4: unlabelled pool points used to match kernel widths", "configs/r39/r4.yaml tuning.width_matched.n_points", "int"),
]
for idn, v, st, q, k in desc:
    add(idn, v, display=v if isinstance(v, str) else None, run="DES", ref=REF["DES"], label="DES", stat=st, source="configs/tier1.yaml" if not q.startswith("configs/") else q.split(" ")[0],
        query=q, kind=k)
for name, g in CFG["tuning"]["grids"].items():
    if name == "gbdt":
        continue
    add(f"DES.grid.T1.{name}", 0, run="DES", ref=REF["DES"], label="DES", stat=f"preregistered grid {name}", source="configs/tier1.yaml",
        query=f"tuning.grids.{name}", kind="str", display=", ".join(f"{x:g}" if isinstance(x, (int, float)) else str(x) for x in g))
for name, g in CFG_RB["tuning"]["grids"].items():
    if name in ("gamma", "C", "alpha", "rbf_c"):
        add(f"DES.grid.M1.{name}", 0, run="DES", ref=REF["DES"], label="DES", stat=f"M1 widened grid {name}", source="configs/robustness_bandwidth.yaml",
            query=f"tuning.grids.{name}", kind="str", display=", ".join(f"{x:g}" for x in g))
for d in (4, 8):
    h = min(range(1, 200), key=lambda hh: (abs(hh * (d + 2) + 1 - (12 * d + 2)), hh))
    add(f"DES.mlp_width.d{d}", h, run="DES", ref="DECISIONS #11", label="DES", stat=f"MLP hidden width at d={d} (parameter count closest to VQC-L4's 12d+2)",
        source="src/qlowdata/models.py (mlp_width)", query="argmin_h |h(d+2)+1 - (12d+2)|", kind="int", d=d)
    add(f"DES.mlp_params.d{d}", h * (d + 2) + 1, run="DES", ref="DECISIONS #11", label="DES", stat=f"MLP parameter count at d={d}",
        source="src/qlowdata/models.py", query="h(d+2)+1", kind="int", d=d)
    for L in (1, 4):
        add(f"DES.vqc_params.L{L}.d{d}", 3 * d * L + 2, run="DES", ref="DECISIONS #18", label="DES", stat=f"VQC parameter count 3dL+2 (L={L}, d={d})",
            source="src/qlowdata/models.py (vqc_n_params)", query="3*d*L+2", kind="int", d=d)
for ds, gs in (("hidden_manifold", "1104/1108 (k=1), 2104/2108 (k=2)"), ("two_curves", "1204/1208 (k=1), 2204/2208 (k=2)")):
    for k in (1, 2):
        c = yaml.safe_load(open(REPO / f"configs/r39/r5_k{k}.yaml"))
        add(f"DES.R5.genseed.{SHORT[ds]}.k{k}", 0, run="R5", ref=REF["R"], label="DES", stat=f"R5 generator seeds of {LONG[ds]}, instance k={k} (d=4 / d=8)",
            source=f"configs/r39/r5_k{k}.yaml", query=f"datasets.{ds}.generator_seed", kind="str",
            display=" / ".join(str(c["datasets"][ds]["generator_seed"][d]) for d in (4, 8)))
    add(f"DES.T1.genseed.{SHORT[ds]}", 0, run="DES", ref=REF["DES"], label="DES", stat=f"Tier 1 generator seeds of {LONG[ds]} (d=4 / d=8)",
        source="configs/tier1.yaml", query=f"datasets.{ds}.generator_seed", kind="str",
        display=" / ".join(str(CFG["datasets"][ds]["generator_seed"][d]) for d in (4, 8)))
add("DES.T1.genseed.ADHOC", 0, run="DES", ref=REF["DES"], label="DES", stat="Tier 1 generator seeds of Ad-hoc ZZ (d=4 / d=8)", source="configs/tier1.yaml",
    query="datasets.adhoc_zz.generator_seed", kind="str", display=" / ".join(str(CFG["datasets"]["adhoc_zz"]["generator_seed"][d]) for d in (4, 8)))
hashes = {"T1": ("results/tier1/runs_all.parquet", None), "M1": ("results/robustness_bandwidth/tier1/runs_all.parquet", None)}
for tag, (path, _) in hashes.items():
    t = pd.read_parquet(REPO / path, columns=["config_hash"])
    add(f"DES.config_hash.{tag}", 0, run=tag, ref=REF["DES"], label="DES", stat=f"config hash recorded by every {tag} run", source=path,
        query="unique(config_hash)", kind="str", display=",".join(sorted(t.config_hash.unique())))
for e in REXP:
    r = rd("results/r39/analysis/run_checks.csv").set_index("experiment").loc[e]
    add(f"DES.config_hash.{e.upper()}", 0, run=e.split("_")[0].upper(), ref=REF["R"], label="DES", stat=f"config hash of {e}",
        source="results/r39/analysis/run_checks.csv", query=f"experiment=='{e}' -> config_hashes", kind="str", display=str(r.config_hashes))

# ============================================================================= per-N cells (median, IQR)
cell_tables = []


def per_n_cells(frame, run, ref, label, src, query, prefix, models=None, extra_cols=(), with_gap=True, with_opt=True):
    g = frame if models is None else frame[frame.model.isin(models)]
    out = []
    for (ds, d, m, N), x in g.groupby(["dataset", "d", "model", "N"]):
        q1, med, q3 = np.quantile(x.test_auc, [0.25, 0.5, 0.75])
        base = dict(run=run, ref=ref, label=label, source=src, panel=P(ds, d), d=int(d), models=m, N=int(N),
                    seeds=int(x.seed.nunique()))
        add(f"{prefix}.AUC.{P(ds, d)}.{m}.N{int(N)}", med, ci=(q1, q3), stat="median test AUC; CI columns = IQR (Q1, Q3)",
            query=f"{query}; dataset=='{ds}', d=={d}, model=='{m}', N=={N}; quantiles .25/.5/.75 of test_auc",
            rq="RQ1", **base)
        row = {"run": run, "dataset": ds, "d": int(d), "panel": P(ds, d), "model": m, "N": int(N),
               "test_auc_median": med, "test_auc_q1": q1, "test_auc_q3": q3, "n_seeds": int(x.seed.nunique())}
        if with_gap:
            g1, gm, g3 = np.quantile(x.gap_auc, [0.25, 0.5, 0.75])
            add(f"{prefix}.GAP.{P(ds, d)}.{m}.N{int(N)}", gm, ci=(g1, g3),
                stat="median train-test AUC gap; CI columns = IQR", query=f"{query}; same cell; quantiles of gap_auc",
                rq="RQ1/RQ2", **base)
            row.update({"gap_median": gm, "gap_q1": g1, "gap_q3": g3, "train_auc_median": float(x.train_auc.median())})
        if with_opt:
            o1, om, o3 = np.quantile(x.opt, [0.25, 0.5, 0.75])
            add(f"{prefix}.OPT.{P(ds, d)}.{m}.N{int(N)}", om, ci=(o1, o3),
                stat="median CV optimism (selected inner-CV AUC - test AUC); CI columns = IQR",
                query=f"{query}; same cell; quantiles of cv_auc_selected - test_auc", rq="RQ1", **base)
            row.update({"cv_opt_median": om, "cv_opt_q1": o1, "cv_opt_q3": o3})
        for c in extra_cols:
            row[c] = x[c].iloc[0]
        out.append(row)
    return pd.DataFrame(out)


cells_t1 = per_n_cells(T1, "T1", REF["T1"], "P", SRC_T1, Q_T1, "T1")
cells_t1.to_csv(OUT / "tables/percell_T1.csv", index=False)
m5n = rd("results/followup/m5_equivalence/per_N_auc.csv")
for r in m5n.itertuples():
    add(f"M5.AUCCI.{P(r.dataset, r.d)}.{r.model}.N{r.N}", r.test_auc_median, ci=(r.ci95_lo, r.ci95_hi), run="M5",
        ref=REF["M"], label="R", stat="median test AUC with 95 % bootstrap CI (M5 per-N table)",
        source="results/followup/m5_equivalence/per_N_auc.csv", query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}', N=={r.N}",
        panel=P(r.dataset, r.d), d=r.d, models=r.model, N=r.N, seeds=r.n_seeds, rq="RQ1")
cells_m1 = per_n_cells(RB, "M1", REF["M"], "R", "results/robustness_bandwidth/tier1/runs_all.parquet",
                       "widened grid; label_mode=='true'", "M1", with_gap=True, with_opt=False)
cells_m1.to_csv(OUT / "tables/percell_M1_widened.csv", index=False)
cells_r = {}
for e in REXP:
    tag = e.upper().replace("_", "")
    full = e in ("r2", "r6")
    cells_r[e] = per_n_cells(R[e], e.split("_")[0].upper(), REF["R"], "R",
                             f"results/r39/{e}/runs_all.parquet", "label_mode=='true'", tag, with_gap=full, with_opt=full)
    cells_r[e].to_csv(OUT / f"tables/percell_{tag}.csv", index=False)

# ============================================================================= AULC per model x panel (median, bootstrap CI)
A_T1 = rd("results/tier1/analysis/aulc_per_seed.csv")
A_T1 = A_T1[A_T1.model.isin(T1_MODELS)]


def aulc_rows(tab, prefix, run, ref, label, src, query):
    out = []
    for (ds, d, m), g in tab.groupby(["dataset", "d", "model"]):
        v = g.aulc.dropna().values
        lo, hi = bci(v)
        nmax = int(g.N_max.max()) if "N_max" in g else ""
        add(f"{prefix}.AULC.{P(ds, d)}.{m}", float(np.median(v)), ci=(lo, hi), run=run, ref=ref, label=label,
            stat=f"median AULC over seeds (N=8..{nmax}); CI = 95 % percentile bootstrap of the median",
            source=src, query=f"{query}; dataset=='{ds}', d=={d}, model=='{m}'", panel=P(ds, d), d=int(d), models=m,
            N=f"8-{nmax}", seeds=len(v), rq="RQ1-RQ3", used="App. A")
        out.append({"run": run, "dataset": ds, "d": int(d), "panel": P(ds, d), "model": m, "N_max": nmax,
                    "aulc_median": float(np.median(v)), "ci95_lo": lo, "ci95_hi": hi, "n_seeds": len(v)})
    return pd.DataFrame(out)


aulc_tabs = [aulc_rows(A_T1, "T1", "T1", REF["T1"], "P", "results/tier1/analysis/aulc_per_seed.csv",
                       "aulc_per_seed.csv (Amendment 1 caps applied by the preregistered analysis)")]
A_M1 = rd("results/followup/m1_robustness/aulc_per_seed.csv")
aulc_tabs.append(aulc_rows(A_M1[A_M1.grid == "widened"], "M1", "M1", REF["M"], "R",
                           "results/followup/m1_robustness/aulc_per_seed.csv", "grid=='widened'"))
A_R = {}
for e in REXP:
    A_R[e] = per_seed_aulc(R[e])
    tag = e.upper().replace("_", "")
    aulc_tabs.append(aulc_rows(A_R[e], tag, tag[:2], REF["R"], "R", f"results/r39/{e}/runs_all.parquet",
                               "per-seed AULC = trapezoid of test AUC over log2 N / log2 range, all N present"))
AULC_ALL = pd.concat(aulc_tabs, ignore_index=True)
AULC_ALL.to_csv(OUT / "tables/aulc_by_model_panel.csv", index=False)
# self-check: recomputed Tier 1 AULC equals the stored table
chkA = per_seed_aulc(T1)
mrg = chkA.merge(A_T1, on=["dataset", "d", "model", "seed"], suffixes=("", "_file"))
log("SELF-CHECK Tier 1 per-seed AULC recomputed vs results/tier1/analysis/aulc_per_seed.csv: max |diff| =",
    float(np.nanmax(np.abs(mrg.aulc - mrg.aulc_file))))

# ============================================================================= preregistered hypotheses (Tier 1)
V = json.load(open(REPO / "results/tier1/analysis/verdicts.json"))
VS = "results/tier1/analysis/verdicts.json"
add("T1.H1.vqc_sig_better", V["H1"]["vqc_significantly_better"], run="T1", ref=REF["T1"], label="P", rq="RQ2",
    stat="H1a: contrasts with VQC significantly better (Holm p<0.05), of 32", source=VS, query="H1.vqc_significantly_better",
    kind="int", used="RQ2 answer; Results 4.2; Table 3")
add("T1.H1.median_nonneg", V["H1"]["fraction_qsvm_median_diff_nonnegative"] * 32, run="T1", ref=REF["T1"], label="P",
    rq="RQ2", stat="H1a: contrasts with median QSVM-VQC >= 0, of 32 (rule needs >= 24)", source=VS,
    query="32 x H1.fraction_qsvm_median_diff_nonnegative", kind="int", used="Table 3")
add("T1.H1.lower_iqr", V["H1"]["fraction_qsvm_lower_seed_iqr"] * 32, run="T1", ref=REF["T1"], label="P", rq="RQ2",
    stat="H1b: contrasts where QSVM has the lower seed IQR, of 32 (rule needs >= 24)", source=VS,
    query="32 x H1.fraction_qsvm_lower_seed_iqr", kind="int", used="RQ2 answer; Table 3")
h1 = rd("results/tier1/analysis/h1_partial_aulc_tests.csv")
for r in h1.itertuples():
    add(f"T1.H1.pAULC.{P(r.dataset, r.d)}.{r.qsvm}-{r.vqc}", r.median_diff, ci=(r.ci_lo, r.ci_hi), run="T1",
        ref=REF["T1"], label="P", rq="RQ2", stat="H1a: median paired partial-AULC difference QSVM - VQC (N=8..64)",
        source="results/tier1/analysis/h1_partial_aulc_tests.csv", query=f"dataset=='{r.dataset}', d=={r.d}, qsvm=='{r.qsvm}', vqc=='{r.vqc}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.qsvm} vs {r.vqc}", N="8-64", seeds=25, kind="s3",
        note=f"Holm p={fmt(r.p_holm, 'p')}")
    add(f"T1.H1.pAULC.{P(r.dataset, r.d)}.{r.qsvm}-{r.vqc}.pholm", r.p_holm, run="T1", ref=REF["T1"], label="P", rq="RQ2",
        stat="H1a: Holm-adjusted Wilcoxon p (family of 32)", source="results/tier1/analysis/h1_partial_aulc_tests.csv",
        query="p_holm", panel=P(r.dataset, r.d), d=r.d, models=f"{r.qsvm} vs {r.vqc}", N="8-64", seeds=25, kind="p")
h1q = h1.assign(vqc_better=(h1.p_holm < 0.05) & (h1.median_diff < 0), qsvm_better=(h1.p_holm < 0.05) & (h1.median_diff > 0))
for q in ("QSVM-ZZ", "QSVM-Angle"):
    s = h1q[h1q.qsvm == q]
    add(f"T1.H1.vqc_better.{q}", int(s.vqc_better.sum()), run="T1", ref=REF["T1"], label="P", rq="RQ2",
        stat=f"H1a split: contrasts (of 16) with VQC significantly better than {q}",
        source="results/tier1/analysis/h1_partial_aulc_tests.csv", query=f"qsvm=='{q}' & p_holm<0.05 & median_diff<0",
        kind="int", models=q)
    add(f"T1.H1.qsvm_better.{q}", int(s.qsvm_better.sum()), run="T1", ref=REF["T1"], label="P", rq="RQ2",
        stat=f"H1a split: contrasts (of 16) with {q} significantly better than the VQC",
        source="results/tier1/analysis/h1_partial_aulc_tests.csv", query=f"qsvm=='{q}' & p_holm<0.05 & median_diff>0",
        kind="int", models=q)
iqr = rd("results/tier1/analysis/h1_iqr.csv")
for q in ("QSVM-ZZ", "QSVM-Angle"):
    add(f"T1.H1.lower_iqr.{q}", int((iqr[iqr.qsvm == q]["diff"] < 0).sum()), run="T1", ref=REF["T1"], label="P", rq="RQ2",
        stat=f"H1b split: contrasts (of 16) where {q} has the lower mean seed IQR (N<=64)",
        source="results/tier1/analysis/h1_iqr.csv", query=f"qsvm=='{q}' & diff<0", kind="int", models=q)
for r in iqr.itertuples():
    add(f"T1.H1.iqr.{P(r.dataset, r.d)}.{r.qsvm}-{r.vqc}", r.diff, ci=(r.ci_lo, r.ci_hi), run="T1", ref=REF["T1"],
        label="P", rq="RQ2", stat="H1b: mean seed IQR of test AUC over N<=64, QSVM minus VQC",
        source="results/tier1/analysis/h1_iqr.csv", query=f"dataset=='{r.dataset}', d=={r.d}, qsvm=='{r.qsvm}', vqc=='{r.vqc}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.qsvm} vs {r.vqc}", N="8-64", kind="s3")
hc = rd("results/tier1/analysis/h1_crossover.csv")
for r in hc.itertuples():
    add(f"T1.H1c.Nstar.{P(r.dataset, r.d)}.{r.qsvm}-{r.vqc}", r.N_star if np.isfinite(r.N_star) else np.nan, run="T1",
        ref=REF["T1"], label="P", rq="RQ2", stat="H1c crossover N* (VQC ahead of QSVM at every N >= N*); blank = never",
        source="results/tier1/analysis/h1_crossover.csv", query=f"dataset=='{r.dataset}', d=={r.d}, qsvm=='{r.qsvm}', vqc=='{r.vqc}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.qsvm} vs {r.vqc}", kind="int",
        display="never" if not np.isfinite(r.N_star) else f"{int(r.N_star)}")
add("T1.H1c.angle_l4_N128_panels", int(((hc.qsvm == "QSVM-Angle") & (hc.vqc == "VQC-L4") & (hc.N_star == 128)).sum()),
    run="T1", ref=REF["T1"], label="P", rq="RQ2", stat="H1c: panels where VQC-L4 is ahead of QSVM-Angle from N*=128",
    source="results/tier1/analysis/h1_crossover.csv", query="qsvm=='QSVM-Angle' & vqc=='VQC-L4' & N_star==128", kind="int")
add("T1.H1c.zz_N8", int(((hc.qsvm == "QSVM-ZZ") & (hc.N_star == 8)).sum()), run="T1", ref=REF["T1"], label="P", rq="RQ2",
    stat="H1c: QSVM-ZZ contrasts (of 16) with N*=8", source="results/tier1/analysis/h1_crossover.csv",
    query="qsvm=='QSVM-ZZ' & N_star==8", kind="int")

h2r = rd("results/tier1/analysis/h2_r2.csv")
for r in h2r.itertuples():
    add(f"T1.H2a.R2.{r.scope}.{r.group}", r.R2_log_primary, run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat="H2a: R^2 of log(measured test MSE) vs log(primary eigenlearning prediction)",
        source="results/tier1/analysis/h2_r2.csv", query=f"scope=='{r.scope}', group=='{r.group}' -> R2_log_primary",
        models=r.group if r.scope == "kernel" else "QKRR-ZZ, QKRR-Angle, RBF-KRR (fixed hyperparameters)",
        panel=r.group if r.scope == "dataset" else "all", N="8-1024", seeds=25,
        used="abstract; RQ1 answer; Results 4.1" if r.group in ("all", "magic") else "Results 4.1", note=f"{r.n_points} points")
    add(f"T1.H2a.R2raw.{r.scope}.{r.group}", r.R2_log_raw, run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat="H2a: R^2 with the uncorrected (raw) prediction", source="results/tier1/analysis/h2_r2.csv",
        query=f"scope=='{r.scope}', group=='{r.group}' -> R2_log_raw")
add("T1.H2a.npoints", int(h2r[h2r.scope == "all"].n_points.iloc[0]), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="H2a: number of (panel, kernel, parameter, N) points", source="results/tier1/analysis/h2_r2.csv",
    query="scope=='all' -> n_points", kind="int")
h2b = rd("results/tier1/analysis/h2_vqc_depth_gain.csv")
for r in h2b.itertuples():
    add(f"T1.H2b.gain.{P(r.dataset, r.d)}", r.median_gain_L4_minus_L1, ci=(r.ci_lo, r.ci_hi), run="T1", ref=REF["T1"],
        label="P", rq="RQ2", stat=f"H2b: median per-seed AULC gain VQC-L4 - VQC-L1 (N<= {r.N_max_aulc})",
        source="results/tier1/analysis/h2_vqc_depth_gain.csv", query=f"d=={r.d}, dataset=='{r.dataset}'",
        panel=P(r.dataset, r.d), d=r.d, models="VQC-L4 vs VQC-L1", N=f"8-{r.N_max_aulc}", seeds=25, kind="s3",
        used="RQ2 answer; Results 4.2; Fig. 2b" if r.dataset == "two_curves" else "Fig. 2b")
    if np.isfinite(r.tc_minus_this_median_gain):
        add(f"T1.H2b.tc_minus.{P(r.dataset, r.d)}", r.tc_minus_this_median_gain, ci=(r.tc_minus_this_ci_lo, r.tc_minus_this_ci_hi),
            run="T1", ref=REF["T1"], label="P", rq="RQ2", stat="H2b: Two Curves gain minus this dataset's gain",
            source="results/tier1/analysis/h2_vqc_depth_gain.csv", query=f"d=={r.d}, dataset=='{r.dataset}' -> tc_minus_this_*",
            panel=P(r.dataset, r.d), d=r.d, kind="s3")
h3 = rd("results/tier1/analysis/h3_win_loss.csv")
for r in h3.itertuples():
    add(f"T1.H3.{P(r.dataset, r.d)}.{r.quantum_model}", r.median_diff, ci=(r.ci_lo, r.ci_hi), run="T1", ref=REF["T1"],
        label="P", rq="RQ3", stat=f"H3: median paired AULC difference vs best classical ({r.best_classical}); result={r.result}",
        source="results/tier1/analysis/h3_win_loss.csv", query=f"dataset=='{r.dataset}', d=={r.d}, quantum_model=='{r.quantum_model}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.quantum_model} vs {r.best_classical}", N=f"8-{r.N_max_aulc}", seeds=25,
        kind="s3", note=f"Holm p={fmt(r.p_holm, 'p')} ({r.result})",
        used="abstract; RQ3 answer; Results 4.3" if (r.dataset == "adhoc_zz" and r.quantum_model == "QSVM-ZZ") else "Fig. 3a")
for res in ("win", "loss", "tie"):
    add(f"T1.H3.count.{res}", int((h3.result == res).sum()), run="T1", ref=REF["T1"], label="P", rq="RQ3",
        stat=f"H3: number of {res}s among 48 quantum-vs-best-classical contrasts", source="results/tier1/analysis/h3_win_loss.csv",
        query=f"result=='{res}'", kind="int", used="Table 3")
    add(f"T1.H3.count_offadhoc.{res}", int(((h3.result == res) & (h3.dataset != "adhoc_zz")).sum()), run="T1", ref=REF["T1"],
        label="P", rq="RQ3", stat=f"H3: {res}s off Ad-hoc ZZ (36 contrasts)", source="results/tier1/analysis/h3_win_loss.csv",
        query=f"result=='{res}' & dataset!='adhoc_zz'", kind="int")
bc_t1 = h3.groupby(["dataset", "d"]).best_classical.first().to_dict()
for (ds, d), m in bc_t1.items():
    add(f"T1.bestclassical.{P(ds, d)}", m, run="T1", ref=REF["T1"], label="P", rq="RQ3",
        stat="best tuned classical model of the panel (highest median AULC among the 5 classical models)",
        source="results/tier1/analysis/h3_win_loss.csv", query=f"dataset=='{ds}', d=={d} -> best_classical", panel=P(ds, d), d=d,
        kind="str", display=m)
pt = rd("results/tier1/analysis/paired_tests_aulc.csv")
for r in pt[pt.family == "quantum_vs_RBF-SVM"].itertuples():
    add(f"T1.vsRBFSVM.{P(r.dataset, r.d)}.{r.model_a}", r.median_diff, ci=(r.ci_lo, r.ci_hi), run="T1", ref=REF["T1"],
        label="P", rq="RQ3", stat="exploratory: median paired AULC difference quantum - RBF-SVM (Holm over 48)",
        source="results/tier1/analysis/paired_tests_aulc.csv", query=f"family=='quantum_vs_RBF-SVM', dataset=='{r.dataset}', d=={r.d}, model_a=='{r.model_a}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} vs RBF-SVM", N=f"8-{r.N_max_aulc}", seeds=25, kind="s3",
        note=f"Holm p={fmt(r.p_holm, 'p')}; {r.verdict}")
h4 = rd("results/tier1/analysis/h4_random_labels.csv")
h4_16 = h4[h4.N == 16]
add("T1.H4a.cells_met", int((h4_16.train_acc_t0_median >= 0.9).sum()), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="H4a: model x panel cells (of 88) with median random-label train accuracy at threshold 0 >= 0.90 at N=16",
    source="results/tier1/analysis/h4_random_labels.csv", query="N==16 & train_acc_t0_median>=0.9", kind="int", used="Table 3")
add("T1.H4a.fraction", V["H4a"]["fraction_model_panels_fit_random_labels"], run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="H4a: fraction of the 88 cells meeting the rule", source=VS, query="H4a.fraction_model_panels_fit_random_labels", kind="pct1")
for m in T1_MODELS:
    s = h4_16[h4_16.model == m]
    add(f"T1.H4a.panels_fit.{m}", int((s.train_acc_t0_median >= 0.9).sum()), run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat=f"H4a: panels (of 8) where {m} fits random labels (median train acc@0 >= 0.90, N=16)",
        source="results/tier1/analysis/h4_random_labels.csv", query=f"N==16 & model=='{m}' & train_acc_t0_median>=0.9",
        models=m, kind="int")
add("T1.H4a.test_auc_min", h4.test_auc_median.min(), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="H4a: lowest median random-label test AUC (all cells, N=16 and 64)", source="results/tier1/analysis/h4_random_labels.csv",
    query="min(test_auc_median)")
add("T1.H4a.test_auc_max", h4.test_auc_median.max(), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="H4a: highest median random-label test AUC (all cells)", source="results/tier1/analysis/h4_random_labels.csv",
    query="max(test_auc_median)")
for r in h4.itertuples():
    add(f"T1.H4a.{P(r.dataset, r.d)}.{r.model}.N{r.N}", r.train_acc_t0_median, run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat="random-label median train accuracy at threshold 0", source="results/tier1/analysis/h4_random_labels.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}', N=={r.N}", panel=P(r.dataset, r.d), d=r.d, models=r.model,
        N=r.N, seeds=r.n_seeds, note=f"train AUC {f3(r.train_auc_median)}; test AUC {f3(r.test_auc_median)}")
h4c = rd("results/tier1/analysis/h4_gap_correlations.csv")
for r in h4c.itertuples():
    add(f"T1.H4b.rho_sK.{r.scope}", r.rho_gap_sqrt_sK_over_N, run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat="H4b: Spearman rho(gap, sqrt(s_K/N))", source="results/tier1/analysis/h4_gap_correlations.csv",
        query=f"scope=='{r.scope}'", kind="s3")
    add(f"T1.H4b.rho_T.{r.scope}", r.rho_gap_sqrt_T_over_N, run="T1", ref=REF["T1"], label="P", rq="RQ1",
        stat="H4b: Spearman rho(gap, sqrt(T/N))", source="results/tier1/analysis/h4_gap_correlations.csv",
        query=f"scope=='{r.scope}'", kind="s3")
    add(f"T1.H4b.diff.{r.scope}", r.rho_diff, ci=(r.rho_diff_ci_lo, r.rho_diff_ci_hi), run="T1", ref=REF["T1"], label="P",
        rq="RQ1", stat="H4b: rho_sK - rho_T with seed-cluster bootstrap 95 % CI",
        source="results/tier1/analysis/h4_gap_correlations.csv", query=f"scope=='{r.scope}'", kind="s3")
sv = rd("results/tier1/analysis/sensitivity_verdict_comparison.csv")
add("T1.sens.unchanged", int(sv.same.sum()), run="T1", ref=REF["T1"], label="P", stat="verdicts unchanged when all models are truncated at N<=512 (of 7)",
    source="results/tier1/analysis/sensitivity_verdict_comparison.csv", query="sum(same)", kind="int", used="Setup 3.6; Table 3")
# exploratory Tier 1 tables (power law, N_target): rows per model x panel
pl = rd("results/tier1/analysis/power_law_fits.csv")
for r in pl.itertuples():
    add(f"T1.powerlaw.alpha.{P(r.dataset, r.d)}.{r.model}", r.alpha_median, ci=(r.alpha_ci_lo, r.alpha_ci_hi), run="T1",
        ref=REF["T1"], label="P", stat="exploratory: power-law exponent alpha of 1-AUC = a N^-alpha + eps_inf (median over seeds)",
        source="results/tier1/analysis/power_law_fits.csv", query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}'",
        panel=P(r.dataset, r.d), d=r.d, models=r.model, N=f"8-{r.N_max}", kind="f3")
nt = rd("results/tier1/analysis/n_target.csv")
for r in nt.itertuples():
    add(f"T1.Ntarget.{P(r.dataset, r.d)}.{r.model}", r.N_target if np.isfinite(r.N_target) else np.nan, run="T1", ref=REF["T1"],
        label="P", stat="exploratory: smallest N reaching 90 % of the best model's median AUC at N=512",
        source="results/tier1/analysis/n_target.csv", query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}'",
        panel=P(r.dataset, r.d), d=r.d, models=r.model, kind="int", display="not reached" if not np.isfinite(r.N_target) else f"{int(r.N_target)}")
ct = rd("results/tier1/analysis/cost_table.csv")
for m, g in ct.groupby("model"):
    add(f"T1.cost.hours.{m}", g.cpu_hours_total.sum() if "cpu_hours_total" in g else np.nan, run="T1", ref=REF["T1"], label="DES",
        stat="Tier 1 compute by model (cost_table cpu_hours_total, summed over d and N)",
        source="results/tier1/analysis/cost_table.csv", query=f"model=='{m}' -> sum(cpu_hours_total)", models=m, kind="f1")
gd = rd("results/tier1/analysis/geometric_difference.csv")
for emb, g in gd.groupby("embedding"):
    add(f"T1.gCQ.{emb}.min", g.g_CQ.min(), run="T1", ref=REF["T1"], label="P", stat=f"exploratory: geometric difference g_CQ ({emb} vs RBF), minimum over panels, gamma, c, lambda",
        source="results/tier1/analysis/geometric_difference.csv", query=f"embedding=='{emb}' -> min(g_CQ)", kind="f2")
    add(f"T1.gCQ.{emb}.max", g.g_CQ.max(), run="T1", ref=REF["T1"], label="P", stat=f"exploratory: geometric difference g_CQ ({emb} vs RBF), maximum",
        source="results/tier1/analysis/geometric_difference.csv", query=f"embedding=='{emb}' -> max(g_CQ)", kind="f2")
gd.to_csv(OUT / "tables/appendix_geometric_difference.csv", index=False)

# ============================================================================= M1 (registered) + post-hoc anisotropy
mc = rd("results/followup/m1_robustness/contrasts.csv")
for r in mc.itertuples():
    add(f"M1.{r.family}.{P(r.dataset, r.d)}.{r.model_a}[{r.grid_a}]-{r.model_b}[{r.grid_b}]", r.median_diff, ci=(r.ci_lo, r.ci_hi),
        run="M1", ref=REF["M"], label="R", rq="RQ2/RQ3", stat=f"M1 ({r.family}): median paired AULC difference",
        source="results/followup/m1_robustness/contrasts.csv",
        query=f"family=='{r.family}', dataset=='{r.dataset}', d=={r.d}, model_a=='{r.model_a}', grid_a=='{r.grid_a}', model_b=='{r.model_b}', grid_b=='{r.grid_b}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} ({r.grid_a}) vs {r.model_b} ({r.grid_b})", N="8-1024", seeds=r.n_seeds,
        kind="s3")
br = json.load(open(REPO / "results/followup/m1_robustness/branch.json"))
add("M1.branch.n_within", br["n_within_0.01_or_better"], run="M1", ref=REF["M"], label="R", rq="RQ3",
    stat="M1 branch rule: contrasts (of 12) with ZZ - RBF >= -0.01 on the widened grid", source="results/followup/m1_robustness/branch.json",
    query="n_within_0.01_or_better", kind="int", note=f"branch = {br['branch']}", used="Table 3; Results 5")
add("M1.branch.outcome", br["branch"], run="M1", ref=REF["M"], label="R", rq="RQ3", stat="M1 branch outcome",
    source="results/followup/m1_robustness/branch.json", query="branch", kind="str", display=br["branch"])
ge = rd("results/followup/m1_robustness/grid_edges.csv")
for r in ge.itertuples():
    add(f"M1.edge.{r.model}.{r.param}.{P(r.dataset, r.d)}", r.share_min_N_ge_256, ci=(np.nan, np.nan), run="M1", ref=REF["M"],
        label="R", stat=f"M1 widened grid: share of runs at N>=256 selecting the smallest {r.param}",
        source="results/followup/m1_robustness/grid_edges.csv", query=f"model=='{r.model}', param=='{r.param}', dataset=='{r.dataset}', d=={r.d} -> share_min_N_ge_256",
        panel=P(r.dataset, r.d), d=r.d, models=r.model, N=">=256", kind="pct0",
        note=f"share at largest value (N>=256): {fmt(r.share_max_N_ge_256, 'pct0')}")
G = json.load(open(REPO / "results/followup/m1_dense/zz_metric_G.json"))
for dk in ("d4", "d8"):
    Gm = np.asarray(G[dk]["G"], float)
    dd = Gm.shape[0]
    offd = float(Gm[~np.eye(dd, dtype=bool)].mean())
    a_ = float(np.diag(Gm).mean()) - offd
    add(f"M1.G.{dk}.a", a_, run="M1", ref=REF["M"], label="R", stat=f"small-gamma ZZ metric G = aI + b11^T: a ({dk})",
        source="results/followup/m1_dense/zz_metric_G.json", query=f"{dk}.G: mean(diag) - mean(offdiag)", kind="f2", used="Section 5; Number bank")
    add(f"M1.G.{dk}.b", offd, run="M1", ref=REF["M"], label="R", stat=f"small-gamma ZZ metric G = aI + b11^T: b ({dk})",
        source="results/followup/m1_dense/zz_metric_G.json", query=f"{dk}.G: mean(offdiag)", kind="f2", used="Section 5; Number bank")
    add(f"M1.G.{dk}.offdiag_spread", float(Gm[~np.eye(dd, dtype=bool)].std()), run="M1", ref=REF["M"], label="R",
        stat=f"std of the off-diagonal entries of G ({dk}); ~0 means G is exactly aI + b11^T", source="results/followup/m1_dense/zz_metric_G.json",
        query=f"{dk}.G: std(offdiag)", kind="sci")
    add(f"M1.G.{dk}.stretch", math.sqrt((a_ + dd * offd) / a_), run="M1", ref=REF["M"], label="R",
        stat=f"length-scale ratio sqrt((a + d b)/a) ({dk})", source="results/followup/m1_dense/zz_metric_G.json",
        query=f"sqrt((a+{dd}*b)/a)", kind="f1", used="Section 5")
sg = rd("results/followup/m1_dense/zz_small_gamma.csv")
smallest = sg[sg.gamma == sg.gamma.min()]
add("M1.smallgamma.relerr.min", smallest.rel_err_metric_gaussian.min(), run="M1", ref=REF["M"], label="R",
    stat=f"relative error of the anisotropic-Gaussian limit at gamma={sg.gamma.min():g}, minimum over panels",
    source="results/followup/m1_dense/zz_small_gamma.csv", query="gamma==min(gamma) -> min(rel_err_metric_gaussian)", kind="pct0")
add("M1.smallgamma.relerr.max", smallest.rel_err_metric_gaussian.max(), run="M1", ref=REF["M"], label="R",
    stat="same, maximum over panels", source="results/followup/m1_dense/zz_small_gamma.csv",
    query="gamma==min(gamma) -> max(rel_err_metric_gaussian)", kind="pct0")
dens = rd("results/followup/m1_robustness/dense_aulc.csv")
dens.to_csv(OUT / "tables/fig4_dense_bandwidth_curves.csv", index=False)
db = rd("results/followup/m1_robustness/dense_best_bandwidth.csv")
for r in db.itertuples():
    add(f"M1.densebest.{P(r.dataset, r.d)}.{r.family}", r.aulc_median, ci=(r.aulc_q1, r.aulc_q3), run="M1", ref=REF["M"], label="R",
        stat=f"dense fixed-bandwidth curves: best median AULC (bandwidth {r.bandwidth:g}; chosen on test AULC, descriptive); CI columns = IQR",
        source="results/followup/m1_robustness/dense_best_bandwidth.csv", query=f"dataset=='{r.dataset}', d=={r.d}, family=='{r.family}'",
        panel=P(r.dataset, r.d), d=r.d, models=r.family, kind="f3")
an = rd("results/followup/m1_anisotropy/summary.csv")
for r in an.itertuples():
    for col in ("zz_minus_rbf", "metric_minus_rbf", "zz_minus_metric", "zz_gain_below_dense_grid"):
        add(f"PH.aniso.{P(r.dataset, r.d)}.{col}", getattr(r, col), run="PH", ref=REF["PH38"], label="PH", rq="RQ3",
            stat=f"post hoc anisotropy check: {col} (best fixed bandwidth chosen on test AULC; descriptive)",
            source="results/followup/m1_anisotropy/summary.csv", query=f"dataset=='{r.dataset}', d=={r.d} -> {col}",
            panel=P(r.dataset, r.d), d=r.d, kind="s3")

# ============================================================================= M2 spectral diagnostics + MAGIC checks
cor = rd("results/followup/m2_spectral/correlations.csv")
for r in cor.itertuples():
    add(f"M2.rho.{r.scope.replace(' ', '_')}.{r.measure}", r.rho_pooled, run="M2", ref=REF["M"], label="R", rq="RQ1",
        stat=f"M2: Spearman rho(gap, {r.measure}) pooled; note = mean within-cell rho", source="results/followup/m2_spectral/correlations.csv",
        query=f"scope=='{r.scope}', measure=='{r.measure}' -> rho_pooled", kind="s2",
        note=f"within (dataset,d,N) cells: {fmt(r.rho_within_cell_mean, 's2')} over {r.n_cells} cells")
ms = rd("results/followup/m2_spectral/magic_summary.csv")
for r in ms.itertuples():
    add(f"M2.magic.{r.eigen_sample}.{r.prediction}.relerr", r.median_signed_rel_err, run="M2", ref=REF["M"], label="R", rq="RQ1",
        stat="M2 MAGIC check: median signed relative error of the eigenlearning prediction", source="results/followup/m2_spectral/magic_summary.csv",
        query=f"eigen_sample=='{r.eigen_sample}', prediction=='{r.prediction}'", kind="s3", note=f"R^2(log) = {fmt(r.R2_log, 'f3')}")
    add(f"M2.magic.{r.eigen_sample}.{r.prediction}.R2", r.R2_log, run="M2", ref=REF["M"], label="R", rq="RQ1",
        stat="M2 MAGIC check: R^2 (log)", source="results/followup/m2_spectral/magic_summary.csv",
        query=f"eigen_sample=='{r.eigen_sample}', prediction=='{r.prediction}' -> R2_log", kind="f3")
mb = rd("results/followup/m2_spectral/magic_balanced_summary.csv")
for i, r in enumerate(mb.itertuples()):
    add(f"PH.magicbal.{r.prediction}.{r.measured_on}.relerr", r.median_signed_rel_err, run="PH", ref=REF["PH38"], label="PH", rq="RQ1",
        stat="post hoc MAGIC class-balance check (one draw): median signed relative error", source="results/followup/m2_spectral/magic_balanced_summary.csv",
        query=f"prediction=='{r.prediction}', measured_on=='{r.measured_on}'", kind="s3", note=f"R^2(log) {fmt(r.R2_log, 'f3')}")
    add(f"PH.magicbal.{r.prediction}.{r.measured_on}.R2", r.R2_log, run="PH", ref=REF["PH38"], label="PH", rq="RQ1",
        stat="post hoc MAGIC class-balance check (one draw): R^2 (log)", source="results/followup/m2_spectral/magic_balanced_summary.csv",
        query=f"prediction=='{r.prediction}', measured_on=='{r.measured_on}' -> R2_log", kind="f3")
a1 = rd("results/followup/m2_spectral/magic_balanced_subsamples_spread.csv")
for r in a1.itertuples():
    tag = "like" if "balanced test" in r.comparison else "fulltest"
    for col, k in (("rel_min", "s3"), ("rel_max", "s3"), ("R2_min", "f2"), ("R2_max", "f2"), ("rel_spread", "f3")):
        add(f"A1.{tag}.{col}", getattr(r, col), run="PH", ref=REF["PH41"], label="PH", rq="RQ1",
            stat=f"A1 (5 balanced subsamples, {r.comparison}): {col}", source="results/followup/m2_spectral/magic_balanced_subsamples_spread.csv",
            query=f"comparison=='{r.comparison}' -> {col}", kind=k, note=r.A1_verdict, used="Number bank; App. C" if tag == "like" else "")
add("A1.verdict", a1.A1_verdict.iloc[0], run="PH", ref=REF["PH41"], label="PH", stat="A1 verdict (rule: spread > 0.02 -> illustration only)",
    source="results/followup/m2_spectral/magic_balanced_subsamples_spread.csv", query="A1_verdict", kind="str", display=a1.A1_verdict.iloc[0])

# ============================================================================= M3 scaling
fits = rd("results/followup/m3_dsweep/fits.csv")
fits.to_csv(OUT / "tables/fig5_scaling_fits.csv", index=False)
rd("results/followup/m3_dsweep/kernels.csv").to_csv(OUT / "tables/fig5_kernel_concentration.csv", index=False)
rd("results/followup/m3_dsweep/vqc_gradients.csv").to_csv(OUT / "tables/fig5_vqc_gradients.csv", index=False)
for i, r in enumerate(fits.itertuples()):
    idn = f"M3.fit.{r.quantity}.L{'' if pd.isna(r.L) else int(r.L)}.g{r.gamma:g}.{'' if pd.isna(r.embedding) else r.embedding}.{'' if pd.isna(r.dataset) else r.dataset}"
    add(idn, r.factor_per_qubit, run="M3", ref=REF["M"], label="R", rq="RQ1",
        stat=f"M3: factor per qubit of {r.quantity} (fit over d>=4; slope log2 {r.slope_log2_per_qubit:.3f} +- {r.slope_se:.3f})",
        source="results/followup/m3_dsweep/fits.csv", query=f"row {i}: quantity=='{r.quantity}', L={r.L}, gamma={r.gamma}, embedding={r.embedding}, dataset={r.dataset}",
        kind="f2", models=str(r.embedding) if not pd.isna(r.embedding) else f"VQC L={r.L}")
kz = fits[(fits.quantity.str.contains("var")) & (fits.embedding == "zz") & (fits.gamma >= 0.5)]
if len(kz):
    add("M3.zz.var_factor.min", kz.factor_per_qubit.min(), run="M3", ref=REF["M"], label="R", rq="RQ1",
        stat="M3: ZZ Gram off-diagonal variance factor per qubit, gamma >= 0.5, minimum over datasets/gamma",
        source="results/followup/m3_dsweep/fits.csv", query="embedding=='zz' & gamma>=0.5 & quantity contains 'var' -> min", kind="f2",
        used="Section 5; Number bank")
    add("M3.zz.var_factor.max", kz.factor_per_qubit.max(), run="M3", ref=REF["M"], label="R", rq="RQ1",
        stat="same, maximum", source="results/followup/m3_dsweep/fits.csv", query="same -> max", kind="f2", used="Section 5")
vg = fits[(fits.quantity == "vqc_grad_var")]
for L in (1, 4):
    s = vg[vg.L == L]
    for gmm in sorted(s.gamma.unique()):
        add(f"M3.vqc.gradvar_factor.L{L}.g{gmm:g}", float(s[s.gamma == gmm].factor_per_qubit.iloc[0]), run="M3", ref=REF["M"], label="R",
            rq="RQ1", stat=f"M3: VQC gradient-variance factor per qubit (L={L}, gamma={gmm:g})", source="results/followup/m3_dsweep/fits.csv",
            query=f"quantity=='vqc_grad_var' & L=={L} & gamma=={gmm}", kind="f2", used="Section 5" if L == 4 else "")

# ============================================================================= M4 double descent
m4 = rd("results/followup/m4_double_descent/summary.csv")
m4.to_csv(OUT / "tables/appendix_M4_double_descent_summary.csv", index=False)
rd("results/followup/m4_double_descent/curves.csv").to_csv(OUT / "tables/appendix_M4_curves.csv", index=False)
for pref, lab in (("P1", "P1"), ("P2", "P2"), ("P3", "P3")):
    s = m4[m4.prediction.fillna("").str.startswith(pref)]
    add(f"M4.{pref}.met", int(s.met.sum()), run="M4", ref=REF["M"], label="R", rq="RQ1",
        stat=f"M4 {pref}: cells meeting the prediction (of {len(s)})", source="results/followup/m4_double_descent/summary.csv",
        query=f"prediction startswith '{pref}' -> sum(met)", kind="int", note=f"of {len(s)}", used="RQ1 answer; Table 3")
    add(f"M4.{pref}.cells", len(s), run="M4", ref=REF["M"], label="R", rq="RQ1", stat=f"M4 {pref}: number of cells",
        source="results/followup/m4_double_descent/summary.csv", query=f"prediction startswith '{pref}' -> count", kind="int")
zzc = m4[m4.kernel == "QKRR-ZZ"]
add("M4.theory_places_peak.zz", int((zzc.argmax_N_theory == zzc.argmax_N_measured).sum()), run="M4", ref=REF["M"], label="R",
    stat=f"M4: ZZ cells (of {len(zzc)}) where eigenlearning theory puts the peak at the measured N",
    source="results/followup/m4_double_descent/summary.csv", query="kernel=='QKRR-ZZ' & argmax_N_theory==argmax_N_measured", kind="int")
add("M4.theory_places_peak.all", int((m4.argmax_N_theory == m4.argmax_N_measured).sum()), run="M4", ref=REF["M"], label="R",
    stat=f"M4: all cells (of {len(m4)}) where theory and measurement agree on the peak N",
    source="results/followup/m4_double_descent/summary.csv", query="argmax_N_theory==argmax_N_measured", kind="int")
for r in m4.itertuples():
    add(f"M4.peak.{SHORT[r.dataset]}.d{r.d}.{r.kernel}.p{r.param:g}", r.argmax_N_measured, run="M4", ref=REF["M"], label="R",
        stat=f"M4: N of maximal mean test MSE ({r.prediction}); met={r.met}", source="results/followup/m4_double_descent/summary.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, kernel=='{r.kernel}', param=={r.param}", panel=f"{SHORT[r.dataset]}-{r.d}", d=r.d,
        models=r.kernel, kind="int", note=f"theory argmax {r.argmax_N_theory}; peak MSE {fmt(r.peak_mse, 'f2')}")

# ============================================================================= M5 equivalence (+ margins recomputed)
tm = rd("results/followup/m5_equivalence/tost.csv")
A_T1c = {512: per_seed_aulc(T1, 512)}
M5ROWS = []
for fam, pairs in (("angle_vs_rbf", [("QSVM-Angle", "RBF-SVM"), ("QKRR-Angle", "RBF-KRR")]),
                   ("angle_vs_vqc", [("QSVM-Angle", "VQC-L4"), ("QKRR-Angle", "VQC-L4")])):
    rows = []
    for ma, mb in pairs:
        for ds, d in ALLP:
            nm = 512 if (mb.startswith("VQC") and d == 8) else 1024
            tab = A_T1 if nm == 1024 else A_T1c[512]
            diff = paired(sel(tab, ds, d, ma), sel(tab, ds, d, mb))
            r = {"family": fam, "dataset": ds, "d": d, "model_a": ma, "model_b": mb, "N_max": nm, "median_diff": float(np.median(diff))}
            for mg in (0.005, 0.01, 0.02):
                r[f"p_{mg}"] = tost(diff, mg)
            rows.append(r)
    t = pd.DataFrame(rows)
    for mg in (0.005, 0.01, 0.02):
        t[f"holm_{mg}"] = holm(t[f"p_{mg}"].values)
        t[f"equiv_{mg}"] = t[f"holm_{mg}"] < 0.05
    M5ROWS.append(t)
M5T = pd.concat(M5ROWS, ignore_index=True)
chk = M5T.merge(tm, on=["family", "dataset", "d", "model_a", "model_b"])
log("SELF-CHECK M5 TOST p at 0.01 recomputed vs tost.csv: max |diff| =", float(np.max(np.abs(chk["p_0.01"] - chk.p_tost))),
    "; equivalence flags identical:", bool((chk["equiv_0.01"] == chk.equivalent).all()))
M5T = M5T.merge(tm[["family", "dataset", "d", "model_a", "model_b", "ci90_lo", "ci90_hi"]], on=["family", "dataset", "d", "model_a", "model_b"])
M5T.to_csv(OUT / "tables/M5_tost_three_margins.csv", index=False)
for r in M5T.to_dict("records"):
    base = f"M5.{r['family']}.{P(r['dataset'], r['d'])}.{r['model_a']}-{r['model_b']}"
    rqx = "RQ2" if "vqc" in r["family"] else "RQ3"
    add(base, r["median_diff"], ci=(r["ci90_lo"], r["ci90_hi"]), run="M5", ref=REF["M"], label="R", rq=rqx,
        stat=f"M5 TOST contrast: median paired AULC difference (N<= {r['N_max']}); CI = 90 % bootstrap (M5 file)",
        source="results/followup/m5_equivalence/tost.csv",
        query=f"family=='{r['family']}', dataset=='{r['dataset']}', d=={r['d']}, model_a=='{r['model_a']}', model_b=='{r['model_b']}'",
        panel=P(r["dataset"], r["d"]), d=r["d"], models=f"{r['model_a']} vs {r['model_b']}", N=f"8-{r['N_max']}", seeds=25, kind="s3")
    for mg in (0.005, 0.01, 0.02):
        add(f"{base}.tost{mg}", r[f"holm_{mg}"], run="M5" if mg == 0.01 else "PH",
            ref=REF["M"] if mg == 0.01 else REF["PH41"], label="R" if mg == 0.01 else "PH", rq=rqx,
            stat=f"TOST margin {mg}: Holm-adjusted p (family of 16); equivalent = {bool(r[f'equiv_{mg}'])}",
            source="results/tier1/analysis/aulc_per_seed.csv (+ runs_all for N<=512)", kind="p",
            query=f"two one-sided Wilcoxon (diff+m 'greater', diff-m 'less'), p=max, Holm within {r['family']}",
            panel=P(r["dataset"], r["d"]), d=r["d"], models=f"{r['model_a']} vs {r['model_b']}",
            note="registered margin" if mg == 0.01 else "sensitivity margin")
for fam in ("angle_vs_rbf", "angle_vs_vqc"):
    s = M5T[M5T.family == fam]
    for mg in (0.005, 0.01, 0.02):
        add(f"M5.{fam}.count{mg}", int(s[f"equiv_{mg}"].sum()), run="M5" if mg == 0.01 else "PH",
            ref=REF["M"] if mg == 0.01 else REF["PH41"], label="R" if mg == 0.01 else "PH", rq="RQ2" if "vqc" in fam else "RQ3",
            stat=f"{fam}: contrasts equivalent at margin {mg} (of 16)", source="computed from aulc_per_seed.csv (as M5)",
            query=f"family=='{fam}' & Holm p_TOST<0.05 at margin {mg}", kind="int",
            used="abstract; RQ answers; Write/Avoid" if mg == 0.01 else "Write/Avoid; reporting rules")
pc = rd("results/followup/m5_equivalence/per_N_contrasts.csv")
pc.to_csv(OUT / "tables/M5_per_N_contrasts.csv", index=False)
for r in pc.itertuples():
    add(f"M5.perN.{r.family}.{P(r.dataset, r.d)}.{r.model_a}-{r.model_b}.N{r.N}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="M5",
        ref=REF["M"], label="R", stat="M5 per-N: median paired test-AUC difference with 95 % bootstrap CI",
        source="results/followup/m5_equivalence/per_N_contrasts.csv",
        query=f"family=='{r.family}', dataset=='{r.dataset}', d=={r.d}, N=={r.N}, model_a=='{r.model_a}', model_b=='{r.model_b}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} vs {r.model_b}", N=r.N, seeds=r.n_seeds, kind="s3")

# ============================================================================= O1 phase features
o1 = rd("results/followup/o1_phase_features/comparison.csv")
o1.to_csv(OUT / "tables/O1_phase_features.csv", index=False)
for r in o1.itertuples():
    add(f"O1.{r.d}.{r.zz_model}.{r.classical_model}.{r.feature_set}", r.median_paired_diff, run="O1", ref=REF["M"], label="R", rq="RQ3",
        stat=f"O1: median paired AULC difference classical ({r.feature_set}) - {r.zz_model}",
        source="results/followup/o1_phase_features/comparison.csv",
        query=f"d=={r.d}, zz_model=='{r.zz_model}', classical_model=='{r.classical_model}', feature_set=='{r.feature_set}'",
        panel=f"ADHOC-{r.d}", d=r.d, models=f"{r.classical_model} vs {r.zz_model}", kind="s3",
        note=f"classical AULC {f3(r.median_aulc_classical)}; ZZ AULC {f3(r.median_aulc_zz)}")
ph = o1[o1.feature_set.isin(["phases", "trig_phases"])]
for d in (4, 8):
    s = ph[ph.d == d]
    add(f"O1.d{d}.gap_min", -s.median_paired_diff.max(), run="O1", ref=REF["M"], label="R", rq="RQ3",
        stat=f"O1: smallest shortfall of a classical model on phase features below the ZZ kernels (d={d})",
        source="results/followup/o1_phase_features/comparison.csv", query=f"d=={d}, feature_set in (phases, trig_phases) -> -max(median_paired_diff)",
        panel=f"ADHOC-{d}", d=d, kind="f2", used="abstract pillar (b); RQ3 answer" if d == 4 else "")
    add(f"O1.d{d}.gap_max", -s.median_paired_diff.min(), run="O1", ref=REF["M"], label="R", rq="RQ3",
        stat=f"O1: largest shortfall of a classical model on phase features below the ZZ kernels (d={d})",
        source="results/followup/o1_phase_features/comparison.csv", query=f"d=={d}, feature_set in (phases, trig_phases) -> -min(median_paired_diff)",
        panel=f"ADHOC-{d}", d=d, kind="f2", used="abstract pillar (b); RQ3 answer" if d == 4 else "")
    add(f"O1.d{d}.best_classical_aulc", s.median_aulc_classical.max(), run="O1", ref=REF["M"], label="R", rq="RQ3",
        stat=f"O1: best median AULC of any classical model on phase features (d={d})", source="results/followup/o1_phase_features/comparison.csv",
        query=f"d=={d}, feature_set in (phases, trig_phases) -> max(median_aulc_classical)", panel=f"ADHOC-{d}", d=d)

# ============================================================================= light cone (post hoc, #38)
lc = rd("results/followup/light_cone/feature_drop.csv")
lc.to_csv(OUT / "tables/appendix_light_cone.csv", index=False)
for r in lc.itertuples():
    add(f"PH.lightcone.{P(r.dataset, r.d)}.{r.model}.{r.drop}", r.median_loss, ci=(r.ci_lo, r.ci_hi), run="PH", ref=REF["PH38"], label="PH",
        rq="RQ2", stat=f"post hoc light-cone check: AULC lost by {r.model} when {r.drop}", source="results/followup/light_cone/feature_drop.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}', drop=='{r.drop}'", panel=P(r.dataset, r.d), d=r.d, models=r.model,
        seeds=r.n_seeds, kind="s3")

# ============================================================================= R2
r2c = rd("results/r39/analysis/r2_contrasts.csv")
for r in r2c.itertuples():
    fam = "reg" if r.family.startswith("registered") else ("enc" if "VQC-L4" == r.model_b else ("qkrr" if r.model_b == "QKRR-ZZ" else "bestc"))
    add(f"R2.{fam}.{P(r.dataset, r.d)}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R2", ref=REF["R"], label="R", rq="RQ2",
        stat=f"R2 {r.family}: median paired AULC difference {r.model_a} - {r.model_b} (N<= {r.N_max_aulc})",
        source="results/r39/analysis/r2_contrasts.csv", query=f"dataset=='{r.dataset}', d=={r.d}, model_b=='{r.model_b}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} vs {r.model_b}", N=f"8-{r.N_max_aulc}", seeds=r.n_seeds, kind="s3",
        note=f"Holm p in family {fmt(r.p_holm_in_family, 'p')}; medians {f3(r.median_a)} vs {f3(r.median_b)}",
        used="Follow-up verdicts; Fig. 2a" if fam == "reg" else "")
reg = r2c[r2c.family.str.startswith("registered")]
d4 = reg[reg.d == 4]
add("R2.rule.within002_d4", int((d4.median_diff.abs() <= 0.02).sum()), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2 rule: d=4 panels (of 4) with VQC-ZZ-L4 - QSVM-ZZ within +-0.02", source="results/r39/analysis/r2_contrasts.csv",
    query="registered family, d==4, |median_diff|<=0.02", kind="int", used="Title section; RQ2 answer")
add("R2.rule.within002_all", int((reg.median_diff.abs() <= 0.02).sum()), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2: panels (of 5) with VQC-ZZ-L4 - QSVM-ZZ within +-0.02", source="results/r39/analysis/r2_contrasts.csv",
    query="registered family, |median_diff|<=0.02", kind="int", used="abstract; RQ2 answer")
add("R2.rule.kernel_ahead", int((reg.ci95_hi < 0).sum()), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2: panels (of 5) where QSVM-ZZ is ahead (95 % CI of VQC-ZZ-L4 - QSVM-ZZ below 0)", source="results/r39/analysis/r2_contrasts.csv",
    query="registered family, ci95_hi<0", kind="int", used="RQ2 answer")
add("R2.rule.vqc_up", int(((reg.median_diff >= 0.02) & (reg.ci95_lo > 0)).sum()), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2 rule (a): panels with VQC-ZZ-L4 at least +0.02 ahead with CI above 0", source="results/r39/analysis/r2_contrasts.csv",
    query="registered family, median_diff>=0.02 & ci95_lo>0", kind="int")
ordreg = reg[reg.dataset != "adhoc_zz"]
add("R2.kernel_lead.ord.min", -ordreg.median_diff.max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2: smallest kernel lead (QSVM-ZZ - VQC-ZZ-L4) on the three ordinary d=4 panels", source="results/r39/analysis/r2_contrasts.csv",
    query="registered, dataset!='adhoc_zz' -> -max(median_diff)", kind="f3", used="RQ2 answer; Key findings")
add("R2.kernel_lead.ord.max", -ordreg.median_diff.min(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="R2: largest kernel lead on the three ordinary d=4 panels", source="results/r39/analysis/r2_contrasts.csv",
    query="registered, dataset!='adhoc_zz' -> -min(median_diff)", kind="f3", used="RQ2 answer; Key findings")
add("R2.branch", "b: title holds", run="R2", ref=REF["R"], label="R", rq="RQ2", stat="R2 registered branch",
    source="results/r39/analysis/summary.json", query="R2.branch", kind="str",
    display=json.load(open(REPO / "results/r39/analysis/summary.json"))["R2"]["branch"])
f2a = rd("results/r39/analysis/fig2a_family_vs_encoding.csv")
f2a.to_csv(OUT / "tables/fig2a_family_vs_encoding.csv", index=False)
for r in f2a.itertuples():
    k = {"family, angle encoding": "fam_angle", "family, ZZ encoding": "fam_zz", "encoding, VQC": "enc_vqc", "encoding, QSVM": "enc_qsvm"}[r.kind]
    add(f"R2.fig2a.{P(r.dataset, r.d)}.{k}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R2", ref=REF["R"], label="R", rq="RQ2",
        stat=f"Fig. 2a: {r.contrast} ({r.kind}), median paired AULC difference", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, kind=='{r.kind}'", panel=P(r.dataset, r.d), d=r.d, models=r.contrast,
        N=f"8-{r.N_max_aulc}", seeds=25, kind="s3", used="Fig. 2a")
d4f = f2a[f2a.d == 4]
enc = d4f[d4f.kind.str.startswith("encoding")].median_diff.abs()
famz = d4f[d4f.kind == "family, ZZ encoding"]
fama = d4f[d4f.kind == "family, angle encoding"]
add("R2.enc_effect.d4.min", enc.min(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="|encoding effect| at d=4 (either family, 4 panels): minimum", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
    query="d==4 & kind startswith 'encoding' -> min |median_diff|", kind="f2", used="abstract; RQ2 answer; pillar (a)")
add("R2.enc_effect.d4.max", enc.max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="|encoding effect| at d=4: maximum", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
    query="d==4 & kind startswith 'encoding' -> max |median_diff|", kind="f2", used="abstract; RQ2 answer; pillar (a)")
add("R2.fam_angle.d4.maxabs", fama.median_diff.abs().max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="|family effect| with the angle encoding at d=4: maximum over 4 panels", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
    query="d==4 & kind=='family, angle encoding' -> max |median_diff|", kind="f3")
fz_ord = famz[famz.dataset != "adhoc_zz"].median_diff.abs()
add("R2.fam_zz.d4ord.min", fz_ord.min(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="|family effect| with the ZZ encoding, d=4 ordinary panels: minimum", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
    query="d==4 & kind=='family, ZZ encoding' & dataset!='adhoc_zz' -> min |median_diff|", kind="f3")
add("R2.fam_zz.d4ord.max", fz_ord.max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="|family effect| with the ZZ encoding, d=4 ordinary panels: maximum", source="results/r39/analysis/fig2a_family_vs_encoding.csv",
    query="same -> max", kind="f3")
ratios = []
for ds in DS:
    s = d4f[d4f.dataset == ds]
    famx = s[s.kind.str.startswith("family")].median_diff.abs().max()
    for kk in ("encoding, VQC", "encoding, QSVM"):
        ratios.append(abs(float(s[s.kind == kk].median_diff.iloc[0])) / famx)
add("R2.ratio.min", min(ratios), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="encoding effect / family effect at d=4: minimum over 4 panels x 2 families (denominator = the larger |family effect| of the panel)",
    source="results/r39/analysis/fig2a_family_vs_encoding.csv", query="per d=4 panel: |enc_f| / max(|fam_angle|, |fam_zz|); min", kind="f1",
    used="pillar (a); Key findings 3")
add("R2.ratio.max", max(ratios), run="R2", ref=REF["R"], label="R", rq="RQ2", stat="same ratio, maximum",
    source="results/r39/analysis/fig2a_family_vs_encoding.csv", query="same; max", kind="f1", used="pillar (a); Key findings 3")
# R2 per N
r2n = rd("results/r39/analysis/r2_per_N_contrasts.csv")
for r in r2n.itertuples():
    add(f"R2.perN.{P(r.dataset, r.d)}.vs{r.vs}.N{r.N}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R2", ref=REF["R"], label="R", rq="RQ2",
        stat=f"R2 per N: median paired test-AUC difference VQC-ZZ-L4 - {r.vs}", source="results/r39/analysis/r2_per_N_contrasts.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, N=={r.N}, vs=='{r.vs}'", panel=P(r.dataset, r.d), d=r.d, models=f"VQC-ZZ-L4 vs {r.vs}",
        N=r.N, seeds=25, kind="s3")
rbc = rd("results/r39/analysis/r2_vqczz_vs_best_classical_per_N.csv")
rbc.to_csv(OUT / "tables/fig3b_vqczz_vs_best_classical_per_N.csv", index=False)
for r in rbc.itertuples():
    add(f"R2.adhoc_vs_bestN.d{r.d}.N{r.N}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R2", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R2 Ad-hoc: VQC-ZZ-L4 - best classical at that N ({r.best_classical_at_N}), median paired test-AUC difference",
        source="results/r39/analysis/r2_vqczz_vs_best_classical_per_N.csv", query=f"d=={r.d}, N=={r.N}", panel=f"ADHOC-{r.d}", d=r.d,
        models=f"VQC-ZZ-L4 vs {r.best_classical_at_N}", N=r.N, seeds=25, kind="s3")
rb8 = rbc[rbc.d == 8]
add("R2.adhoc8.vs_best.min", rb8.median_diff.min(), run="R2", ref=REF["R"], label="R", rq="RQ3",
    stat="R2 Ad-hoc d=8: VQC-ZZ-L4 - per-N best classical, minimum over N (chance level)", source="results/r39/analysis/r2_vqczz_vs_best_classical_per_N.csv",
    query="d==8 -> min(median_diff)", kind="s3")
add("R2.adhoc8.vs_best.max", rb8.median_diff.max(), run="R2", ref=REF["R"], label="R", rq="RQ3",
    stat="same, maximum", source="results/r39/analysis/r2_vqczz_vs_best_classical_per_N.csv", query="d==8 -> max(median_diff)", kind="s3")

f3a = h3.rename(columns={"quantum_model": "model"})[["dataset", "d", "model", "best_classical", "N_max_aulc", "median_diff", "ci_lo", "ci_hi", "p_holm", "result"]].copy()
f3a["source"] = "Tier 1 H3 (preregistered)"
zz = r2c[r2c.family.str.contains("best classical")].rename(columns={"model_a": "model", "model_b": "best_classical", "ci95_lo": "ci_lo", "ci95_hi": "ci_hi"})
zz = zz.assign(p_holm=zz.p_holm_in_family, result="(descriptive)", source="R2 (registered follow-up, descriptive)")[
    ["dataset", "d", "model", "best_classical", "N_max_aulc", "median_diff", "ci_lo", "ci_hi", "p_holm", "result", "source"]]
pd.concat([f3a, zz], ignore_index=True).assign(panel=lambda t: [P(a, b) for a, b in zip(t.dataset, t.d)]).to_csv(
    OUT / "tables/fig3a_quantum_minus_best_classical_AULC.csv", index=False)
# ============================================================================= R3 finite shots
r3 = rd("results/r39/analysis/r3_aulc_vs_shots.csv")
r3.to_csv(OUT / "tables/fig6_aulc_vs_shots.csv", index=False)
for r in r3.itertuples():
    base = dict(run="R3", ref=REF["R"], label="R", rq="RQ2/RQ3", source="results/r39/analysis/r3_aulc_vs_shots.csv",
                panel=P(r.dataset, r.d), d=r.d, models=r.model, seeds=25)
    q = f"shots=={r.shots}, dataset=='{r.dataset}', d=={r.d}, model=='{r.model}'"
    add(f"R3.loss.S{r.shots}.{P(r.dataset, r.d)}.{r.model}", r.loss_median, ci=(r.loss_ci95_lo, r.loss_ci95_hi),
        stat=f"R3: AULC loss (exact Tier 1 run - S={r.shots} run), median paired difference", query=q, kind="s3", used="Fig. 6; Table 4",
        **base)
    add(f"R3.aulc.S{r.shots}.{P(r.dataset, r.d)}.{r.model}", r.aulc_shots_median, stat=f"R3: median AULC at S={r.shots}",
        query=q + " -> aulc_shots_median", kind="f3", **base)
for S in (100, 1000, 10000):
    for m in QK:
        s = r3[(r3.shots == S) & (r3.model == m)]
        add(f"R3.lossmax.S{S}.{m}", s.loss_median.max(), run="R3", ref=REF["R"], label="R", rq="RQ2/RQ3",
            stat=f"R3: largest median AULC loss of {m} over the 8 panels at S={S}", source="results/r39/analysis/r3_aulc_vs_shots.csv",
            query=f"shots=={S} & model=='{m}' -> max(loss_median)", models=m, kind="f3",
            used="pillar (c); Key findings 10; RQ3 answer" if S in (1000, 10000) else "pillar (c)",
            note=f"panel {s.loc[s.loss_median.idxmax(), 'panel']}")
        add(f"R3.lossmin.S{S}.{m}", s.loss_median.min(), run="R3", ref=REF["R"], label="R", rq="RQ2/RQ3",
            stat=f"R3: smallest median AULC loss of {m} over the 8 panels at S={S}", source="results/r39/analysis/r3_aulc_vs_shots.csv",
            query=f"shots=={S} & model=='{m}' -> min(loss_median)", models=m, kind="s3")
qsvm1000 = r3[(r3.shots == 1000) & r3.model.str.startswith("QSVM")]
add("R3.qsvm.S1000.lossmax", qsvm1000.loss_median.max(), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3: largest AULC loss of either QSVM at S=1,000 (8 panels x 2 kernels)", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="shots==1000 & model in (QSVM-ZZ, QSVM-Angle) -> max(loss_median)", kind="f3", used="abstract; RQ3 answer; pillar (c)")
qsvm10k = r3[(r3.shots == 10000) & r3.model.str.startswith("QSVM")]
add("R3.qsvm.S10000.lossmax", qsvm10k.loss_median.max(), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3: largest AULC loss of either QSVM at S=10,000", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="shots==10000 & model startswith QSVM -> max(loss_median)", kind="f3", used="pillar (c)")
qkrr1000 = r3[(r3.shots == 1000) & r3.model.str.startswith("QKRR")]
add("R3.qkrr.S1000.lossmax", qkrr1000.loss_median.max(), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3: largest AULC loss of either QKRR at S=1,000", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="shots==1000 & model startswith QKRR -> max(loss_median)", kind="f3", used="pillar (c); Contributions 4")
p3a = r3[(r3.shots == 1000) & r3.model.isin(["QSVM-Angle", "QKRR-Angle"])]
add("R3.P3a.met", int((p3a.loss_median < 0.01).sum()), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3 P3a: cells (of 16) where the Angle kernel loses < 0.01 AULC at S=1,000", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="shots==1000 & model in Angle kernels & loss_median<0.01", kind="int", used="Table 3; pillar (c)")
for m in ("QSVM-Angle", "QKRR-Angle"):
    add(f"R3.P3a.met.{m}", int((p3a[p3a.model == m].loss_median < 0.01).sum()), run="R3", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R3 P3a split: panels (of 8) where {m} loses < 0.01 at S=1,000", source="results/r39/analysis/r3_aulc_vs_shots.csv",
        query=f"shots==1000 & model=='{m}' & loss_median<0.01", kind="int", models=m)
p3b = r3[r3.shots.isin([100, 1000]) & (r3.d == 8) & r3.model.isin(["QSVM-ZZ", "QKRR-ZZ"])]
add("R3.P3b.met", int((p3b.aulc_shots_median <= 0.55).sum()), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3 P3b: cells (of 16) where ZZ at d=8 is at or below 0.55 AULC at S<=1,000", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="shots in (100,1000) & d==8 & ZZ kernels & aulc_shots_median<=0.55", kind="int", used="Table 3; pillar (c)")
p3bo = p3b[p3b.dataset != "adhoc_zz"]
add("R3.P3b.ord.min", p3bo.aulc_shots_median.min(), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="R3: lowest median AULC of a ZZ kernel at d=8, S<=1,000, ordinary panels", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="P3b cells with dataset!='adhoc_zz' -> min(aulc_shots_median)", kind="f2", used="pillar (c)")
add("R3.P3b.ord.max", p3bo.aulc_shots_median.max(), run="R3", ref=REF["R"], label="R", rq="RQ3",
    stat="same, highest", source="results/r39/analysis/r3_aulc_vs_shots.csv", query="same -> max", kind="f2", used="pillar (c)")
ph8 = r3[(r3.d == 8) & r3.model.isin(["QSVM-ZZ", "QKRR-ZZ"]) & (r3.dataset != "adhoc_zz")]
add("R3.zz_d8.ord.lossmax_S100", ph8[ph8.shots == 100].loss_median.max(), run="R3", ref=REF["R"], label="R",
    stat="R3: largest AULC loss of a ZZ kernel at d=8 on ordinary panels, S=100", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="d==8 & ZZ & ordinary & shots==100 -> max(loss_median)", kind="f3")
add("R3.zz_d8.ord.lossmax_S1000", ph8[ph8.shots == 1000].loss_median.max(), run="R3", ref=REF["R"], label="R",
    stat="same at S=1,000", source="results/r39/analysis/r3_aulc_vs_shots.csv", query="... shots==1000 -> max(loss_median)", kind="f3")
adz8 = r3[(r3.d == 8) & r3.model.isin(["QSVM-ZZ", "QKRR-ZZ"]) & (r3.dataset == "adhoc_zz")]
add("R3.adhoc8.exact_aulc.max", adz8.aulc_exact_median.max(), run="R3", ref=REF["R"], label="R",
    stat="R3: exact (Tier 1) AULC of the ZZ kernels on Ad-hoc d=8 (the P3b cells that met the rule)", source="results/r39/analysis/r3_aulc_vs_shots.csv",
    query="d==8 & ZZ & adhoc -> max(aulc_exact_median)", kind="f2")

# ============================================================================= R4 width-matched grid
r4b = rd("results/r39/analysis/r4_branch_contrasts.csv")
for r in r4b.itertuples():
    add(f"R4.branch.{P(r.dataset, r.d)}.{r.model_a}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R4", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R4 branch contrast: median paired AULC difference {r.model_a} - {r.model_b} (width-matched grid)",
        source="results/r39/analysis/r4_branch_contrasts.csv", query=f"dataset=='{r.dataset}', d=={r.d}, model_a=='{r.model_a}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} vs {r.model_b}", N="8-1024", seeds=25, kind="s3", used="Table 4")
add("R4.branch.n_ge", int((r4b.median_diff >= -0.01).sum()), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4 branch rule: contrasts (of 12) with ZZ - RBF >= -0.01", source="results/r39/analysis/r4_branch_contrasts.csv",
    query="median_diff>=-0.01", kind="int", used="Table 3; Table 4")
add("R4.resid.min", -r4b.median_diff.max(), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: smallest ZZ shortfall below RBF (width-matched grid, 12 contrasts)", source="results/r39/analysis/r4_branch_contrasts.csv",
    query="-max(median_diff)", kind="f3", used="Section 5; Claim register 24")
add("R4.resid.max", -r4b.median_diff.min(), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: largest ZZ shortfall below RBF", source="results/r39/analysis/r4_branch_contrasts.csv", query="-min(median_diff)", kind="f3",
    used="Section 5; Claim register 24")
add("R4.resid.median", -float(np.median(r4b.median_diff)), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: median ZZ shortfall below RBF over the 12 contrasts", source="results/r39/analysis/r4_branch_contrasts.csv",
    query="-median(median_diff)", kind="f3", used="Section 5")
r4t = rd("results/r39/analysis/r4_angle_vs_rbf_tost.csv")
r4t.to_csv(OUT / "tables/R4_angle_vs_rbf_tost.csv", index=False)
for r in r4t.to_dict("records"):
    base = f"R4.tost.{P(r['dataset'], r['d'])}.{r['model_a']}"
    add(base, r["median_diff"], ci=(r["ci90_lo"], r["ci90_hi"]), run="R4", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R4: median paired AULC difference {r['model_a']} - {r['model_b']}; CI = 90 % bootstrap",
        source="results/r39/analysis/r4_angle_vs_rbf_tost.csv", query=f"dataset=='{r['dataset']}', d=={r['d']}, model_a=='{r['model_a']}'",
        panel=P(r["dataset"], r["d"]), d=r["d"], models=f"{r['model_a']} vs {r['model_b']}", seeds=25, kind="s3")
    for mg in (0.005, 0.01, 0.02):
        add(f"{base}.tost{mg}", r[f"p_tost_{mg}"], run="R4" if mg == 0.01 else "PH",
            ref=REF["R"] if mg == 0.01 else REF["PH41"], label="R" if mg == 0.01 else "PH", rq="RQ3",
            stat=f"R4 TOST margin {mg}: raw p_TOST (Holm within 16); equivalent = {bool(r[f'equiv_{mg}'])}",
            source="results/r39/analysis/r4_angle_vs_rbf_tost.csv", query=f"p_tost_{mg}, equiv_{mg}", panel=P(r["dataset"], r["d"]), d=r["d"],
            models=f"{r['model_a']} vs {r['model_b']}", kind="p")
for mg in (0.005, 0.01, 0.02):
    add(f"R4.tost.count{mg}", int(r4t[f"equiv_{mg}"].sum()), run="R4" if mg == 0.01 else "PH", ref=REF["R"] if mg == 0.01 else REF["PH41"],
        label="R" if mg == 0.01 else "PH", rq="RQ3", stat=f"R4: Angle vs RBF contrasts equivalent at margin {mg} (of 16)",
        source="results/r39/analysis/r4_angle_vs_rbf_tost.csv", query=f"sum(equiv_{mg})", kind="int", used="Write/Avoid; RQ3 answer")
r4g = rd("results/r39/analysis/r4_vs_other_grids.csv")
r4g.to_csv(OUT / "tables/R4_vs_other_grids.csv", index=False)
for r in r4g.itertuples():
    add(f"R4.grid.{P(r.dataset, r.d)}.{r.model}.aulc", r.aulc_R4_width_matched, run="R4", ref=REF["R"], label="R", rq="RQ3",
        stat="R4: median AULC on the width-matched grid", source="results/r39/analysis/r4_vs_other_grids.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}' -> aulc_R4_width_matched", panel=P(r.dataset, r.d), d=r.d,
        models=r.model, kind="f3", note=f"preregistered {f3(r.aulc_prereg)}; M1 widened {f3(r.aulc_M1_widened)}")
    add(f"R4.grid.{P(r.dataset, r.d)}.{r.model}.minus_prereg", r.R4_minus_prereg, run="R4", ref=REF["R"], label="R", rq="RQ3",
        stat="R4: median paired AULC difference width-matched - preregistered grid", source="results/r39/analysis/r4_vs_other_grids.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}' -> R4_minus_prereg", panel=P(r.dataset, r.d), d=r.d, models=r.model, kind="s3")
    add(f"R4.grid.{P(r.dataset, r.d)}.{r.model}.minus_M1", r.R4_minus_M1, run="R4", ref=REF["R"], label="R", rq="RQ3",
        stat="R4: median paired AULC difference width-matched - M1 widened grid", source="results/r39/analysis/r4_vs_other_grids.csv",
        query=f"dataset=='{r.dataset}', d=={r.d}, model=='{r.model}' -> R4_minus_M1", panel=P(r.dataset, r.d), d=r.d, models=r.model, kind="s3")
zo = r4g[r4g.model.str.contains("ZZ") & (r4g.dataset != "adhoc_zz")]
add("R4.zz.recover.min", zo.R4_minus_prereg.min(), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: smallest AULC recovered by the ZZ kernels over the preregistered grid (ordinary panels)", source="results/r39/analysis/r4_vs_other_grids.csv",
    query="ZZ models, dataset!='adhoc_zz' -> min(R4_minus_prereg)", kind="f2", used="Section 5; Key findings 8")
add("R4.zz.recover.max", zo.R4_minus_prereg.max(), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="same, largest", source="results/r39/analysis/r4_vs_other_grids.csv", query="... max(R4_minus_prereg)", kind="f2",
    used="Section 5; Key findings 8")
add("R4.zz.vsM1.min", zo.R4_minus_M1.min(), run="R4", ref=REF["R"], label="R", stat="R4 vs M1 widened, ZZ, ordinary panels: minimum",
    source="results/r39/analysis/r4_vs_other_grids.csv", query="ZZ, ordinary -> min(R4_minus_M1)", kind="s3")
add("R4.zz.vsM1.max", zo.R4_minus_M1.max(), run="R4", ref=REF["R"], label="R", stat="same, maximum",
    source="results/r39/analysis/r4_vs_other_grids.csv", query="ZZ, ordinary -> max(R4_minus_M1)", kind="s3")
ar = r4g[~r4g.model.str.contains("ZZ") & (r4g.dataset != "adhoc_zz")]
add("R4.angle_rbf.vs_prereg.maxabs", ar.R4_minus_prereg.abs().max(), run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: largest |AULC change| of Angle and RBF models vs the preregistered grid (ordinary panels)",
    source="results/r39/analysis/r4_vs_other_grids.csv", query="Angle+RBF models, dataset!='adhoc_zz' -> max |R4_minus_prereg|", kind="f3",
    used="cross-run consistency")
adq = r4g[(r4g.dataset == "adhoc_zz") & (r4g.d == 4) & (r4g.model == "QSVM-ZZ")].iloc[0]
add("R4.adhoc4.qsvmzz.aulc", adq.aulc_R4_width_matched, run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="R4: QSVM-ZZ median AULC on Ad-hoc ZZ d=4, width-matched grid", source="results/r39/analysis/r4_vs_other_grids.csv",
    query="adhoc_zz, d=4, QSVM-ZZ -> aulc_R4_width_matched", panel="ADHOC-4", d=4, models="QSVM-ZZ", used="Key findings 12; Section 5")
add("R4.adhoc4.qsvmzz.prereg", adq.aulc_prereg, run="R4", ref=REF["R"], label="R", rq="RQ3",
    stat="QSVM-ZZ median AULC on Ad-hoc ZZ d=4, preregistered grid (Tier 1 arm used by R4)", source="results/r39/analysis/r4_vs_other_grids.csv",
    query="adhoc_zz, d=4, QSVM-ZZ -> aulc_prereg", panel="ADHOC-4", d=4, models="QSVM-ZZ", used="Key findings 12; Section 5")
bw = rd("configs/r39/r4_bandwidths.csv") if (REPO / "configs/r39/r4_bandwidths.csv").exists() else None
if bw is not None:
    bw.columns = [c.strip() for c in bw.columns]
    bw.to_csv(OUT / "tables/R4_bandwidths.csv", index=False)
    colv = [c for c in bw.columns if c not in ("dataset", "d", "family", "target")]
    vcol = colv[1] if len(colv) > 1 else colv[0]
    zzad = bw[(bw.dataset == "adhoc_zz") & (bw.d == 4) & (bw.family == "zz")]
    add("R4.adhoc4.zz_gamma.min", zzad[vcol].min(), run="R4", ref=REF["R"], label="R", stat="R4 width-matched ZZ gammas on Ad-hoc d=4: smallest",
        source="configs/r39/r4_bandwidths.csv", query=f"dataset=='adhoc_zz', d==4, family=='zz' -> min({vcol})", kind="f3",
        panel="ADHOC-4", d=4, used="Key findings 12")
    add("R4.adhoc4.zz_gamma.max", zzad[vcol].max(), run="R4", ref=REF["R"], label="R", stat="same, largest",
        source="configs/r39/r4_bandwidths.csv", query=f"... max({vcol})", kind="f2", panel="ADHOC-4", d=4, used="Key findings 12")
add("DES.adhoc.generating_gamma", 2.0, run="DES", ref="DECISIONS #4, #37 (O1 scale 2.0); RESULTS.md H3 note", label="DES",
    stat="bandwidth gamma at which the ZZ kernel equals the Ad-hoc label-generating map in the preprocessed scale (x/2)",
    source="configs/followup.yaml (o1_phase_features.scale: 2.0); src/qlowdata/preprocess.py (adhoc_zz: x/2)",
    query="preprocessing divides the raw x in [0, 2pi] by 2, so gamma=2 restores the generating map", kind="g",
    used="Key findings 12; Setup 3.1; pillar (b)")
edg = rd("results/r39/analysis/r4_bandwidth_edges.csv")
edg.to_csv(OUT / "tables/R4_bandwidth_edges.csv", index=False)
for r in edg.itertuples():
    add(f"R4.edge.{P(r.dataset, r.d)}.{r.model}.narrowest", r.share_largest_bw, run="R4", ref=REF["R"], label="R",
        stat="R4: share of runs at N>=256 choosing the largest bandwidth (narrowest kernel, median kernel value 0.1)",
        source="results/r39/analysis/r4_bandwidth_edges.csv", query=f"model=='{r.model}', dataset=='{r.dataset}', d=={r.d} -> share_largest_bw",
        panel=P(r.dataset, r.d), d=r.d, models=r.model, kind="pct0", note=f"widest: {fmt(r.share_smallest_bw, 'pct0')}")

# ============================================================================= R5 new instances
r5t = rd("results/r39/analysis/r5_angle_vs_rbf_tost.csv")
r5t.to_csv(OUT / "tables/R5_angle_vs_rbf_tost.csv", index=False)
for r in r5t.to_dict("records"):
    base = f"R5.tost.k{r['instance']}.{P(r['dataset'], r['d'])}.{r['model_a']}"
    add(base, r["median_diff"], ci=(r["ci90_lo"], r["ci90_hi"]), run="R5", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R5 instance {r['instance']}: median paired AULC difference {r['model_a']} - {r['model_b']}; CI = 90 % bootstrap",
        source="results/r39/analysis/r5_angle_vs_rbf_tost.csv",
        query=f"instance=={r['instance']}, dataset=='{r['dataset']}', d=={r['d']}, model_a=='{r['model_a']}'",
        panel=P(r["dataset"], r["d"]), d=r["d"], models=f"{r['model_a']} vs {r['model_b']}", seeds=25, kind="s3")
    for mg in (0.005, 0.01, 0.02):
        add(f"{base}.tost{mg}", r[f"p_tost_{mg}"], run="R5" if mg == 0.01 else "PH",
            ref=REF["R"] if mg == 0.01 else REF["PH41"], label="R" if mg == 0.01 else "PH", rq="RQ3",
            stat=f"R5 TOST margin {mg}: raw p_TOST (Holm within the 8 of the instance); equivalent = {bool(r[f'equiv_{mg}'])}",
            source="results/r39/analysis/r5_angle_vs_rbf_tost.csv", query=f"p_tost_{mg}, equiv_{mg}", panel=P(r["dataset"], r["d"]), d=r["d"], kind="p")
for k in (0, 1, 2):
    s = r5t[r5t.instance == k]
    for mg in (0.005, 0.01, 0.02):
        add(f"R5.tost.count.k{k}.{mg}", int(s[f"equiv_{mg}"].sum()), run="R5" if mg == 0.01 else "PH",
            ref=REF["R"] if mg == 0.01 else REF["PH41"], label="R" if mg == 0.01 else "PH", rq="RQ3",
            stat=f"R5 instance {k}: Angle vs RBF contrasts equivalent at margin {mg} (of 8)",
            source="results/r39/analysis/r5_angle_vs_rbf_tost.csv", query=f"instance=={k} -> sum(equiv_{mg})", kind="int",
            used="abstract; RQ3 answer" if mg == 0.01 else "")
add("R5.tost.count.new.0.01", int(r5t[r5t.instance > 0]["equiv_0.01"].sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: Angle vs RBF equivalences at 0.01 on the two new instances together (of 16)", source="results/r39/analysis/r5_angle_vs_rbf_tost.csv",
    query="instance>0 -> sum(equiv_0.01)", kind="int")
add("R5.tost.count.all3.0.01", int(r5t["equiv_0.01"].sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: Angle vs RBF equivalences at 0.01 over the three instances (of 24)", source="results/r39/analysis/r5_angle_vs_rbf_tost.csv",
    query="sum(equiv_0.01)", kind="int")
r5q = rd("results/r39/analysis/r5_quantum_vs_best_classical.csv")
r5q.to_csv(OUT / "tables/R5_quantum_vs_best_classical.csv", index=False)
for r in r5q.itertuples():
    add(f"R5.vsbest.k{r.instance}.{P(r.dataset, r.d)}.{r.model_a}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R5", ref=REF["R"], label="R",
        rq="RQ3", stat=f"R5 instance {r.instance}: {r.model_a} - best classical ({r.best_classical}), median paired AULC difference; verdict={r.verdict}",
        source="results/r39/analysis/r5_quantum_vs_best_classical.csv", query=f"instance=={r.instance}, dataset=='{r.dataset}', d=={r.d}, model_a=='{r.model_a}'",
        panel=P(r.dataset, r.d), d=r.d, models=f"{r.model_a} vs {r.best_classical}", seeds=25, kind="s3", note=f"Holm p={fmt(r.p_holm, 'p')}")
for v in ("loss", "tie", "win"):
    add(f"R5.vsbest.count.{v}", int((r5q.verdict == v).sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
        stat=f"R5: {v}es of quantum kernels vs best classical over 3 instances (of 48)" if v != "loss" else "R5: losses over 3 instances (of 48)",
        source="results/r39/analysis/r5_quantum_vs_best_classical.csv", query=f"verdict=='{v}'", kind="int", used="abstract; RQ3 answer")
    for k in (0, 1, 2):
        add(f"R5.vsbest.count.k{k}.{v}", int(((r5q.verdict == v) & (r5q.instance == k)).sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
            stat=f"R5 instance {k}: number of {v} verdicts (of 16)", source="results/r39/analysis/r5_quantum_vs_best_classical.csv",
            query=f"instance=={k} & verdict=='{v}'", kind="int")
add("R5.vsbest.loss_or_tie", int((r5q.verdict != "win").sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: quantum-vs-best-classical comparisons that are a loss or a tie (of 48)", source="results/r39/analysis/r5_quantum_vs_best_classical.csv",
    query="verdict!='win'", kind="int", used="abstract; RQ3 answer; Write/Avoid")
add("R5.vsbest.n", len(r5q), run="R5", ref=REF["R"], label="R", rq="RQ3", stat="R5: number of quantum-vs-best-classical comparisons",
    source="results/r39/analysis/r5_quantum_vs_best_classical.csv", query="count rows", kind="int", used="abstract")
wins = r5q[r5q.verdict == "win"]
add("R5.win.min", wins.median_diff.min(), run="R5", ref=REF["R"], label="R", rq="RQ3", stat="R5: smaller of the two ZZ wins (AULC)",
    source="results/r39/analysis/r5_quantum_vs_best_classical.csv", query="verdict=='win' -> min(median_diff)", kind="f3", used="RQ3 answer")
add("R5.win.max", wins.median_diff.max(), run="R5", ref=REF["R"], label="R", rq="RQ3", stat="R5: larger of the two ZZ wins (AULC)",
    source="results/r39/analysis/r5_quantum_vs_best_classical.csv", query="verdict=='win' -> max(median_diff)", kind="f3", used="RQ3 answer")
ab = rd("results/r39/analysis/r5_aulc_by_instance.csv")
ab.to_csv(OUT / "tables/R5_aulc_by_instance.csv", index=False)
spr = ab.groupby(["dataset", "d", "model"]).aulc_median.agg(lambda s: s.max() - s.min()).reset_index()
tc4 = spr[(spr.dataset == "two_curves") & (spr.d == 4)]
add("R5.spread.TC4.min", tc4.aulc_median.min(), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: on Two Curves d=4, smallest spread (max - min over the 3 instances) of a model's median AULC", source="results/r39/analysis/r5_aulc_by_instance.csv",
    query="dataset=='two_curves', d==4: per model max-min of aulc_median; min over models", kind="f2", used="Limitations; Key findings 11")
add("R5.spread.TC4.max", tc4.aulc_median.max(), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="same, largest (which model in note)", source="results/r39/analysis/r5_aulc_by_instance.csv", query="... max over models", kind="f2",
    used="Limitations; Key findings 11", note=str(tc4.loc[tc4.aulc_median.idxmax(), "model"]))
add("R5.spread.all.max", spr.aulc_median.max(), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: largest spread of any model's median AULC across instances, any panel", source="results/r39/analysis/r5_aulc_by_instance.csv",
    query="max over (dataset,d,model) of max-min", kind="f2")
for r in ab.itertuples():
    add(f"R5.aulc.k{r.instance}.{P(r.dataset, r.d)}.{r.model}", r.aulc_median, run="R5", ref=REF["R"], label="R",
        stat=f"R5 instance {r.instance}: median AULC", source="results/r39/analysis/r5_aulc_by_instance.csv",
        query=f"instance=={r.instance}, dataset=='{r.dataset}', d=={r.d}, model=='{r.model}'", panel=P(r.dataset, r.d), d=r.d, models=r.model)
tcd = pd.concat([M5T[(M5T.family == "angle_vs_rbf") & (M5T.dataset == "two_curves") & (M5T.d == 4)].median_diff,
                 r4t[(r4t.dataset == "two_curves") & (r4t.d == 4)].median_diff,
                 r5t[(r5t.dataset == "two_curves") & (r5t.d == 4)].median_diff])
add("TC4.angle_minus_rbf.min_abs", tcd.abs().min(), run="R", ref=REF["R"], label="R", rq="RQ3",
    stat="Two Curves d=4: smallest |Angle - RBF| AULC difference over grids (prereg, width-matched) and instances (1, 2)",
    source="m5_equivalence/tost.csv; r4_angle_vs_rbf_tost.csv; r5_angle_vs_rbf_tost.csv", query="TC d=4 rows -> min |median_diff|",
    kind="f3", used="Write/Avoid; RQ3 answer; Claim register 15")
add("TC4.angle_minus_rbf.max_abs", tcd.abs().max(), run="R", ref=REF["R"], label="R", rq="RQ3", stat="same, largest |difference|",
    source="m5_equivalence/tost.csv; r4_angle_vs_rbf_tost.csv; r5_angle_vs_rbf_tost.csv", query="TC d=4 rows -> max |median_diff|",
    kind="f3", used="Write/Avoid; RQ3 answer; Claim register 15")
add("TC4.angle_minus_rbf.all_negative", int((tcd < 0).sum()), run="R", ref=REF["R"], label="R", rq="RQ3",
    stat=f"Two Curves d=4: Angle-RBF differences below zero (of {len(tcd)})", source="(as above)", query="count(median_diff<0)", kind="int")

# ============================================================================= R6
r6c = rd("results/r39/analysis/r6_contrasts.csv")
for r in r6c.itertuples():
    add(f"R6.{r.model_a}-{r.model_b}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="R6", ref=REF["R"], label="R", rq="RQ2",
        stat=f"R6 (Two Curves d=4): median paired AULC difference {r.model_a} - {r.model_b}", source="results/r39/analysis/r6_contrasts.csv",
        query=f"model_a=='{r.model_a}', model_b=='{r.model_b}'", panel="TC-4", d=4, models=f"{r.model_a} vs {r.model_b}", N="8-1024",
        seeds=r.n_seeds, kind="s3", used="Key findings 9; Fig. 2b; pillar (e)", note=f"medians {f3(r.median_a)} vs {f3(r.median_b)}")
    if r.model_a == "VQC-L4" and r.model_b == "VQC-L1":
        add("R6.aulc.VQC-L1", r.median_b, run="R6", ref=REF["R"], label="R", rq="RQ2", stat="R6: VQC-L1 median AULC, Two Curves d=4 (Tier 1 arm)",
            source="results/r39/analysis/r6_contrasts.csv", query="median_b of VQC-L4 vs VQC-L1", panel="TC-4", d=4, models="VQC-L1")
        add("R6.aulc.VQC-L4", r.median_a, run="R6", ref=REF["R"], label="R", rq="RQ2", stat="R6: VQC-L4 median AULC, Two Curves d=4 (Tier 1 arm)",
            source="results/r39/analysis/r6_contrasts.csv", query="median_a of VQC-L4 vs VQC-L1", panel="TC-4", d=4, models="VQC-L4")
    if r.model_a == "VQC-L1-AllZ":
        add("R6.aulc.VQC-L1-AllZ", r.median_a, run="R6", ref=REF["R"], label="R", rq="RQ2", stat="R6: VQC-L1-AllZ median AULC, Two Curves d=4",
            source="results/r39/analysis/r6_contrasts.csv", query="median_a of VQC-L1-AllZ vs VQC-L1", panel="TC-4", d=4, models="VQC-L1-AllZ")
dg = rd("results/r39/analysis/depth_gain_tier1.csv")
fig2b = dg.copy()
fig2b["source"] = "Tier 1 (H2b)"
fig2b.to_csv(OUT / "tables/fig2b_depth_gain.csv", index=False)
r6c.to_csv(OUT / "tables/fig2b_R6_split.csv", index=False)

# ============================================================================= audit post-hoc checks (#41)
sh = rd("results/r39/analysis/audit_posthoc/shrink_with_N.csv")
sh.to_csv(OUT / "tables/PH_shrink_with_N.csv", index=False)
for r in sh.itertuples():
    add(f"PH.shrink.{r.panel}.{r.model}", r.change, run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
        stat="post hoc: change of the paired test-AUC shortfall vs the best classical model, mean over N in {256,512} minus mean over N in {8,16,32} (median over seeds)",
        source="results/r39/analysis/audit_posthoc/shrink_with_N.csv", query=f"panel=='{r.panel}', model=='{r.model}'", panel=r.panel, models=r.model,
        kind="s3", note=f"small-N {fmt(r.small_N, 's3')}; large-N {fmt(r.large_N, 's3')}; Holm p {fmt(r.p_holm, 'p')}")
    for col in ("small_N", "large_N"):
        add(f"PH.shrink.{r.panel}.{r.model}.{col}", getattr(r, col), run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
            stat=f"post hoc: shortfall vs best classical at {'N in {8,16,32}' if col == 'small_N' else 'N in {256,512}'} (median over seeds of the per-seed mean)",
            source="results/r39/analysis/audit_posthoc/shrink_with_N.csv", query=f"panel=='{r.panel}', model=='{r.model}' -> {col}",
            panel=r.panel, models=r.model, kind="s3")
for m in ["QSVM-ZZ", "QKRR-ZZ", "QKRR-Angle", "VQC-L4", "QSVM-Angle", "VQC-L1", "QSVM-ZZ*"]:
    s = sh[sh.model == m]
    add(f"PH.shrink.sigcount.{m}", int((s.p_holm < 0.05).sum()), run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
        stat=f"post hoc: ordinary panels (of {len(s)}) where the shortfall of {m} shrinks significantly (one-sided Wilcoxon, Holm over 42)",
        source="results/r39/analysis/audit_posthoc/shrink_with_N.csv", query=f"model=='{m}' & p_holm<0.05", models=m, kind="int",
        used="RQ3 answer; Write/Avoid" if m in ("QSVM-ZZ", "QSVM-Angle") else "Number bank")
    add(f"PH.shrink.small_med.{m}", float(np.median(s.small_N)), run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
        stat=f"post hoc: median over the 6 ordinary panels of the small-N (8,16,32) shortfall of {m}", source="results/r39/analysis/audit_posthoc/shrink_with_N.csv",
        query=f"model=='{m}' -> median(small_N)", models=m, kind="s2", used="RQ3 answer" if m == "QSVM-ZZ" else "")
    add(f"PH.shrink.large_med.{m}", float(np.median(s.large_N)), run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
        stat=f"post hoc: median over the 6 ordinary panels of the large-N (256,512) shortfall of {m}", source="results/r39/analysis/audit_posthoc/shrink_with_N.csv",
        query=f"model=='{m}' -> median(large_N)", models=m, kind="s2" if m.startswith("QSVM-ZZ") or m.startswith("QKRR-ZZ") else "s3",
        used="RQ3 answer" if m == "QSVM-ZZ" else "")
qa = rd("results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv")
qa.to_csv(OUT / "tables/PH_quantum_ahead_of_best_classical.csv", index=False)
add("PH.ahead.cells", len(qa), run="PH", ref=REF["PH41"], label="PH", rq="RQ3", stat="post hoc: (panel, N, model) cells tested for a quantum lead over the best classical model",
    source="results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv", query="count rows", kind="int", used="Write/Avoid")
sig = qa[qa.p_holm < 0.05]
add("PH.ahead.sig", len(sig), run="PH", ref=REF["PH41"], label="PH", rq="RQ3", stat="post hoc: cells with a Holm-significant quantum lead (one-sided Wilcoxon)",
    source="results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv", query="p_holm<0.05", kind="int", used="Write/Avoid; RQ3 answer")
add("PH.ahead.sig.maxdiff", sig["diff"].max(), run="PH", ref=REF["PH41"], label="PH", rq="RQ3", stat="post hoc: largest median lead among the Holm-significant cells (test AUC)",
    source="results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv", query="p_holm<0.05 -> max(diff)", kind="f3", used="Write/Avoid; RQ3 answer")
add("PH.ahead.sig.mindiff", sig["diff"].min(), run="PH", ref=REF["PH41"], label="PH", rq="RQ3", stat="post hoc: smallest median lead among the Holm-significant cells",
    source="results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv", query="p_holm<0.05 -> min(diff)", kind="f3")
for r in sig.itertuples():
    add(f"PH.ahead.sig.{r.panel}.{r.model}.N{r.N}", r.diff, run="PH", ref=REF["PH41"], label="PH", rq="RQ3",
        stat="post hoc: Holm-significant quantum lead over the best classical model (median test-AUC difference)",
        source="results/r39/analysis/audit_posthoc/quantum_ahead_of_best_classical.csv", query=f"panel=='{r.panel}', model=='{r.model}', N=={r.N}",
        panel=r.panel, models=r.model, N=r.N, kind="s3", note=f"Holm p {fmt(r.p_holm, 'p')}")
gt = rd("results/r39/analysis/audit_posthoc/grid_edges_tier1.csv")
gt.to_csv(OUT / "tables/PH_grid_edges_tier1.csv", index=False)
for r in gt.itertuples():
    add(f"PH.edge.T1.{r.model}.{r.param}.max", r.share_max, run="PH", ref=REF["PH41"], label="PH",
        stat=f"post hoc: Tier 1 share of runs at N>=256 selecting the largest {r.param} ({r.max:g})",
        source="results/r39/analysis/audit_posthoc/grid_edges_tier1.csv", query=f"model=='{r.model}', param=='{r.param}' -> share_max", models=r.model, kind="pct0")
    add(f"PH.edge.T1.{r.model}.{r.param}.min", r.share_min, run="PH", ref=REF["PH41"], label="PH",
        stat=f"post hoc: Tier 1 share of runs at N>=256 selecting the smallest {r.param} ({r.min:g})",
        source="results/r39/analysis/audit_posthoc/grid_edges_tier1.csv", query=f"model=='{r.model}', param=='{r.param}' -> share_min", models=r.model, kind="pct0")
ts = rd("results/r39/analysis/audit_posthoc/tost_margin_sensitivity.csv")
for r in ts.itertuples():
    add(f"PH.tostsens.{r.family}.{r.margin}", r.equivalent, run="PH", ref=REF["PH41"], label="PH",
        stat=f"post hoc (audit): {r.family} equivalent at margin {r.margin} (of {r.of})",
        source="results/r39/analysis/audit_posthoc/tost_margin_sensitivity.csv", query=f"family=='{r.family}', margin=={r.margin}", kind="int")
    own = int(M5T[(M5T.family == r.family)][f"equiv_{r.margin:g}" if f"equiv_{r.margin:g}" in M5T else f"equiv_{r.margin}"].sum())
    log(f"SELF-CHECK TOST count {r.family} margin {r.margin}: audit file {r.equivalent}, recomputed {own}")

# ============================================================================= handoff post hoc (PHX): numbers the blueprint quoted from scratch checks
# (a) per-model gap / optimism aggregates (median over panels of per-panel medians) -- Tier 1 + R2
def panel_agg(cells, col, models, N_of, panels):
    out = {}
    for m in models:
        vals = []
        for ds, d in panels:
            s = cells[(cells.dataset == ds) & (cells.d == d) & (cells.model == m)]
            if s.empty:
                continue
            n = N_of(m, d, s)
            v = s[s.N == n][col]
            if len(v):
                vals.append(float(v.iloc[0]))
        if vals:
            out[m] = (float(np.median(vals)), len(vals), min(vals), max(vals))
    return out


r2cells = cells_r["r2"].copy()
allcells = pd.concat([cells_t1, r2cells], ignore_index=True)
QA = QUANTUM + ["VQC-ZZ-L4"]
nmax = lambda m, d, s: int(s.N.max())
for col, tag in (("gap_median", "GAP"), ("cv_opt_median", "OPT")):
    for Nsel, nm in ((lambda m, d, s: 8, "N8"), (lambda m, d, s: 64, "N64"), (nmax, "Nmax")):
        agg = panel_agg(allcells, col, QA, Nsel, ORD6)
        for m, (v, n, lo, hi) in agg.items():
            add(f"PHX.{tag}.{nm}.panelmedian.{m}", v, run="PH", ref=REF["PHX"], label="PH" if m != "VQC-ZZ-L4" else "R",
                rq="RQ1", stat=f"median over the {n} ordinary panels of the per-panel median {'train-test AUC gap' if tag == 'GAP' else 'CV optimism'} at {nm} ({m})",
                source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query=f"tables/percell_T1.csv + percell_R2.csv: {col} at {nm}, ordinary panels, median over panels",
                models=m, N=nm, kind="f3", note=f"panel range {f3(lo)}-{f3(hi)}")
        vals = [v[0] for v in agg.values()]
        add(f"HL.{tag}.{nm}.aggmin", min(vals), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
            stat=f"{tag} at {nm}: minimum over the 7 quantum models of the median-over-ordinary-panels value",
            source="(from PHX rows)", query=f"min over models of PHX.{tag}.{nm}.panelmedian.*", kind="f2" if nm == "N8" else "f3",
            used="abstract; RQ1 answer" if (tag == "GAP" and nm == "N8") else "")
        add(f"HL.{tag}.{nm}.aggmax", max(vals), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
            stat=f"{tag} at {nm}: maximum over the 7 quantum models of the median-over-ordinary-panels value",
            source="(from PHX rows)", query=f"max over models of PHX.{tag}.{nm}.panelmedian.*", kind="f2" if nm == "N8" else "f3",
            used="abstract; RQ1 answer" if nm in ("N8", "Nmax") else "")
# per-panel extremes at Nmax
pm = allcells[allcells.model.isin(QA) & allcells.apply(lambda r: (r.dataset, r.d) in ORD6, axis=1)]
top = pm.loc[pm.groupby(["dataset", "d", "model"]).N.idxmax()]
i = top.gap_median.idxmax()
add("HL.GAP.Nmax.panelmax", top.gap_median.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest per-panel median train-test gap at the largest N of any quantum model on an ordinary panel",
    source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query="per (panel, model) at max N: max(gap_median)", kind="f3",
    note=f"{top.loc[i, 'model']} on {top.loc[i, 'panel']}", used="abstract; RQ1 answer")
t1top = top[top.model != "VQC-ZZ-L4"]
add("HL.GAP.Nmax.panelmax.T1", t1top.gap_median.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest per-panel median gap at the largest N, Tier 1 quantum models only (ordinary panels)",
    source=SRC_T1, query="as above without VQC-ZZ-L4", kind="f3", note=f"{t1top.loc[t1top.gap_median.idxmax(), 'model']} on {t1top.loc[t1top.gap_median.idxmax(), 'panel']}",
    used="RQ1 answer")
n8 = pm[pm.N == 8]
add("HL.GAP.N8.panelmin", n8.gap_median.min(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="smallest per-panel median gap at N=8 (quantum models, ordinary panels)", source=SRC_T1, query="N==8 -> min(gap_median)", kind="f3",
    note=f"{n8.loc[n8.gap_median.idxmin(), 'model']} on {n8.loc[n8.gap_median.idxmin(), 'panel']}")
add("HL.GAP.N8.panelmax", n8.gap_median.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest per-panel median gap at N=8 (quantum models, ordinary panels)", source=SRC_T1, query="N==8 -> max(gap_median)", kind="f3",
    note=f"{n8.loc[n8.gap_median.idxmax(), 'model']} on {n8.loc[n8.gap_median.idxmax(), 'panel']}")
z8 = r2cells[(r2cells.N == 8)]
add("HL.VQCZZ.gap.N8.ord.min", z8[z8.dataset != "adhoc_zz"].gap_median.min(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="VQC-ZZ-L4: smallest per-panel median gap at N=8 on the ordinary d=4 panels", source="results/r39/r2/runs_all.parquet",
    query="tables/percell_R2.csv N==8, dataset!='adhoc_zz' -> min(gap_median)", kind="f2", used="RQ2 answer")
add("HL.VQCZZ.gap.N8.ord.max", z8[z8.dataset != "adhoc_zz"].gap_median.max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="VQC-ZZ-L4: largest per-panel median gap at N=8 on the ordinary d=4 panels", source="results/r39/r2/runs_all.parquet",
    query="... max(gap_median)", kind="f2", used="RQ2 answer")
add("HL.VQCZZ.gap.N8.all.max", z8.gap_median.max(), run="R2", ref=REF["R"], label="R", rq="RQ2",
    stat="VQC-ZZ-L4: largest per-panel median gap at N=8, all 5 panels", source="results/r39/r2/runs_all.parquet",
    query="N==8 -> max(gap_median)", kind="f2")
zmx = r2cells.loc[r2cells.groupby(["dataset", "d"]).N.idxmax()]
zmo = zmx[zmx.dataset != "adhoc_zz"]
add("HL.VQCZZ.gap.Nmax.ord.min", zmo.gap_median.min(), run="R2", ref=REF["R"], label="R", rq="RQ1",
    stat="VQC-ZZ-L4: smallest per-panel median gap at N=1,024 (ordinary d=4 panels)", source="results/r39/r2/runs_all.parquet",
    query="at max N, ordinary -> min(gap_median)", kind="f3")
add("HL.VQCZZ.gap.Nmax.ord.max", zmo.gap_median.max(), run="R2", ref=REF["R"], label="R", rq="RQ1",
    stat="VQC-ZZ-L4: largest per-panel median gap at N=1,024 (ordinary d=4 panels; MAGIC)", source="results/r39/r2/runs_all.parquet",
    query="at max N, ordinary -> max(gap_median)", kind="f3", used="RQ1 answer")
# smallest N from which aggregated optimism <= 0.02 (per model) -- Tier 1 and VQC-ZZ
optN = {}
for m in QA:
    agg = {}
    for n in sorted(allcells.N.unique()):
        a = panel_agg(allcells, "cv_opt_median", [m], lambda mm, d, s, n=n: n, ORD6 if m != "VQC-ZZ-L4" else [p for p in ORD6 if p[1] == 4])
        if m in a:
            agg[n] = a[m][3]          # max over panels at this N
    ok = [n for n in sorted(agg) if all(agg[k] <= 0.02 for k in agg if k >= n)]
    optN[m] = min(ok) if ok else np.nan
    add(f"PHX.OPT.N_within002.{m}", optN[m], run="PH", ref=REF["PHX"], label="PH" if m != "VQC-ZZ-L4" else "R", rq="RQ1",
        stat=f"smallest N from which the per-panel median CV optimism of {m} is <= 0.02 on every ordinary panel at every larger N",
        source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query="tables/percell_*.csv cv_opt_median; ordinary panels (VQC-ZZ: d=4)", models=m, kind="int")
tier = [optN[m] for m in QUANTUM if np.isfinite(optN[m])]
add("HL.OPT.Nwithin.T1.max", max(tier), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest such N over the 6 Tier 1 quantum models", source="(PHX rows)", query="max over Tier 1 quantum models of PHX.OPT.N_within002.*",
    kind="int", used="abstract; RQ1 answer")
add("HL.OPT.Nwithin.T1.min", min(tier), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="smallest such N over the 6 Tier 1 quantum models", source="(PHX rows)", query="min over Tier 1 quantum models", kind="int",
    used="abstract; RQ1 answer")
add("HL.OPT.Nwithin.VQCZZ", optN["VQC-ZZ-L4"], run="R2", ref=REF["R"], label="R", rq="RQ1", stat="the same N for the ZZ-encoded VQC (ordinary d=4 panels)",
    source="(PHX rows)", query="PHX.OPT.N_within002.VQC-ZZ-L4", kind="int", used="abstract; RQ1 answer")
o8 = pm[pm.N == 8]
add("HL.OPT.N8.panelmax", o8.cv_opt_median.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest per-panel median CV optimism at N=8 (quantum models incl. VQC-ZZ-L4, ordinary panels)", source=SRC_T1,
    query="N==8 -> max(cv_opt_median)", kind="f2", note=f"{o8.loc[o8.cv_opt_median.idxmax(), 'model']} on {o8.loc[o8.cv_opt_median.idxmax(), 'panel']}",
    used="RQ1 answer")
# paired gap differences QSVM - VQC-L4 (median over ordinary panels of per-panel median paired difference), per N
gw = T1.pivot_table(index=["dataset", "d", "N", "seed"], columns="model", values="gap_auc")
rows = []
for q in ("QSVM-ZZ", "QSVM-Angle"):
    for N in sorted(T1.N.unique()):
        vals = []
        for ds, d in ORD6:
            try:
                g = gw.loc[(ds, d, N)]
            except KeyError:
                continue
            if "VQC-L4" not in g or g["VQC-L4"].isna().all():
                continue
            vals.append(float((g[q] - g["VQC-L4"]).median()))
        if vals:
            rows.append({"qsvm": q, "N": int(N), "dgap_median_over_panels": float(np.median(vals)), "n_panels": len(vals)})
            add(f"PHX.dgap.{q}-VQC-L4.N{int(N)}", float(np.median(vals)), run="PH", ref=REF["PHX"], label="PH", rq="RQ2",
                stat=f"paired gap difference {q} - VQC-L4 at N={int(N)}: median over {len(vals)} ordinary panels of the per-panel median",
                source=SRC_T1, query=Q_T1 + "; pivot gap_auc by seed; per panel median(q - VQC-L4); median over panels", models=f"{q} vs VQC-L4",
                N=int(N), kind="s3")
dg_t = pd.DataFrame(rows)
dg_t.to_csv(OUT / "tables/PHX_gap_difference_qsvm_minus_vqcl4.csv", index=False)
z = dg_t[(dg_t.qsvm == "QSVM-ZZ") & (dg_t.N <= 64)]
add("HL.dgap.ZZ.le64.min", z.dgap_median_over_panels.min(), run="PH", ref=REF["PHX"], label="PH", rq="RQ2",
    stat="QSVM-ZZ gap minus VQC-L4 gap at N<=64 (median over ordinary panels): smallest over N", source="(PHX rows)",
    query="PHX.dgap.QSVM-ZZ-VQC-L4.N8..N64 -> min", kind="f2", used="RQ2 answer")
add("HL.dgap.ZZ.le64.max", z.dgap_median_over_panels.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ2",
    stat="same, largest over N", source="(PHX rows)", query="... max", kind="f2", used="RQ2 answer")
a_ = dg_t[(dg_t.qsvm == "QSVM-Angle")]
add("HL.dgap.Angle.maxabs", a_.dgap_median_over_panels.abs().max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ2",
    stat="|QSVM-Angle gap minus VQC-L4 gap| (median over ordinary panels): largest over all N", source="(PHX rows)",
    query="PHX.dgap.QSVM-Angle-VQC-L4.* -> max |.|", kind="f3", used="RQ2 answer")

# (b) per-N difference to the best classical model (H3 rule, chosen by AULC) -- Tier 1 quantum models and VQC-ZZ-L4
wide = pd.concat([T1, R["r2"]], ignore_index=True).pivot_table(index=["dataset", "d", "N", "seed"], columns="model", values="test_auc")
rows = []
for ds, d in ALLP:
    bc = bc_t1[(ds, d)]
    for q in QA:
        for N in sorted(T1.N.unique()):
            try:
                g = wide.loc[(ds, d, N)]
            except KeyError:
                continue
            if q not in g or g[q].isna().all():
                continue
            diff = (g[q] - g[bc]).dropna().values
            lo, hi = bci(diff)
            rows.append({"dataset": ds, "d": d, "panel": P(ds, d), "model": q, "best_classical": bc, "N": int(N),
                         "median_diff": float(np.median(diff)), "ci95_lo": lo, "ci95_hi": hi, "n_seeds": len(diff)})
pnb = pd.DataFrame(rows)
pnb.to_csv(OUT / "tables/fig3b_quantum_minus_best_classical_per_N.csv", index=False)
for r in pnb.itertuples():
    add(f"PHX.perN_vs_best.{r.panel}.{r.model}.N{r.N}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="PH", ref=REF["PHX"],
        label="PH" if r.model != "VQC-ZZ-L4" else "R", rq="RQ3",
        stat=f"per N: median paired test-AUC difference {r.model} - best classical of the panel ({r.best_classical}, H3 rule)",
        source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query=Q_T1 + "; best classical by AULC (h3_win_loss.csv); bootstrap rng(2026)",
        panel=r.panel, d=r.d, models=f"{r.model} vs {r.best_classical}", N=r.N, seeds=r.n_seeds, kind="s3", used="Fig. 3b")
# onset of the lead on Ad-hoc ZZ: smallest N from which the 95 % CI lies above 0 at that N and every larger N
for d in (4, 8):
    for q in ("QSVM-ZZ", "QKRR-ZZ", "VQC-ZZ-L4"):
        s = pnb[(pnb.dataset == "adhoc_zz") & (pnb.d == d) & (pnb.model == q)].sort_values("N")
        if s.empty:
            continue
        Ns = list(s.N)
        onset = np.nan
        for n in Ns:
            if (s[s.N >= n].ci95_lo > 0).all():
                onset = n
                break
        add(f"HL.onset.ADHOC-{d}.{q}", onset, run="PH" if q != "VQC-ZZ-L4" else "R", ref=REF["PHX"], label="PH" if q != "VQC-ZZ-L4" else "R",
            rq="RQ3", stat=f"onset of the lead on Ad-hoc ZZ (d={d}, {q}): smallest N from which the 95 % CI of the per-N difference to the best classical model lies above 0 at every larger N",
            source="tables/fig3b_quantum_minus_best_classical_per_N.csv", query=f"dataset=='adhoc_zz', d=={d}, model=='{q}'", panel=f"ADHOC-{d}",
            d=d, models=q, kind="int", display="none" if not np.isfinite(onset) else f"{int(onset)}",
            used="abstract; RQ3 answer; pillar (b)" if q == "QSVM-ZZ" else "RQ3 answer",
            note="" if not np.isfinite(onset) else f"diff at onset {fs3(float(s[s.N == onset].median_diff.iloc[0]))} [{f3(float(s[s.N == onset].ci95_lo.iloc[0]))}, {f3(float(s[s.N == onset].ci95_hi.iloc[0]))}]; at max N {fs3(float(s.median_diff.iloc[-1]))}")
# shortfall at small and large N, median over ordinary panels, per model (preregistered grid; H3-rule best classical)
for q in QUANTUM:
    s = pnb[(pnb.model == q) & pnb.apply(lambda r: (r.dataset, r.d) in ORD6, axis=1)]
    for lab_, cond in (("le64", s.N <= 64), ("ge256", s.N >= 256)):
        per_panel = s[cond].groupby("panel").median_diff.mean()
        add(f"PHX.shortfall.{lab_}.{q}", float(np.median(per_panel)), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
            stat=f"{q} minus best classical (test AUC), mean over N {'<= 64' if lab_ == 'le64' else '>= 256'} of the per-N median, median over the 6 ordinary panels",
            source="tables/fig3b_quantum_minus_best_classical_per_N.csv", query=f"model=='{q}', ordinary panels, N {'<=64' if lab_ == 'le64' else '>=256'}",
            models=q, kind="s3", used="Number bank (shortfall vs N)")
# best quantum vs best classical per ordinary panel (AULC, common range) + TOST of the Angle models / VQC-L4 vs best classical
rows = []
for ds, d in ALLP:
    nm = 512 if d == 8 else 1024
    tab = A_T1c[512] if d == 8 else A_T1
    med = tab[(tab.dataset == ds) & (tab.d == d)].groupby("model").aulc.median()
    bc = bc_t1[(ds, d)]
    bq = med[QUANTUM].idxmax()
    diff = paired(sel(tab, ds, d, bq), sel(tab, ds, d, bc))
    lo, hi = bci(diff)
    rows.append({"dataset": ds, "d": d, "panel": P(ds, d), "best_quantum": bq, "best_classical": bc, "N_max": nm,
                 "median_diff": float(np.median(diff)), "ci95_lo": lo, "ci95_hi": hi})
bqbc = pd.DataFrame(rows)
bqbc.to_csv(OUT / "tables/fig3a_best_quantum_vs_best_classical.csv", index=False)
for r in bqbc.itertuples():
    add(f"PHX.bestQ_vs_bestC.{r.panel}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
        stat=f"best quantum model ({r.best_quantum}) minus best classical ({r.best_classical}), median paired AULC difference (N<= {r.N_max})",
        source="results/tier1/analysis/aulc_per_seed.csv (+ runs_all for N<=512 at d=8)", query="best quantum = highest median AULC among the 6 quantum models",
        panel=r.panel, d=r.d, models=f"{r.best_quantum} vs {r.best_classical}", kind="s3")
o6 = bqbc[bqbc.dataset != "adhoc_zz"]
below = o6[o6.median_diff < 0]
add("HL.bestQ_vs_bestC.ord.n_below", len(below), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
    stat="ordinary panels (of 6) where the best quantum model's median AULC is below the best classical model's", source="tables/fig3a_best_quantum_vs_best_classical.csv",
    query="ordinary panels & median_diff<0 (d=8 compared on N<=512)", kind="int", used="RQ3 answer; Write/Avoid")
add("HL.bestQ_vs_bestC.below.min", -below.median_diff.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
    stat="among those panels: smallest shortfall of the best quantum model (AULC)", source="tables/fig3a_best_quantum_vs_best_classical.csv",
    query="ordinary panels with median_diff<0 -> -max(median_diff)", kind="f3", used="RQ3 answer; Write/Avoid")
add("HL.bestQ_vs_bestC.below.max", -below.median_diff.min(), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
    stat="among those panels: largest shortfall of the best quantum model (AULC)", source="tables/fig3a_best_quantum_vs_best_classical.csv",
    query="ordinary panels with median_diff<0 -> -min(median_diff)", kind="f3", used="RQ3 answer; Write/Avoid")
for r in o6[o6.median_diff >= 0].itertuples():
    add(f"HL.bestQ_vs_bestC.ahead.{r.panel}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
        stat=f"ordinary panel where the best quantum model ({r.best_quantum}) is not below the best classical ({r.best_classical}); AULC over N<= {r.N_max}",
        source="tables/fig3a_best_quantum_vs_best_classical.csv", query=f"panel=='{r.panel}'", panel=r.panel, d=r.d,
        models=f"{r.best_quantum} vs {r.best_classical}", kind="s3", used="RQ3 answer; Write/Avoid")
rows = []
for ds, d in ALLP:
    tab = A_T1c[512] if d == 8 else A_T1
    bc = bc_t1[(ds, d)]
    for q in ("QSVM-Angle", "QKRR-Angle", "VQC-L4"):
        diff = paired(sel(tab, ds, d, q), sel(tab, ds, d, bc))
        rows.append({"dataset": ds, "d": d, "panel": P(ds, d), "model": q, "best_classical": bc, "median_diff": float(np.median(diff)),
                     "p_tost_0.01": tost(diff, 0.01)})
tq = pd.DataFrame(rows)
tq["holm"] = holm(tq["p_tost_0.01"].values)
tq["equiv"] = tq.holm < 0.05
tq.to_csv(OUT / "tables/PHX_tost_vs_best_classical.csv", index=False)
for q in ("QSVM-Angle", "QKRR-Angle", "VQC-L4"):
    s = tq[(tq.model == q) & (tq.dataset != "adhoc_zz")]
    add(f"PHX.tost_vs_bestC.{q}", int(s.equiv.sum()), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
        stat=f"post hoc: ordinary panels (of 6) where {q} is TOST-equivalent (0.01) to the best classical model (Holm over 24)",
        source="tables/PHX_tost_vs_best_classical.csv", query=f"model=='{q}' & dataset!='adhoc_zz' & equiv", models=q, kind="int",
        used="Number bank (best quantum vs best classical)")

# per-N best classical (chosen at each N by median test AUC) -- the conservative comparison for a quantum lead
wideC = wide
rows = []
for ds, d in ALLP:
    for N in sorted(T1.N.unique()):
        try:
            g = wideC.loc[(ds, d, N)]
        except KeyError:
            continue
        bcN = g[CLASSICAL].median().idxmax()
        for q in QA:
            if q not in g or g[q].isna().all():
                continue
            diff = (g[q] - g[bcN]).dropna().values
            lo, hi = bci(diff)
            rows.append({"dataset": ds, "d": d, "panel": P(ds, d), "model": q, "best_classical_at_N": bcN, "N": int(N),
                         "median_diff": float(np.median(diff)), "ci95_lo": lo, "ci95_hi": hi})
pnN = pd.DataFrame(rows)
pnN.to_csv(OUT / "tables/fig3b_quantum_minus_best_classical_at_each_N.csv", index=False)
for r in pnN.itertuples():
    add(f"PHX.perN_vs_bestN.{r.panel}.{r.model}.N{r.N}", r.median_diff, ci=(r.ci95_lo, r.ci95_hi), run="PH", ref=REF["PHX"],
        label="PH" if r.model != "VQC-ZZ-L4" else "R", rq="RQ3",
        stat=f"per N: median paired test-AUC difference {r.model} - the best classical model at that N ({r.best_classical_at_N}, highest median test AUC among the 5)",
        source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query=Q_T1 + "; per (panel, N) best classical by median test AUC; bootstrap rng(2026)",
        panel=r.panel, d=r.d, models=f"{r.model} vs {r.best_classical_at_N}", N=r.N, seeds=25, kind="s3", used="Fig. 3b (sensitivity)")
for d in (4, 8):
    for q in ("QSVM-ZZ", "QKRR-ZZ", "VQC-ZZ-L4"):
        s_ = pnN[(pnN.dataset == "adhoc_zz") & (pnN.d == d) & (pnN.model == q)].sort_values("N")
        onset = np.nan
        for n in list(s_.N):
            if (s_[s_.N >= n].ci95_lo > 0).all():
                onset = n
                break
        nt = "" if not np.isfinite(onset) else (f"diff at onset {fs3(float(s_[s_.N == onset].median_diff.iloc[0]))} [{f3(float(s_[s_.N == onset].ci95_lo.iloc[0]))}, "
                                                f"{f3(float(s_[s_.N == onset].ci95_hi.iloc[0]))}]; at max N {fs3(float(s_.median_diff.iloc[-1]))}")
        add(f"HL.onsetN.ADHOC-{d}.{q}", onset, run="PH" if q != "VQC-ZZ-L4" else "R", ref=REF["PHX"], label="PH" if q != "VQC-ZZ-L4" else "R",
            rq="RQ3", stat=f"onset of the lead on Ad-hoc ZZ (d={d}, {q}) against the best classical model AT EACH N: smallest N from which the 95 % CI lies above 0 at every larger N",
            source="tables/fig3b_quantum_minus_best_classical_at_each_N.csv", query=f"dataset=='adhoc_zz', d=={d}, model=='{q}'",
            panel=f"ADHOC-{d}", d=d, models=q, kind="int", display="none up to the largest N" if not np.isfinite(onset) else f"{int(onset)}",
            used="abstract; RQ3 answer; pillar (b)" if q == "QSVM-ZZ" else "RQ3 answer", note=nt)
        if np.isfinite(onset):
            v = s_[s_.N == onset].iloc[0]
            add(f"HL.onsetN.ADHOC-{d}.{q}.diff", v.median_diff, ci=(v.ci95_lo, v.ci95_hi), run="PH" if q != "VQC-ZZ-L4" else "R", ref=REF["PHX"],
                label="PH" if q != "VQC-ZZ-L4" else "R", rq="RQ3", stat=f"lead at the onset N ({int(onset)}), test AUC",
                source="tables/fig3b_quantum_minus_best_classical_at_each_N.csv", query=f"dataset=='adhoc_zz', d=={d}, model=='{q}', N=={int(onset)}",
                panel=f"ADHOC-{d}", d=d, models=q, N=int(onset), kind="s2")
# largest per-N shortfall of the angle-encoded models (H3-rule best classical), ordinary panels
for q in ("QSVM-Angle", "QKRR-Angle", "VQC-L4", "VQC-L1", "QSVM-ZZ", "QKRR-ZZ", "VQC-ZZ-L4"):
    s_ = pnb[(pnb.model == q) & pnb.apply(lambda r: (r.dataset, r.d) in ORD6, axis=1)]
    if s_.empty:
        continue
    i_ = s_.median_diff.idxmin()
    add(f"HL.maxshortfall.{q}", -s_.median_diff.min(), run="PH", ref=REF["PHX"], label="PH" if q != "VQC-ZZ-L4" else "R", rq="RQ3",
        stat=f"largest per-N shortfall of {q} below the best classical model (H3 rule), over ordinary panels and N",
        source="tables/fig3b_quantum_minus_best_classical_per_N.csv", query=f"model=='{q}', ordinary panels -> -min(median_diff)", models=q,
        kind="f3", note=f"at {s_.loc[i_, 'panel']}, N={int(s_.loc[i_, 'N'])}", used="Write/Avoid; RQ3 answer" if q in ("QSVM-Angle", "QKRR-Angle", "VQC-L4") else "")
ang = pnb[pnb.model.isin(["QSVM-Angle", "QKRR-Angle", "VQC-L4"]) & pnb.apply(lambda r: (r.dataset, r.d) in ORD6, axis=1)]
add("HL.maxshortfall.angle3", -ang.median_diff.min(), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
    stat="largest per-N shortfall of QSVM-Angle, QKRR-Angle or VQC-L4 below the best classical model, ordinary panels, any N",
    source="tables/fig3b_quantum_minus_best_classical_per_N.csv", query="those 3 models, ordinary panels -> -min(median_diff)", kind="f3",
    note=f"{ang.loc[ang.median_diff.idxmin(), 'model']} at {ang.loc[ang.median_diff.idxmin(), 'panel']}, N={int(ang.loc[ang.median_diff.idxmin(), 'N'])}",
    used="Write/Avoid; RQ3 answer; core message")
ang_n = ang[ang.dataset != "two_curves"]
add("HL.maxshortfall.angle3.noTC", -ang_n.median_diff.min(), run="PH", ref=REF["PHX"], label="PH", rq="RQ3",
    stat="same, excluding Two Curves", source="tables/fig3b_quantum_minus_best_classical_per_N.csv", query="... dataset!='two_curves'", kind="f3",
    note=f"{ang_n.loc[ang_n.median_diff.idxmin(), 'model']} at {ang_n.loc[ang_n.median_diff.idxmin(), 'panel']}, N={int(ang_n.loc[ang_n.median_diff.idxmin(), 'N'])}")
# aggregated CV optimism: smallest N from which the median over ordinary panels is <= 0.02 at every larger N
optAgg = {}
for m in QA:
    pans = ORD6 if m != "VQC-ZZ-L4" else [p for p in ORD6 if p[1] == 4]
    agg = {}
    for n in sorted(allcells.N.unique()):
        a = panel_agg(allcells, "cv_opt_median", [m], lambda mm, d, s, n=n: n, pans)
        if m in a:
            agg[n] = a[m][0]
    ok = [n for n in sorted(agg) if all(agg[k] <= 0.02 for k in agg if k >= n)]
    optAgg[m] = min(ok) if ok else np.nan
    add(f"PHX.OPT.agg_within002.{m}", optAgg[m], run="PH", ref=REF["PHX"], label="PH" if m != "VQC-ZZ-L4" else "R", rq="RQ1",
        stat=f"smallest N from which the MEDIAN over ordinary panels of {m}'s CV optimism is <= 0.02 at every larger N",
        source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query="tables/percell_*.csv cv_opt_median, median over panels", models=m, kind="int")
add("HL.OPT.agg_within.max", max(v for v in optAgg.values() if np.isfinite(v)), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest such N over the 7 quantum models (median-over-panels definition)", source="(PHX rows)", query="max of PHX.OPT.agg_within002.*",
    kind="int", used="abstract; RQ1 answer")
add("HL.OPT.agg_within.min", min(v for v in optAgg.values() if np.isfinite(v)), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="smallest such N over the 7 quantum models", source="(PHX rows)", query="min of PHX.OPT.agg_within002.*", kind="int", used="RQ1 answer")
# ZZ kernels that still memorise at the largest N
zzm = top[top.model.isin(["QSVM-ZZ", "QKRR-ZZ"]) & (top.dataset == "magic") & (top.d == 8)]
add("HL.GAP.Nmax.ZZ.MAGIC8.min", zzm.gap_median.min(), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="ZZ kernels on MAGIC d=8: median train-test gap at N=1,024, smaller of QSVM-ZZ/QKRR-ZZ", source=SRC_T1,
    query="tables/percell_T1.csv: MAGIC-8, ZZ kernels, N=1024 -> min(gap_median)", kind="f2", used="RQ1 answer")
add("HL.GAP.Nmax.ZZ.MAGIC8.max", zzm.gap_median.max(), run="T1", ref=REF["T1"], label="P", rq="RQ1",
    stat="same, larger", source=SRC_T1, query="... max(gap_median)", kind="f2", used="RQ1 answer")
others = top[~(top.model.isin(["QSVM-ZZ", "QKRR-ZZ"]) & (top.dataset == "magic") & (top.d == 8))]
add("HL.GAP.Nmax.panelmax.excl_ZZ_MAGIC8", others.gap_median.max(), run="PH", ref=REF["PHX"], label="PH", rq="RQ1",
    stat="largest per-panel median gap at the largest N, quantum models on ordinary panels, excluding the ZZ kernels on MAGIC d=8",
    source=f"{SRC_T1}; results/r39/r2/runs_all.parquet", query="per (panel, model) at max N, excluding (ZZ kernels, MAGIC-8) -> max(gap_median)",
    kind="f3", note=f"{others.loc[others.gap_median.idxmax(), 'model']} on {others.loc[others.gap_median.idxmax(), 'panel']}", used="RQ1 answer")
# R5: how many models move by >= 0.10 on Two Curves d=4
add("R5.spread.TC4.n_ge_0.10", int((tc4.aulc_median >= 0.10).sum()), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: models (of 9) whose median AULC on Two Curves d=4 moves by >= 0.10 across the 3 instances", source="results/r39/analysis/r5_aulc_by_instance.csv",
    query="TC d=4: count(max-min >= 0.10)", kind="int", used="Limitations; Key findings 11")
add("R5.spread.TC4.min_ge010", tc4[tc4.aulc_median >= 0.10].aulc_median.min(), run="R5", ref=REF["R"], label="R", rq="RQ3",
    stat="R5: among those models, the smallest spread", source="results/r39/analysis/r5_aulc_by_instance.csv", query="TC d=4, spread>=0.10 -> min", kind="f2",
    used="Key findings 11")
add("R5.spread.TC4.min.model", str(tc4.loc[tc4.aulc_median.idxmin(), "model"]), run="R5", ref=REF["R"], label="R",
    stat="model with the smallest spread on Two Curves d=4", source="results/r39/analysis/r5_aulc_by_instance.csv", query="argmin", kind="str",
    display=str(tc4.loc[tc4.aulc_median.idxmin(), "model"]))

# ============================================================================= HL: other headline numbers (copies with stable short IDs)
def copy(new, old, used, note=""):
    r = next(x for x in ROWS if x["id"] == old)
    add(new, r["value"], run=r["run"], ref=r["ref"], label=r["label"], rq=r["rq"], panel=r["panel"], d=r["d"], models=r["models"],
        N=r["N"], stat=r["statistic"] + f" (headline copy of {old})", source=r["source_file"], query=r["query"], ci=(r["ci_low"], r["ci_high"]),
        seeds=r["seeds"], used=used, display=r["display"], note=note or r["note"])


copy("HL.R2all", "T1.H2a.R2.all.all", "abstract; RQ1 answer; pillar (d)")
copy("HL.R2magic", "T1.H2a.R2.dataset.magic", "RQ1 answer; pillar (d)")
copy("HL.M4.P1", "M4.P1.met", "RQ1 answer; pillar (d)")
copy("HL.M4.P2", "M4.P2.met", "pillar (d)")
copy("HL.H3.adhoc4.QSVM-ZZ", "T1.H3.ADHOC-4.QSVM-ZZ", "abstract; pillar (b); RQ3 answer")
copy("HL.H3.adhoc8.QSVM-ZZ", "T1.H3.ADHOC-8.QSVM-ZZ", "RQ3 answer")
copy("HL.R2.adhoc4.vs_bestC", "R2.bestc.ADHOC-4", "abstract; pillar (b); RQ3 answer")
copy("HL.angle_vqc.equiv", "M5.angle_vs_vqc.count0.01", "abstract; RQ2 answer")
copy("HL.angle_rbf.equiv.T1", "M5.angle_vs_rbf.count0.01", "abstract; RQ3 answer")
copy("HL.angle_rbf.equiv.R4", "R4.tost.count0.01", "abstract; RQ3 answer")
copy("HL.R5.losstie", "R5.vsbest.loss_or_tie", "abstract; RQ3 answer")
copy("HL.R5.n", "R5.vsbest.n", "abstract")
copy("HL.R6.lightcone", "R6.VQC-L1-AllZ-VQC-L1", "Key findings 9; pillar (e)")
copy("HL.R6.depth", "R6.VQC-L4-VQC-L1-AllZ", "Key findings 9; pillar (e)")
copy("HL.R6.total", "R6.VQC-L4-VQC-L1", "Key findings 9; pillar (e)")
copy("HL.H2b.TC8", "T1.H2b.gain.TC-8", "RQ2 answer; pillar (e)")
copy("HL.H2b.TC4", "T1.H2b.gain.TC-4", "RQ2 answer; pillar (e)")
copy("HL.lightcone.TC4.x0", "PH.lightcone.TC-4.RBF-SVM.drop_x0", "pillar (e)")

# ============================================================================= write
bank = pd.DataFrame(ROWS)
bank.to_csv(OUT / "number_bank.csv", index=False)
(OUT / "extract_log.txt").write_text("\n".join(LOG) + f"\n\nrows: {len(bank)}\nrepo commit read: {COMMIT}\n", encoding="utf-8")
print(f"number_bank.csv: {len(bank)} rows; repo commit {COMMIT}")
