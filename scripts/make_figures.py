"""Publication figures F1-F6 (DECISIONS.md #37) from the Tier 1 results and the follow-up outputs.

    python scripts/make_figures.py [--only F1,F3]

Writes figures/paper/F*.pdf and .png. Colour roles are fixed across figures (validated palette, all-pairs, light
mode): ZZ embedding = blue, Angle embedding = orange, VQC = aqua, classical reference = neutral ink. Identity never
relies on colour alone (markers, line styles, legends).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.utils import PROJECT_ROOT  # noqa: E402

BLUE, ORANGE, AQUA, INK2, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#52514e", "#898781"
BLUE_RAMP = ["#86b6ef", "#2a78d6", "#104281"]          # sequential steps 250 / 450 / 650
ORANGE_RAMP = ["#f4a37f", "#eb6834", "#a8401a"]
GRID, AXIS, INK, SURFACE = "#e1e0d9", "#c3c2b7", "#0b0b0b", "#ffffff"
DS_LABEL = {"hidden_manifold": "Hidden Manifold", "two_curves": "Two Curves", "adhoc_zz": "Ad-hoc ZZ", "magic": "MAGIC"}
DS_ORDER = ["hidden_manifold", "two_curves", "magic", "adhoc_zz"]
RES = PROJECT_ROOT / "results"
FU = RES / "followup"
OUT = PROJECT_ROOT / "figures" / "paper"


def plt_setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True, "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42, "ps.fonttype": 42})
    return plt


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight")
    print(f"wrote {OUT / name}.pdf/.png")


def mk(ax, x, y, color, marker, ls="-", label=None, hollow=False, ms=4.2, lw=1.6, zorder=3, mew=0.9):
    ax.plot(x, y, ls, color=color, lw=lw, marker=marker, ms=ms, mew=mew,
            mec=color if hollow else SURFACE, mfc=SURFACE if hollow else color, label=label, zorder=zorder)


def log2_axis(ax, Ns):
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ns)
    ax.set_xticklabels([f"{n}" if n in (8, 32, 128, 512) or len(Ns) < 6 else "" for n in Ns])
    ax.minorticks_off()


# ----------------------------------------------------------------------------- F1
def F1():
    """Learning curves: ZZ vs Angle kernels vs VQC vs classical RBF (median test AUC, IQR)."""
    import pandas as pd
    plt = plt_setup()
    df = pd.read_parquet(RES / "tier1" / "runs_all.parquet")
    df = df[(df.label_mode == "true") & ~(df.model.str.startswith("VQC") & (df.d == 8) & (df.N == 1024))]
    series = [("QSVM-ZZ", BLUE, "o", "-", False), ("QSVM-Angle", ORANGE, "s", "-", False),
              ("VQC-L4", AQUA, "^", "-", False), ("VQC-L1", AQUA, "v", "--", True), ("RBF-SVM", INK2, "D", "-", False)]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True)
    for r, d in enumerate((4, 8)):
        for c, ds in enumerate(DS_ORDER):
            ax = axes[r, c]
            sub = df[(df.dataset == ds) & (df.d == d)]
            for m, col, mkr, ls, hol in series:
                g = sub[sub.model == m].groupby("N").test_auc
                med, q1, q3 = g.median(), g.quantile(.25), g.quantile(.75)
                ax.fill_between(med.index, q1, q3, color=col, alpha=0.10, lw=0, zorder=1)
                mk(ax, med.index, med.values, col, mkr, ls, label=m, hollow=hol, ms=3.6, lw=1.3)
            ax.axhline(0.5, color=AXIS, lw=0.8, zorder=0)
            log2_axis(ax, [8, 16, 32, 64, 128, 256, 512, 1024])
            if r == 0:
                ax.set_title(DS_LABEL[ds])
            if c == 0:
                ax.set_ylabel(f"d = {d}\ntest AUC (median, IQR)")
            if r == 1:
                ax.set_xlabel("training set size N")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04), handlelength=2.2)
    fig.text(0.5, -0.02, "VQC at d = 8: N <= 512 (Amendment 1). All 11 models: figures/tier1/learning_curves.pdf.",
             ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "F1_learning_curves")
    plt.close(fig)


# ----------------------------------------------------------------------------- F2
def F2():
    """Bandwidth: dense fixed-bandwidth KRR (alpha by CV). Rows 1-2: median AULC vs gamma (ZZ, Angle; best RBF as
    reference; post hoc: ZZ at 2^-8, 2^-7 and the best RBF with the small-gamma ZZ metric). Row 3: off-diagonal
    mean of the training Gram at N = 256 vs gamma, with the Haar value 2^-d."""
    import pandas as pd
    p = FU / "m1_robustness" / "dense_aulc.csv"
    if not p.exists():
        print("F2: missing", p)
        return
    plt = plt_setup()
    dense = pd.read_csv(p)
    pa = FU / "m1_anisotropy" / "aulc_by_bandwidth.csv"           # post hoc: gamma 2^-8, 2^-7; c 0.001, 0.003; metric RBF
    if pa.exists():
        ext = pd.read_csv(pa).rename(columns={"aulc": "aulc_median"})
        dense = pd.concat([dense, ext[~ext.set_index(["dataset", "d", "family", "bandwidth"]).index.isin(
            dense.set_index(["dataset", "d", "family", "bandwidth"]).index)]], ignore_index=True)
    fig, axes = plt.subplots(3, 4, figsize=(7.2, 5.4), sharex=True)
    xt = [2.0 ** k for k in range(-8, 2)]
    for r, d in enumerate((4, 8)):
        for c, ds in enumerate(DS_ORDER):
            ax = axes[r, c]
            sub = dense[(dense.dataset == ds) & (dense.d == d)]
            ax.axvspan(0.25, 2.0, color=GRID, alpha=0.45, lw=0, zorder=0)
            for fam, col, mkr in (("zz", BLUE, "o"), ("angle", ORANGE, "s")):
                g = sub[sub.family == fam].sort_values("bandwidth")
                ax.fill_between(g.bandwidth, g.aulc_q1, g.aulc_q3, color=col, alpha=0.12, lw=0, zorder=1)
                mk(ax, g.bandwidth, g.aulc_median, col, mkr, label={"zz": "ZZ kernel", "angle": "Angle kernel"}[fam],
                   ms=3.6, lw=1.3)
            rb = sub[sub.family == "rbf"]
            ax.axhline(rb.aulc_median.max(), color=INK2, lw=1.0, zorder=2, label="RBF kernel, best c")
            mr = sub[sub.family == "metric_rbf"]
            if len(mr):
                ax.axhline(mr.aulc_median.max(), color=INK2, lw=1.0, ls=(0, (2, 1.5)), zorder=2,
                           label="Gaussian with the small-$\\gamma$ ZZ metric, best c")
            if r == 0:
                ax.set_title(DS_LABEL[ds])
            if c == 0:
                ax.set_ylabel(f"d = {d}\nAULC (median, IQR)")
    for c, ds in enumerate(DS_ORDER):
        ax = axes[2, c]
        sub = dense[dense.dataset == ds]
        for fam, ramp, mkr, nm in (("zz", BLUE_RAMP, "o", "ZZ"), ("angle", ORANGE_RAMP, "s", "Angle")):
            for d, col in ((4, ramp[0]), (8, ramp[2])):
                g = sub[(sub.family == fam) & (sub.d == d)].sort_values("bandwidth")
                mk(ax, g.bandwidth, g.offdiag_mean_N256, col, mkr, label=f"{nm}, d = {d}", ms=3.2, lw=1.2)
        for d, ls in ((4, "-"), (8, "-")):
            ax.axhline(2.0 ** -d, color=INK2, lw=0.8)
            ax.text(xt[0], 2.0 ** -d * 1.25, f"Haar $2^{{-{d}}}$", fontsize=6, color=INK2)
        ax.set_yscale("log")
        ax.set_xlabel(r"kernel bandwidth $\gamma$")
        if c == 0:
            ax.set_ylabel("mean off-diagonal K\n(N = 256)")
    for ax in axes.ravel():
        ax.set_xscale("log", base=2)
        ax.set_xticks(xt)
        ax.set_xticklabels(["$2^{-8}$", "", "$2^{-6}$", "", "$2^{-4}$", "", "$2^{-2}$", "", "1", ""])
        ax.minorticks_off()
    h, l = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[2, 0].get_legend_handles_labels()
    fig.legend(h + h2, l + l2, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06), fontsize=7)
    fig.text(0.5, -0.015, r"Shaded: preregistered grid $\gamma \in [0.25, 2]$. KRR, $\alpha$ by inner CV from "
             r"$\{10^{-4}, 10^{-2}, 1\}$; 25 seeds; AULC over N = 8 ... 1024. ZZ at $\gamma < 2^{-6}$ and the metric "
             r"Gaussian are post hoc.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=0.7, w_pad=0.6)
    save(fig, "F2_bandwidth")
    plt.close(fig)


# ----------------------------------------------------------------------------- F3
def F3():
    """Double descent: measured mean test MSE (markers) and eigenlearning theory (lines) vs N; rank bounds marked."""
    import pandas as pd
    p = FU / "m4_double_descent" / "curves.csv"
    if not p.exists():
        print("F3: missing", p)
        return
    plt = plt_setup()
    from matplotlib.ticker import FuncFormatter, LogLocator
    cur = pd.read_csv(p)
    sel = [("QKRR-ZZ", 1.0, BLUE, "o", r"ZZ, $\gamma$ = 1"), ("QKRR-Angle", 2.0, ORANGE, "s", r"Angle, $\gamma$ = 2"),
           ("RBF-KRR", 1.0, INK2, "D", "RBF, c = 1")]
    fig, axes = plt.subplots(4, 3, figsize=(7.2, 7.4), sharex="col")
    for c, d in enumerate((3, 4, 5)):
        for r, ds in enumerate(DS_ORDER):
            ax = axes[r, c]
            sub = cur[(cur.dataset == ds) & (cur.d == d)]
            for k, prm, col, mkr, lab in sel:
                g = sub[(sub.kernel == k) & (sub.param == prm)].sort_values("N")
                ax.plot(g.N, g.test_mse_mean, mkr, color=col, ms=3.4, mec=SURFACE, mew=0.6, label=f"{lab}: measured",
                        zorder=3)
                if g.pred_mse.notna().any():
                    ax.plot(g.N, g.pred_mse, "-", color=col, lw=1.2, label=f"{lab}: theory", zorder=2)
            ax.axvline(4 ** d, color=BLUE, lw=0.8, ls=(0, (3, 2)), alpha=0.7, zorder=1)
            ax.axvline(3 ** d, color=ORANGE, lw=0.8, ls=(0, (3, 2)), alpha=0.7, zorder=1)
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.minorticks_off()
            ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            if r == 0:
                ax.set_title(f"d = {d}   ($4^d$ = {4 ** d}, $3^d$ = {3 ** d})")
            if c == 0:
                ax.set_ylabel(f"{DS_LABEL[ds]}\ntest MSE")
            if r == 3:
                ax.set_xlabel("training set size N")
                ticks = [16, 64, 256, 1024] + ([2048] if d == 5 else [])
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(t) if t <= 1024 else "" for t in ticks])
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.035))
    fig.text(0.5, -0.01, r"Fixed-$\alpha$ KRR ($\alpha$ = 0.01), mean over 25 seeds. Vertical lines: rank bounds $4^d$ "
             r"(ZZ, blue) and $3^d$ (Angle, orange); last tick at d = 5 is N = 2048.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, "F3_double_descent")
    plt.close(fig)


# ----------------------------------------------------------------------------- F4
def F4():
    """Scaling with d (no training): kernel concentration and VQC gradient variance."""
    import pandas as pd
    pk, pv = FU / "m3_dsweep" / "kernels.csv", FU / "m3_dsweep" / "vqc_gradients.csv"
    if not (pk.exists() and pv.exists()):
        print("F4: missing M3 outputs")
        return
    plt = plt_setup()
    k = pd.read_csv(pk)
    v = pd.read_csv(pv)
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.5))
    gams = [0.125, 0.5, 2.0]
    D = np.arange(2, 13)
    haar_var = (2.0 ** D - 1) / (2.0 ** (2 * D) * (2.0 ** D + 1))
    for ax, emb, ramp, title in ((axes[0], "zz", BLUE_RAMP, "(a) ZZ kernel"), (axes[1], "angle", ORANGE_RAMP, "(b) Angle kernel")):
        for g, col in zip(gams, ramp):
            s = k[(k.embedding == emb) & (k.gamma == g)].groupby("d").offdiag_var.median()
            mk(ax, s.index, s.values, col, "o", label=rf"$\gamma$ = {g:g}", ms=2.8, lw=1.3, mew=0.3)
        ax.plot(D, haar_var, "-", color=INK2, lw=1.0, label="Haar states")
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.set_ylabel("variance of off-diagonal K")
        ax.set_xlabel("qubits d")
        ax.legend(loc="lower left", fontsize=6.3, handlelength=1.6)
    ax = axes[2]
    for emb, col, mkr in (("zz", BLUE, "o"), ("angle", ORANGE, "s")):
        s = k[(k.embedding == emb) & (k.gamma == 1.0)].groupby("d").eff_rank.median()
        mk(ax, s.index, s.values / 500.0, col, mkr, label={"zz": "ZZ", "angle": "Angle"}[emb], ms=2.8, lw=1.3, mew=0.3)
    ax.set_yscale("log")
    ax.set_title(r"(c) effective rank, $\gamma$ = 1", loc="left")
    ax.set_ylabel("participation ratio / M (M = 500)")
    ax.set_xlabel("qubits d")
    ax.legend(loc="lower right", fontsize=6.3)
    ax = axes[3]
    for L, ls, mkr in ((4, "-", "^"), (1, "--", "v")):
        for g, hol in ((1.0, False), (0.25, True)):
            s = v[(v.L == L) & (v.gamma == g)].sort_values("d")
            mk(ax, s.d, s.grad_var_mean, AQUA, mkr, ls, label=rf"L = {L}, $\gamma$ = {g:g}", hollow=hol, ms=3.2, lw=1.3, mew=0.8)
    ax.set_yscale("log")
    ax.set_title("(d) VQC gradients at init", loc="left")
    ax.set_ylabel(r"Var$_\theta$ of $\partial\langle Z_0\rangle/\partial\theta_k$")
    ax.set_xlabel("qubits d")
    ax.legend(loc="lower left", fontsize=6.3, handlelength=2.0)
    for ax in axes:
        ax.set_xticks([2, 4, 6, 8, 10, 12])
        ax.minorticks_off()
    fig.text(0.5, -0.03, "500 preprocessed points per dataset (median over datasets); VQC: 128 random initialisations x "
             "8 inputs per dataset. Haar: variance for random states.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=0.5)
    save(fig, "F4_scaling_with_d")
    plt.close(fig)


# ----------------------------------------------------------------------------- F5
def F5():
    """Diagnostic critique: KTA, vacuous s_K, effective dimension, and g_CQ vs realised advantage."""
    import pandas as pd
    p = FU / "m2_spectral" / "runs.parquet"
    if not p.exists():
        print("F5: missing", p)
        return
    plt = plt_setup()
    t = pd.read_parquet(p)
    fam = lambda m: "zz" if "ZZ" in m else "angle" if "Angle" in m else "rbf"
    t["fam"] = t.model.map(fam)
    cols = {"zz": BLUE, "angle": ORANGE, "rbf": INK2}
    names = {"zz": "ZZ kernels", "angle": "Angle kernels", "rbf": "RBF kernels"}
    fig, axs = plt.subplots(2, 2, figsize=(7.0, 5.0))
    axes = axs.ravel()
    # (a) uncentred vs centred KTA at d = 8, N = 256; identity kernel gives 1/sqrt(N)
    ax = axes[0]
    N0 = 256
    for i, f in enumerate(("zz", "angle", "rbf")):
        s = t[(t.fam == f) & (t.d == 8) & (t.N == N0)]
        ax.plot([s.kta_uncentred.median()], [i], "o", color=cols[f], mfc=SURFACE, mec=cols[f], ms=6, mew=1.2,
                label="uncentred" if i == 0 else None)
        ax.plot([s.kta_centred.median()], [i], "o", color=cols[f], mec=SURFACE, ms=6, mew=0.8,
                label="centred" if i == 0 else None)
        ax.plot([s.kta_uncentred.median(), s.kta_centred.median()], [i, i], "-", color=cols[f], lw=1.0, zorder=0)
    ax.axvline(1 / np.sqrt(N0), color=INK, lw=0.8)
    ax.text(1 / np.sqrt(N0), -0.42, r" $1/\sqrt{N}$ (identity kernel)", fontsize=6.4, color=INK2, va="top")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["ZZ", "Angle", "RBF"])
    ax.set_ylim(2.6, -0.5)
    ax.set_xlabel(f"kernel-target alignment (d = 8, N = {N0})")
    ax.set_title("(a) centring reverses the KTA ranking", loc="left")
    from matplotlib.lines import Line2D
    ax.legend([Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, ms=6, mew=1.2),
               Line2D([], [], ls="", marker="o", mfc=INK2, mec=SURFACE, ms=6)], ["uncentred", "centred"],
              loc="upper right", fontsize=6.8, handletextpad=0.3)
    # (b) sqrt(s_K/N) vs gap; (c) d_eff/N vs gap
    c = pd.read_csv(FU / "m2_spectral" / "correlations.csv")
    r = c[c.scope == "all kernels"].set_index("measure")
    rng = np.random.default_rng(0)
    idx = rng.permutation(len(t))
    for ax, x, lab, key, ttl in ((axes[1], np.sqrt(t.sK_over_N.values), r"$\sqrt{s_K/N}$", "sqrt_sK_over_N",
                                  "(b) norm bound: vacuous right of 1"),
                                 (axes[2], t.d_eff_over_N.values, r"$d_\mathrm{eff}(\lambda)/N$", "d_eff_over_N",
                                  "(c) effective dimension")):
        for f in ("rbf", "angle", "zz"):
            m = (t.fam.values[idx] == f)
            ax.scatter(x[idx][m], t.gap_auc.values[idx][m], s=2.0, color=cols[f], alpha=0.22, lw=0, label=names[f],
                       rasterized=True)
        ax.set_xlabel(lab)
        ax.set_title(ttl, loc="left")
        ax.text(0.97, 0.96, rf"$\rho$ within cells = {r.loc[key, 'rho_within_cell_mean']:+.2f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=6.6, color=INK,
                bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID, lw=0.6))
    axes[1].set_ylabel("generalisation gap (AUC)")
    axes[2].set_ylabel("generalisation gap (AUC)")
    axes[1].set_xscale("log")
    axes[1].axvline(1.0, color=INK, lw=0.8)
    # (d) g_CQ vs realised advantage over the best classical model
    ax = axes[3]
    geo = pd.read_csv(RES / "tier1" / "geometric_difference.csv")
    geo = geo[(geo["lambda"] == 1e-3) & (geo.rbf_c == 1.0)]
    h3 = pd.read_csv(RES / "tier1" / "analysis" / "h3_win_loss.csv")
    runs = pd.read_parquet(RES / "tier1" / "runs_all.parquet", columns=["dataset", "d", "model", "label_mode", "hp_gamma"])
    for emb, model, col, mkr in (("zz", "QSVM-ZZ", BLUE, "o"), ("angle", "QSVM-Angle", ORANGE, "s")):
        for (ds, d), g in h3[h3.quantum_model == model].groupby(["dataset", "d"]):
            gm = runs[(runs.dataset == ds) & (runs.d == d) & (runs.model == model) & (runs.label_mode == "true")].hp_gamma.mode()
            gq = float(geo[(geo.dataset == ds) & (geo.d == d) & (geo.embedding == emb) & (geo.gamma == gm.iloc[0])].g_CQ.iloc[0])
            y = float(g.median_diff.iloc[0])
            ax.scatter([gq], [y], s=24, color=col, marker=mkr, edgecolor=SURFACE, lw=0.8, zorder=3)
            if ds == "adhoc_zz" and emb == "zz":
                ax.annotate(f"Ad-hoc, d = {d}", (gq, y), xytext=(-4, 0), textcoords="offset points", fontsize=6.2,
                            color=INK2, va="center", ha="right")
    ax.scatter([], [], s=24, color=BLUE, marker="o", label="QSVM-ZZ")
    ax.scatter([], [], s=24, color=ORANGE, marker="s", label="QSVM-Angle")
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"geometric difference $g_{CQ}$ vs RBF")
    ax.set_ylabel("AULC minus best classical")
    ax.set_title("(d) large $g_{CQ}$, no advantage", loc="left")
    ax.legend(loc="center left", fontsize=6.8, handletextpad=0.2)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], ls="", marker="o", color=cols[f], ms=5) for f in ("zz", "angle", "rbf")],
               [names[f] for f in ("zz", "angle", "rbf")], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(h_pad=1.2, w_pad=1.0, rect=(0, 0.04, 1, 1))
    save(fig, "F5_diagnostics")
    plt.close(fig)


# ----------------------------------------------------------------------------- F6
def F6():
    """VQC depth: L4 - L1 AULC gain per dataset (H2b) and Two Curves learning curves."""
    import pandas as pd
    plt = plt_setup()
    g = pd.read_csv(RES / "tier1" / "analysis" / "h2_vqc_depth_gain.csv")
    df = pd.read_parquet(RES / "tier1" / "runs_all.parquet")
    df = df[(df.label_mode == "true") & (df.dataset == "two_curves")
            & ~(df.model.str.startswith("VQC") & (df.d == 8) & (df.N == 1024))]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    ax = axes[0]
    order = ["two_curves", "hidden_manifold", "magic", "adhoc_zz"]
    for d, off, hol in ((4, -0.12, False), (8, 0.12, True)):
        s = g[g.d == d].set_index("dataset").loc[order]
        y = np.arange(len(order)) + off
        ax.errorbar(s.median_gain_L4_minus_L1, y, xerr=[s.median_gain_L4_minus_L1 - s.ci_lo, s.ci_hi - s.median_gain_L4_minus_L1],
                    fmt="o", color=AQUA, mfc=SURFACE if hol else AQUA, mec=AQUA, ms=4.5, lw=1.2, capsize=0,
                    label=f"d = {d}" + (" (N <= 512)" if d == 8 else ""))
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DS_LABEL[o] for o in order])
    ax.invert_yaxis()
    ax.set_xlabel("AULC gain VQC-L4 - VQC-L1 (95% CI)")
    ax.set_title("depth helps only on Two Curves")
    ax.legend(loc="lower right", fontsize=6.3)
    for ax, d in ((axes[1], 4), (axes[2], 8)):
        sub = df[df.d == d]
        for m, col, mkr, ls, hol in (("VQC-L4", AQUA, "^", "-", False), ("VQC-L1", AQUA, "v", "--", True),
                                     ("RBF-SVM", INK2, "D", "-", False)):
            gg = sub[sub.model == m].groupby("N").test_auc
            med = gg.median()
            ax.fill_between(med.index, gg.quantile(.25), gg.quantile(.75), color=col, alpha=0.10, lw=0)
            mk(ax, med.index, med.values, col, mkr, ls, label=m, hollow=hol, ms=3.6, lw=1.3)
        log2_axis(ax, [8, 16, 32, 64, 128, 256, 512, 1024])
        ax.set_title(f"Two Curves, d = {d}")
        ax.set_xlabel("training set size N")
        ax.set_ylabel("test AUC")
    axes[1].legend(loc="lower right", fontsize=6.3)
    fig.text(0.5, -0.03, r"At L = 1 the CNOT ring maps the read-out $Z_0$ to $Z_1 \cdots Z_{d-1}$: VQC-L1 is a product of "
             r"single-frequency functions of $x_1 \ldots x_{d-1}$ and ignores $x_0$.", ha="center", fontsize=6.5, color=INK2)
    fig.tight_layout(w_pad=0.8)
    save(fig, "F6_vqc_depth")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="F1,F2,F3,F4,F5,F6")
    a = ap.parse_args(argv)
    for name in a.only.split(","):
        globals()[name.strip()]()


if __name__ == "__main__":
    main()
