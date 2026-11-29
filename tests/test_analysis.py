"""Analysis layer (Section 4) and the H2 eigenlearning code. Uses a SYNTHETIC results table built here
(clearly fake numbers, only to exercise the code paths) plus small real H2 runs."""
import json

import numpy as np
import pandas as pd
import pytest

from qlowdata import analysis as A
from qlowdata.data import dataset_fingerprint, load_dataset
from qlowdata.h2 import eigenlearning, h2_task, h2_theory, solve_kappa, spectrum
from qlowdata.kernels import StateCache
from qlowdata.utils import MODELS, without_budget


def test_holm_matches_definition():
    p = np.array([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(A.holm(p), [0.04, 0.09, 0.09, 0.2])


def test_aulc_trapezoid_on_log2_axis():
    rows = [{"dataset": "x", "d": 4, "model": "LogReg", "seed": 0, "N": n, "test_auc": a, "label_mode": "true"}
            for n, a in zip([8, 16, 32], [0.6, 0.8, 1.0])]
    t = A.aulc_table(pd.DataFrame(rows))
    assert np.isclose(t.aulc.iloc[0], (0.7 + 0.9) / 2)


def test_solve_kappa_and_eigenlearning_identities(rng):
    lam = np.sort(rng.exponential(size=300))[::-1] / 300
    v = rng.normal(size=300)
    v /= np.linalg.norm(v)
    for n, delta in [(5, 1e-3), (50, 1e-2), (200, 1.0)]:
        k = solve_kappa(lam, n, delta)
        assert np.isclose(np.sum(lam / (lam + k)) + delta / k, n, rtol=1e-10)
        r = eigenlearning(lam, v, n, delta, M=300)
        assert r["E0"] > 1 and 0 < r["learnability_target"] < 1
        assert np.isclose(r["pred_train_mse"], (delta / (n * k)) ** 2 * r["pred_mse_raw"])
        assert np.isclose(300 * r["pred_mse_raw"], n * r["pred_train_mse"] + (300 - n) * r["pred_mse_ots"])


def test_spectrum_normalisation(rng):
    X = rng.normal(size=(80, 3))
    K = np.exp(-0.5 * ((X[:, None] - X[None]) ** 2).sum(-1))
    y = rng.choice([-1.0, 1.0], 80)
    lam, v = spectrum(K, y)
    assert np.isclose(lam.sum(), np.trace(K) / 80) and np.isclose(np.sum(v ** 2), 1.0)
    assert np.all(np.diff(lam) <= 1e-12)


def test_eigenlearning_predicts_real_krr(cfg, prepared, tmp_path):
    """Theory vs 6 seeds of real fixed-hyperparameter KRR (RBF and Angle, Hidden Manifold d=4)."""
    c = json.loads(json.dumps(cfg))
    c["h2"].update(gamma=[1.0], rbf_c=[1.0])
    c["paths"]["cache"] = str(tmp_path / "statevectors")
    cache = StateCache(c)
    data = load_dataset(c, "hidden_manifold", 4)
    fingerprint = dataset_fingerprint(c, "hidden_manifold", 4)
    for kind in ("zz", "angle"):
        for split in ("pool", "test"):
            cache.get(data, "hidden_manifold", 4, kind, 1.0, split, fingerprint)
    Ns = [32, 128, 512]
    for s in range(6):
        h2_task(c, "hidden_manifold", 4, s, Ns, str(tmp_path))
    meas = pd.concat([pd.read_parquet(p) for p in tmp_path.glob("*.parquet")])
    th = pd.DataFrame(h2_theory(c, "hidden_manifold", 4, Ns))
    m = meas.groupby(["kernel", "param", "N"]).test_mse.mean().reset_index().merge(th, on=["kernel", "param", "N"])
    m = m[m.kernel != "QKRR-ZZ"]
    rel = np.abs(m.test_mse - m.pred_mse_primary) / m.test_mse
    # the theory is asymptotic in N; with 6 seeds allow 30% at N = 32 and 15% from N = 128 on
    assert rel[m.N >= 128].max() < 0.15 and rel.max() < 0.30, m[["kernel", "N", "test_mse", "pred_mse_primary"]]


def _fake_runs(seed=0):
    """Fake but well-formed results (6 seeds) to exercise every analysis path."""
    r = np.random.default_rng(seed)
    rows = []
    for ds in ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]:
        for d in (4, 8):
            for mi, m in enumerate(MODELS):
                for s in range(6):
                    for N in [8, 16, 32, 64, 128, 256, 512, 1024]:
                        skill = 0.3 + 0.05 * mi + (0.3 if (ds == "adhoc_zz" and "ZZ" in m) else 0)
                        auc = min(0.99, 0.5 + skill * (1 - N ** -0.4) + r.normal(0, 0.01))
                        tr = min(1.0, auc + 0.1 * N ** -0.3)
                        base = {"dataset": ds, "d": d, "N": N, "seed": s, "model": m, "test_auc": auc,
                                "train_auc": tr, "gap_auc": tr - auc, "n_params": 3 * d * 4 + 2 if "VQC" in m else N,
                                "kdiag_sqrt_sK_over_N_sel": (tr - auc) * 3 + r.normal(0, 0.01),
                                "kdiag_sqrt_sK_over_N_ref": (tr - auc) * 2 + r.normal(0, 0.02),
                                "wall_time_tuning_s": 1.0, "wall_time_fit_s": 0.1, "sim_circuits_tuning": N,
                                "sim_circuits_final": N, "hw_circuits_tuning": N * N, "hw_circuits_final": N * N,
                                "failed_run": False, "train_acc_t0": 0.9, "train_acc": 0.8}
                        rows.append({**base, "label_mode": "true"})
                        if N in (16, 64):
                            rows.append({**base, "label_mode": "random", "test_auc": 0.5, "train_acc_t0": 0.95})
    df = pd.DataFrame(rows)
    df["model"] = pd.Categorical(df.model, categories=MODELS, ordered=True)
    return df


def test_full_analysis_runs_on_fake_results(cfg, tmp_path, monkeypatch):
    c = json.loads(json.dumps(cfg))
    c["analysis"]["n_bootstrap"] = 200
    df = _fake_runs()
    res = tmp_path / "results"
    (res / "runs.parquet").mkdir(parents=True)
    df.assign(model=df.model.astype(str)).to_parquet(res / "runs.parquet" / "part0.parquet", index=False)
    V = A.run_full(res, tmp_path / "figs", c)
    for f in ("paired_tests_aulc.csv", "h1_partial_aulc_tests.csv", "h1_iqr.csv", "h1_crossover.csv",
              "power_law_fits.csv", "n_target.csv", "h3_win_loss.csv", "h4_random_labels.csv",
              "h4_gap_correlations.csv", "cost_table.csv", "verdicts.json", "h2_vqc_depth_gain.csv"):
        assert (res / "analysis" / f).exists(), f
    for f in ("learning_curves", "aulc_by_model", "h4_random_label_train_accuracy", "h4_gap_vs_complexity"):
        assert (tmp_path / "figs" / f"{f}.pdf").exists() and (tmp_path / "figs" / f"{f}.png").exists()
    tests = pd.read_csv(res / "analysis" / "paired_tests_aulc.csv")
    assert set(tests.family) == {"quantum_vs_RBF-SVM", "quantum_vs_best_classical", "QSVM_vs_VQC"}
    assert len(tests[tests.family == "QSVM_vs_VQC"]) == 8 * 4
    assert {"H1", "H3", "H4a", "H4b", "H2b"} <= set(V)
    pl = pd.read_csv(res / "analysis" / "power_law_fits.csv")
    assert pl.alpha_median.notna().mean() > 0.9


def test_analysis_under_the_compute_budget(cfg, tmp_path):
    """VQC at d = 8 stops at N = 512; two seeds also have N = 1024 (finished before the amendment). Those runs are
    left out and listed; VQC AULCs at d = 8 run over N <= 512 and every pair is compared on a common N range."""
    c = json.loads(json.dumps(cfg))
    c["analysis"]["n_bootstrap"] = 200
    df = _fake_runs()
    vqc8 = df.model.astype(str).str.startswith("VQC") & (df.d == 8)
    df = df[~(vqc8 & (df.N == 1024) & (df.seed >= 2))]          # seeds 0, 1 keep their N = 1024 runs
    res = tmp_path / "results"
    (res / "runs.parquet").mkdir(parents=True)
    df.assign(model=df.model.astype(str)).to_parquet(res / "runs.parquet" / "part0.parquet", index=False)
    V = A.run_full(res, tmp_path / "figs", c)
    tab = res / "analysis"
    out = pd.read_csv(tab / "outside_budget_runs.csv")
    assert set(out.model) == {"VQC-L1", "VQC-L4"} and set(out.N) == {1024} and (out.n_seeds == 2).all()
    assert V["compute_budget"]["runs_outside_budget_not_analysed"] == 2 * 4 * 2
    aulc = pd.read_csv(tab / "aulc_per_seed.csv")
    v8 = aulc.model.str.startswith("VQC") & (aulc.d == 8)
    assert (aulc[v8].N_max == 512).all() and (aulc[~v8].N_max == 1024).all() and aulc.aulc.notna().all()
    tests = pd.read_csv(tab / "paired_tests_aulc.csv")
    assert (tests.n_seeds == 6).all()
    tv = tests.model_a.str.startswith("VQC") | tests.model_b.str.startswith("VQC")
    assert (tests[tv & (tests.d == 8)].N_max_aulc == 512).all()
    assert (tests[~(tv & (tests.d == 8))].N_max_aulc == 1024).all()
    # the classical arm of a VQC contrast at d = 8 is recomputed on N <= 512
    r = tests[(tests.family == "quantum_vs_best_classical") & (tests.model_a == "VQC-L4") & (tests.dataset == "magic")
              & (tests.d == 8)].iloc[0]
    ref = A.aulc_table(A.load_runs(res), max_N=512, cfg=c)
    ref = ref[(ref.dataset == "magic") & (ref.d == 8) & (ref.model == r.model_b)].aulc.median()
    assert np.isclose(r.median_b, ref)
    gain = pd.read_csv(tab / "h2_vqc_depth_gain.csv")
    assert set(gain[gain.d == 8].N_max_aulc) == {512} and set(gain[gain.d == 4].N_max_aulc) == {1024}
    comp = pd.read_csv(tab / "sensitivity_verdict_comparison.csv")
    assert {"H1a", "H1b", "H2b", "H3", "H4a", "H4b"} <= set(comp.hypothesis)
    assert (tab / "sensitivity_N_le_512" / "paired_tests_aulc.csv").exists()
    assert (pd.read_csv(tab / "sensitivity_N_le_512" / "aulc_per_seed.csv").N_max == 512).all()
    cost = pd.read_csv(tab / "cost_table.csv")
    assert cost[cost.outside_budget].N.unique().tolist() == [1024]


def test_aulc_without_budget_matches_the_preregistered_definition(cfg):
    df = _fake_runs()
    a = A.aulc_table(df)                                   # preregistered code path (all N present)
    b = A.aulc_table(df, cfg=without_budget(cfg))
    assert np.allclose(a.aulc.values, b.aulc.values) and (b.N_max == 1024).all()
