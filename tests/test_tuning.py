"""Stage 4: equal-budget tuning, paired subsets, threshold rule, metrics, diagnostics, records."""
import copy

import numpy as np
import pytest

from qlowdata.data import class_permutations, load_dataset, training_indices
from qlowdata.kernels import geometric_difference, kernel_diagnostics
from qlowdata.metrics import auc, balanced_accuracy, best_ba_threshold, performance, predict_at
from qlowdata.models import model_configs
from qlowdata.tuning import RunContext, make_folds, n_folds, tune_and_fit
from qlowdata.utils import MODELS


def _ctx(cfg, dataset, d, N, seed=0, test_override=None):
    from qlowdata.data import dataset_fingerprint
    from qlowdata.kernels import StateCache
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    idx = training_indices(class_permutations(cfg, dataset, d, seed, data["y_pool"]), N)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp)
    X_test, y_test = (data["X_test"], data["y_test"]) if test_override is None else test_override
    return RunContext(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=data["X_pool"][idx],
                      y_train=data["y_pool"][idx], X_test=X_test, y_test=y_test, train_idx=idx, state_getter=getter)


def test_equal_budget_assertion(cfg):
    for m in MODELS:
        assert len(model_configs(cfg, m)) == 12
    bad = copy.deepcopy(cfg)
    bad["tuning"]["grids"]["C"] = [0.1, 1.0]
    with pytest.raises(AssertionError):
        model_configs(bad, "QSVM-ZZ")
    bad = copy.deepcopy(cfg)
    bad["tuning"]["grids"]["mlp_wd"] = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
    with pytest.raises(AssertionError):
        model_configs(bad, "MLP")


def test_k_rule(cfg):
    assert [n_folds(N, cfg) for N in (8, 16, 32, 64, 1024)] == [4, 5, 3, 3, 3]


@pytest.mark.parametrize("N", [8, 16, 64])
def test_folds_stratified_shared_and_complete(cfg, prepared, N):
    ctx = _ctx(cfg, "hidden_manifold", 4, N)
    f_a = make_folds(ctx, "QSVM-ZZ", list(range(12)))
    f_b = make_folds(ctx, "VQC-L4", list(range(12)))
    for fa, fb in zip(f_a, f_b):                       # shared scope: identical for every model/config
        for (ta, va), (tb, vb) in zip(fa, fb):
            np.testing.assert_array_equal(va, vb)
    allv = np.sort(np.concatenate([va for _, va in f_a[0]]))
    np.testing.assert_array_equal(allv, np.arange(N))
    for tr, va in f_a[0]:
        assert set(np.unique(ctx.y_train[va])) == {-1, 1} and set(np.unique(ctx.y_train[tr])) == {-1, 1}


def test_paired_subsets_identical_for_all_models(cfg, prepared):
    data = load_dataset(cfg, "magic", 8)
    a = training_indices(class_permutations(cfg, "magic", 8, 3, data["y_pool"]), 128)
    b = training_indices(class_permutations(cfg, "magic", 8, 3, data["y_pool"]), 128)
    np.testing.assert_array_equal(a, b)   # the subset function has no model argument at all


def test_threshold_rule_bruteforce(rng):
    for _ in range(50):
        n = rng.integers(6, 40)
        y = rng.choice([-1, 1], n)
        y[:2] = [-1, 1]
        s = np.round(rng.normal(size=n) + 0.8 * y, 1)   # ties on purpose
        t = best_ba_threshold(y, s)
        u = np.unique(s)
        cands = np.r_[u[0] - 1, (u[1:] + u[:-1]) / 2, u[-1] + 1]
        best = max(balanced_accuracy(y, predict_at(s, c)) for c in cands)
        assert np.isclose(balanced_accuracy(y, predict_at(s, t)), best)


def test_threshold_tie_prefers_zero():
    y = np.array([-1, -1, 1, 1])
    s = np.array([-3.0, -2.0, 2.0, 3.0])
    assert best_ba_threshold(y, s) == 0.0


def test_metrics_basic():
    y = np.array([-1, -1, 1, 1])
    assert auc(y, np.array([0.1, 0.2, 0.3, 0.4])) == 1.0
    assert auc(y, np.zeros(4)) == 0.5
    p = performance(y, np.array([-1, -1, 1, 1.0]), y, np.array([1, -1, 1, -1.0]), 0.0)
    assert p["train_acc"] == 1.0 and p["test_acc"] == 0.5 and p["gap_acc"] == 0.5


def test_selection_uses_pooled_oof_auc_and_test_set_never_used(cfg, prepared):
    ctx = _ctx(cfg, "adhoc_zz", 4, 32)
    res = tune_and_fit(ctx, "QKRR-ZZ")
    cv = np.asarray(res["details"]["cv_auc_per_config"])
    assert res["row"]["selected_config_id"] == int(np.argmax(cv))
    # different (garbage) test set -> identical tuning, threshold and training metrics
    data = load_dataset(cfg, "adhoc_zz", 4)
    rng = np.random.default_rng(0)
    fake = (rng.uniform(0, np.pi, data["X_test"].shape), rng.permutation(data["y_test"]))
    res2 = tune_and_fit(_ctx(cfg, "adhoc_zz", 4, 32, test_override=fake), "QKRR-ZZ")
    np.testing.assert_allclose(res2["details"]["cv_auc_per_config"], cv)
    for k in ("selected_config_id", "threshold", "train_auc", "train_acc"):
        assert res2["row"][k] == res["row"][k]


@pytest.mark.parametrize("model", MODELS)
def test_every_model_end_to_end_small(cfg, prepared, model):
    res = tune_and_fit(_ctx(cfg, "hidden_manifold", 4, 16), model)
    r = res["row"]
    assert r["n_configs_evaluated"] == 12 and r["k_folds"] == 5
    for k in ("train_auc", "test_auc", "train_acc", "test_acc", "train_bacc", "test_bacc"):
        assert 0 <= r[k] <= 1
    if model.startswith("Q") or model.startswith("RBF"):
        assert np.isfinite(r["kdiag_kta"]) and np.isfinite(r["kdiag_sK_ref"])
    if model.startswith("VQC"):
        assert len(res["details"]["loss_curve_final_fit"]) == 300 and np.isfinite(r["vqc_grad_var_init"])
        L = int(model[-1])
        assert r["hw_circuits_final"] == 300 * 16 * (1 + 2 * 3 * 4 * L)
    if model.startswith("QSVM"):
        assert r["hw_circuits_final"] == 16 * 15 // 2 + 16 * 2000


def test_random_label_run_reuses_config(cfg, prepared):
    from qlowdata.data import random_labels
    ctx = _ctx(cfg, "hidden_manifold", 4, 16)
    true = tune_and_fit(ctx, "QSVM-Angle")
    sel = true["row"]["selected_config_id"]
    ctx_r = _ctx(cfg, "hidden_manifold", 4, 16)
    ctx_r.y_train = random_labels(cfg, "hidden_manifold", 4, 0, 16, ctx_r.y_train)
    rnd = tune_and_fit(ctx_r, "QSVM-Angle", fixed_config_id=sel)
    assert rnd["row"]["selected_config_id"] == sel and rnd["row"]["n_configs_evaluated"] == 1


def test_kernel_diagnostics_known_values():
    y = np.array([1, 1, -1, -1, 1, -1.0])
    K = np.outer(y, y)
    dg = kernel_diagnostics(K, y, alpha=0.1, alpha_ref=0.001)
    assert np.isclose(dg["kdiag_kta"], 1.0)
    I = np.eye(6)
    dg = kernel_diagnostics(I, y, alpha=0.5, alpha_ref=0.001)
    assert np.isclose(dg["kdiag_sK_sel"], 6 / 1.5) and np.isclose(dg["kdiag_sqrt_sK_over_N_sel"], np.sqrt(4 / 6))
    assert np.isclose(dg["kdiag_eig_01"], 1 / 6) and np.isnan(dg["kdiag_eig_20"])
    assert np.isclose(dg["kdiag_offdiag_mean"], 0.0)


def test_geometric_difference_identity(rng):
    A = rng.normal(size=(30, 5))
    K = np.exp(-0.5 * ((A[:, None] - A[None]) ** 2).sum(-1))
    assert np.isclose(geometric_difference(K, K, 1e-10), 1.0, atol=1e-3)
    assert geometric_difference(K, np.eye(30), 1e-3) > 1.0


def test_record_roundtrip(cfg, prepared, tmp_path):
    import pyarrow.dataset as pads
    from qlowdata.run import existing_keys, run_key, write_record
    (tmp_path / "runs.parquet").mkdir()
    (tmp_path / "runs_json").mkdir()
    res = tune_and_fit(_ctx(cfg, "hidden_manifold", 4, 8), "LogReg")
    kv = {"dataset": "hidden_manifold", "d": 4, "N": 8, "seed": 0, "model": "LogReg", "L": None, "label_mode": "true"}
    meta = {"run_id": "x", "config_hash": "h", "git_commit": "nogit", "timestamp_utc": "t", "data_fingerprint": "f"}
    write_record(tmp_path, kv, res["row"], res["details"], meta, cfg)
    res = tune_and_fit(_ctx(cfg, "hidden_manifold", 4, 8), "VQC-L1")
    write_record(tmp_path, {**kv, "model": "VQC-L1", "L": 1}, res["row"], res["details"], meta, cfg)
    df = pads.dataset(tmp_path / "runs.parquet", format="parquet").to_table().to_pandas()
    assert len(df) == 2 and set(df.model) == {"LogReg", "VQC-L1"}
    assert run_key("hidden_manifold", 4, 8, 0, "LogReg", "true") in existing_keys(tmp_path)
