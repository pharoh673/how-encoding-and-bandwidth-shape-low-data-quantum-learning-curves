"""Stage 3: classical baselines."""
import numpy as np
import pytest
from sklearn.svm import SVC

from qlowdata.data import class_permutations, load_dataset, training_indices
from qlowdata.kernels import rbf_gamma, rbf_gram
from qlowdata.models import (SklearnFamily, gbdt_configs, logreg_configs, mlp_n_params, mlp_width, model_configs,
                             train_mlp, vqc_n_params)
from qlowdata.tuning import RunContext, tune_and_fit


@pytest.mark.parametrize("d,h", [(4, 8), (8, 10)])
def test_mlp_parameter_count_matches_vqc_l4(d, h):
    assert mlp_width(d) == h
    P, T = mlp_n_params(d, h), vqc_n_params(d, 4)
    assert abs(P - T) <= (d + 2) / 2          # closest achievable with one tanh hidden layer
    import torch
    from qlowdata.models import mlp_init
    assert sum(p.numel() for p in mlp_init(d, h, 0)) == P
    print(f"d={d}: MLP width {h} -> {P} params vs VQC L=4 {T}")


def test_gbdt_grid_has_required_leaf_sizes(cfg):
    confs = gbdt_configs(cfg)
    assert len(confs) == 12
    assert {1, 2, 5} <= {c["min_samples_leaf"] for c in confs}
    assert confs == gbdt_configs(cfg)            # sampled once, fixed seed


def _ctx(cfg, dataset, d, N, seed=0):
    data = load_dataset(cfg, dataset, d)
    idx = training_indices(class_permutations(cfg, dataset, d, seed, data["y_pool"]), N)
    return RunContext(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=data["X_pool"][idx],
                      y_train=data["y_pool"][idx], X_test=data["X_test"], y_test=data["y_test"], train_idx=idx)


@pytest.mark.parametrize("dataset", ["hidden_manifold", "two_curves", "adhoc_zz", "magic"])
def test_gbdt_not_constant_at_N8(cfg, prepared, dataset):
    for seed in range(3):
        ctx = _ctx(cfg, dataset, 4, 8, seed)
        fam = SklearnFamily("GBDT")
        confs = gbdt_configs(cfg)
        small_leaf = [i for i, c in enumerate(confs) if c["min_samples_leaf"] <= 2]
        for i in small_leaf:
            fit = fam.refit(ctx, confs[i], i)
            assert np.ptp(fit.test_scores) > 0, f"constant GBDT for config {confs[i]}"
        res = tune_and_fit(ctx, "GBDT")
        # the tuned model is constant only if no non-constant config beats chance in CV (OOF AUC of a constant = 0.5)
        if np.ptp(res["details"]["train_scores"]) == 0:
            cv = np.asarray(res["details"]["cv_auc_per_config"])
            assert np.all(cv[small_leaf] <= 0.5)
            print(f"  {dataset} seed {seed}: every leaf<=2 config has OOF AUC <= 0.5 -> tuning keeps a constant GBDT")
        # sklearn's default (min_samples_leaf=20) is constant here -- the reason for the grid requirement
        from sklearn.ensemble import HistGradientBoostingClassifier
        dflt = HistGradientBoostingClassifier(early_stopping=False).fit(ctx.X_train, ctx.y_train)
        assert np.ptp(dflt.decision_function(ctx.X_test)) == 0


def test_rbf_gamma_is_sklearn_scale_and_precomputed_matches(cfg, prepared):
    ctx = _ctx(cfg, "two_curves", 4, 64)
    g = rbf_gamma(1.0, ctx.X_train)
    assert np.isclose(g, 1.0 / (4 * ctx.X_train.var()))
    a = SVC(kernel="rbf", gamma="scale", C=1.0).fit(ctx.X_train, ctx.y_train).decision_function(ctx.X_test[:200])
    clf = SVC(kernel="precomputed", C=1.0).fit(rbf_gram(ctx.X_train, None, g), ctx.y_train)
    b = clf.decision_function(rbf_gram(ctx.X_test[:200], ctx.X_train, g))
    np.testing.assert_allclose(a, b, atol=1e-8)


def test_logreg_grid():
    from qlowdata.utils import load_config
    c = [x["C"] for x in logreg_configs(load_config("configs/tier1.yaml"))]
    np.testing.assert_allclose(c, np.logspace(-3, 3, 12))


def test_mlp_training_loop_reduces_loss(cfg, prepared):
    ctx = _ctx(cfg, "hidden_manifold", 8, 64)
    params, curve, final = train_mlp(ctx.X_train, ctx.y_train, 8, mlp_width(8), 0.03, 0.0, 0, 300)
    assert len(curve) == 300 and final < curve[0]


@pytest.mark.parametrize("model", ["RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"])
def test_classical_models_run_end_to_end(cfg, prepared, model):
    res = tune_and_fit(_ctx(cfg, "hidden_manifold", 4, 32), model)
    r = res["row"]
    assert 0 <= r["test_auc"] <= 1 and np.isfinite(r["n_params"]) and r["n_configs_evaluated"] == 12
