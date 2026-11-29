"""Helpers of the exploratory follow-ups (DECISIONS.md #37)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from qlowdata.followup import check_fast_vqc, generator_seed, training_indices_any  # noqa: E402


def test_generator_seed_follows_tier1_pattern(cfg):
    for ds in ("hidden_manifold", "two_curves", "adhoc_zz"):
        for d, s in cfg["datasets"][ds]["generator_seed"].items():
            assert generator_seed(cfg, ds, int(d)) == int(s)


def test_training_indices_any_odd_and_nested():
    perms = {1: np.arange(0, 100), -1: np.arange(100, 200)}
    a, b = training_indices_any(perms, 27), training_indices_any(perms, 32)
    assert (np.isin(a, perms[1]).sum(), np.isin(a, perms[-1]).sum()) == (14, 13)
    assert set(a) <= set(b) and len(set(a)) == 27


def test_fast_vqc_equals_the_training_circuit():
    assert check_fast_vqc(ds=(2, 3, 4), Ls=(1, 2, 4)) < 1e-12


def test_vqc_L1_ignores_feature_0():
    """At L = 1 the CNOT ring maps <Z_0> to <Z_1 ... Z_{d-1}>: the output does not depend on x_0."""
    import torch
    from qlowdata.models import DTYPE, vqc_qnode
    g = torch.Generator().manual_seed(3)
    th = torch.rand((1, 4, 3), generator=g, dtype=DTYPE) * 2 * np.pi
    X = torch.rand((5, 4), generator=g, dtype=DTYPE) * np.pi
    X2 = X.clone()
    X2[:, 0] = torch.rand(5, generator=g, dtype=DTYPE) * np.pi
    assert float((vqc_qnode(4, 1)(X, th, 1.0) - vqc_qnode(4, 1)(X2, th, 1.0)).abs().max()) < 1e-14


def test_phase_features_shapes():
    from phase_features import phase_features
    X = np.random.default_rng(0).uniform(0, np.pi, (7, 4))
    assert phase_features(X, 2.0, "phases").shape == (7, 10)
    assert phase_features(X, 2.0, "trig_phases").shape == (7, 20)


def test_spectral_measures_of_identity_kernel():
    from spectral_diagnostics import spectral_measures
    N, lam = 64, 0.1
    y = np.repeat([1.0, -1.0], N // 2)
    m = spectral_measures(np.eye(N), y, lam, [1, 5])
    assert np.isclose(m["d_eff"], N / (1 + lam))
    assert np.isclose(m["kta_uncentred"], 1 / np.sqrt(N))
    assert np.isclose(m["sK_over_N"], 1 / (1 + lam))


def test_zz_small_gamma_is_a_metric_gaussian():
    from bandwidth_curves import fubini_study_metric
    from qlowdata.embeddings import statevectors
    from qlowdata.kernels import fidelity_gram
    d, g = 4, 2.0 ** -8
    G = fubini_study_metric(d, 2, 1e-5)
    X = np.random.default_rng(1).uniform(0, np.pi, (40, d))
    K = fidelity_gram(statevectors("zz", X, gamma=g, reps=2))
    D = X[:, None, :] - X[None, :, :]
    KG = np.exp(-g * g * np.einsum("abi,ij,abj->ab", D, G, D))
    iu = np.triu_indices(len(X), 1)
    assert np.linalg.norm(K[iu] - KG[iu]) / np.linalg.norm(1 - K[iu]) < 0.15


def test_metric_rbf_transform_reproduces_the_zz_metric():
    from anisotropy_check import metric_sqrt
    from bandwidth_curves import fubini_study_metric
    for d in (4, 8):
        G = fubini_study_metric(d, 2, 1e-5)
        a = float(np.diag(G).mean() - G[~np.eye(d, dtype=bool)].mean())
        S = metric_sqrt(d, G)
        assert np.allclose(a * S @ S, G, atol=1e-6 * np.abs(G).max())
