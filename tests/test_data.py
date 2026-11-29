"""Stage 1: datasets, preprocessing, nested balanced subsets."""
import numpy as np
import pytest

from qlowdata.data import (adhoc_m, build_dataset, class_permutations, load_dataset, load_magic_raw, parity_diagonal,
                           random_labels, training_indices)
from qlowdata.utils import PROJECT_ROOT, sha256_file

DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]
MAGIC_SHA = "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a"


def test_magic_raw_shape_and_counts():
    path = PROJECT_ROOT / "data" / "raw" / "magic" / "magic04.data"
    assert sha256_file(path) == MAGIC_SHA
    X, y = load_magic_raw(path)
    assert X.shape == (19020, 10)          # 10 Hillas features + label column = 19,020 x 11
    assert (y == 1).sum() == 12332 and (y == -1).sum() == 6688


@pytest.mark.parametrize("dataset", DATASETS)
@pytest.mark.parametrize("d", [4, 8])
def test_pool_and_test_sizes_and_balance(cfg, prepared, dataset, d):
    data = load_dataset(cfg, dataset, d)
    assert data["X_pool"].shape[1] == d and data["X_test"].shape[1] == d
    if dataset == "magic":
        assert len(data["y_test"]) == 5000 and len(data["y_pool"]) == 14020
        # stratified: test class fraction equals the full-data fraction to within one event
        assert abs((data["y_test"] == 1).sum() - 5000 * 12332 / 19020) <= 1
        assert len(np.intersect1d(data["pool_indices"], data["test_indices"])) == 0
        assert len(np.union1d(data["pool_indices"], data["test_indices"])) == 19020
    else:
        for y in (data["y_pool"], data["y_test"]):
            assert len(y) == 2000 and (y == 1).sum() == 1000 and (y == -1).sum() == 1000


@pytest.mark.parametrize("dataset", ["hidden_manifold", "two_curves", "adhoc_zz"])
@pytest.mark.parametrize("d", [4, 8])
def test_no_train_test_overlap_synthetic(cfg, prepared, dataset, d):
    data = load_dataset(cfg, dataset, d)
    pool = {r.tobytes() for r in data["X_pool_raw"]}
    assert not any(r.tobytes() in pool for r in data["X_test_raw"])


@pytest.mark.parametrize("dataset", DATASETS)
def test_preprocessing_range_and_pool_only_fit(cfg, prepared, dataset):
    data = load_dataset(cfg, dataset, 4)
    for X in (data["X_pool"], data["X_test"]):
        assert X.min() >= 0.0 and X.max() <= np.pi + 1e-12
    if dataset == "adhoc_zz":
        np.testing.assert_allclose(data["X_pool"], data["X_pool_raw"] / 2)
        np.testing.assert_allclose(data["X_test"], data["X_test_raw"] / 2)
        return
    st = data["meta"]["preprocessor"]
    # the pool's 1st-99th percentiles map onto [0, pi]: about 1% clipped at each end per feature
    frac_lo = (data["X_pool"] == 0.0).mean(axis=0)
    frac_hi = (data["X_pool"] == np.pi).mean(axis=0)
    assert np.all(np.abs(frac_lo - 0.01) < 0.005) and np.all(np.abs(frac_hi - 0.01) < 0.005)
    # the stored parameters are the pool's (refitting on the pool reproduces them exactly)
    from qlowdata.preprocess import Preprocessor
    pre = Preprocessor(dataset, 4).fit(data["X_pool_raw"])
    np.testing.assert_allclose(pre.state()["lo"], st["lo"])
    np.testing.assert_allclose(pre.transform(data["X_test_raw"]), data["X_test"])


@pytest.mark.parametrize("dataset", DATASETS)
def test_nested_balanced_subsets(cfg, prepared, dataset):
    data = load_dataset(cfg, dataset, 4)
    y = data["y_pool"]
    Ns = cfg["grid"]["N"]
    for seed in range(3):
        perms = class_permutations(cfg, dataset, 4, seed, y)
        prev = None
        for N in Ns:
            idx = training_indices(perms, N)
            assert len(np.unique(idx)) == N
            assert (y[idx] == 1).sum() == N // 2 and (y[idx] == -1).sum() == N // 2
            if prev is not None:
                assert set(prev) <= set(idx)                      # nested across N
            prev = idx
        again = training_indices(class_permutations(cfg, dataset, 4, seed, y), 64)
        np.testing.assert_array_equal(again, training_indices(perms, 64))   # seed reproducible
    a = training_indices(class_permutations(cfg, dataset, 4, 0, y), 64)
    b = training_indices(class_permutations(cfg, dataset, 4, 1, y), 64)
    assert not np.array_equal(np.sort(a), np.sort(b))                       # seeds differ


@pytest.mark.parametrize("dataset", ["hidden_manifold", "two_curves", "adhoc_zz", "magic"])
def test_generator_seed_reproducibility(cfg, prepared, dataset):
    saved = load_dataset(cfg, dataset, 4)
    rebuilt = build_dataset(cfg, dataset, 4)["arrays"]
    for k in ("X_pool", "y_pool", "X_test", "y_test"):
        np.testing.assert_array_equal(rebuilt[k], saved[k])


@pytest.mark.parametrize("d", [4, 8])
def test_adhoc_margin_labels_and_delta(cfg, prepared, d):
    data = load_dataset(cfg, "adhoc_zz", d)
    meta = data["meta"]
    delta = meta["delta"]
    assert delta > 0
    V = data["adhoc_V"]
    O = V.conj().T @ (parity_diagonal(d)[:, None] * V)
    for Xr, y in ((data["X_pool_raw"], data["y_pool"]), (data["X_test_raw"], data["y_test"])):
        m = adhoc_m(Xr, O, reps=cfg["datasets"]["adhoc_zz"]["zz_reps"])
        assert np.all(np.abs(m) > delta)
        np.testing.assert_array_equal(np.sign(m).astype(int), y)
        assert (y == 1).sum() == (y == -1).sum()
    # Haar V is unitary
    np.testing.assert_allclose(V.conj().T @ V, np.eye(2 ** d), atol=1e-10)
    print(f"Ad-hoc d={d}: Delta = {delta:.4f}, acceptance = {meta['acceptance_rate']:.3f}, "
          f"P(m>0 | kept) = {meta['positive_fraction_among_kept']:.3f}")


@pytest.mark.parametrize("N", [16, 64])
def test_random_labels_decorrelated_balanced_model_independent(cfg, prepared, N):
    data = load_dataset(cfg, "hidden_manifold", 4)
    seen = set()
    for seed in range(25):
        idx = training_indices(class_permutations(cfg, "hidden_manifold", 4, seed, data["y_pool"]), N)
        y = data["y_pool"][idx]
        r1 = random_labels(cfg, "hidden_manifold", 4, seed, N, y)
        np.testing.assert_array_equal(r1, random_labels(cfg, "hidden_manifold", 4, seed, N, y))  # deterministic
        assert (r1 == 1).sum() == N // 2                         # balanced
        assert np.mean(r1 == y) == 0.5                           # exactly uncorrelated with the truth
        for c in (1, -1):                                        # half of each true class gets each label
            assert (r1[y == c] == 1).sum() == N // 4
        seen.add(r1.tobytes())
    assert len(seen) == 25                                       # different per seed
