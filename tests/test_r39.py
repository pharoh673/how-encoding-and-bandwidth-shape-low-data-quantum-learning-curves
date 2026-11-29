"""Pre-launch tests of the registered follow-ups R2-R6 (DECISIONS.md #39). scripts/run_r39.ps1 runs them (with the
rest of the suite) and stops before any experiment if one fails."""
import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pennylane as qml
import pytest
import torch

from qlowdata.embeddings import EMBEDDINGS, statevectors
from qlowdata.kernels import fidelity_gram
from qlowdata.models import (DTYPE, VQC_KIND, KernelFamily, VQCFamily, family, finite_shot_gram, model_configs,
                             train_vqc_stack, vqc_forward, vqc_init, vqc_layers, vqc_qnode)
from qlowdata.utils import ALL_MODELS, MODEL_ID, MODELS, PROJECT_ROOT, load_config

R39 = PROJECT_ROOT / "configs" / "r39"
GAMMAS = [0.25, 0.5, 1.0, 2.0]


# ----------------------------------------------------------------------------- model registry
def test_new_models_are_appended_and_tier1_ids_unchanged():
    tier1 = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "VQC-L1", "VQC-L4",
             "RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg"]
    assert MODELS == tier1
    assert [MODEL_ID[m] for m in tier1] == list(range(11))
    assert MODEL_ID["VQC-ZZ-L4"] == 11 and MODEL_ID["VQC-L1-AllZ"] == 12 and len(ALL_MODELS) == 13
    assert [vqc_layers(m) for m in ("VQC-L1", "VQC-L4", "VQC-ZZ-L4", "VQC-L1-AllZ")] == [1, 4, 4, 1]
    assert VQC_KIND["VQC-L1"] == VQC_KIND["VQC-L4"] == "reupload_z0"


def _gate_by_gate_qnode(d, L):
    """Reference: the ZZ feature map applied gate by gate (EMBEDDINGS['zz'], 2 repetitions), then the trainable
    layers. Returns (state after the feature map, <Z_0> after the whole circuit)."""
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def state(u):
        EMBEDDINGS["zz"](u, wires=range(d), reps=2)
        return qml.state()

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def full(u, theta):
        EMBEDDINGS["zz"](u, wires=range(d), reps=2)
        for layer in range(L):
            for i in range(d):
                qml.Rot(theta[..., layer, i, 0], theta[..., layer, i, 1], theta[..., layer, i, 2], wires=i)
            for i in range(d):
                qml.CNOT(wires=[i, (i + 1) % d])
        return qml.expval(qml.PauliZ(0))

    return state, full


# ----------------------------------------------------------------------------- R2 registered test 1
@pytest.mark.parametrize("d", [4, 8])
def test_vqc_zz_state_after_feature_map_matches_statevectors(d, rng):
    """The state after VQC-ZZ's feature map equals statevectors('zz', x, gamma) to 1e-12, and the VQC-ZZ circuit
    (prepared state) equals the gate-by-gate circuit (feature map + layers) to 1e-12."""
    X = rng.uniform(0, np.pi, (12, d))
    state_q, full_q = _gate_by_gate_qnode(d, 4)
    theta, a, b = vqc_init(d, 4, 7)
    for g in GAMMAS:
        S = statevectors("zz", X, gamma=g)
        ref = state_q(torch.as_tensor(g * X, dtype=DTYPE)).detach().numpy()
        assert np.max(np.abs(ref - S)) <= 1e-12
        f_vqc = vqc_forward(d, 4, torch.as_tensor(S), theta, a, b, g, kind="zz_z0").detach().numpy()
        f_ref = full_q(torch.as_tensor(g * X, dtype=DTYPE), theta).detach().numpy()
        assert np.max(np.abs(f_vqc - f_ref)) <= 1e-12


@pytest.mark.parametrize("dataset,d", [("hidden_manifold", 4), ("adhoc_zz", 8)])
def test_vqc_zz_training_inputs_are_the_qsvm_zz_states(cfg, prepared, dataset, d):
    """What VQC-ZZ trains on (the statevector cache read through RunContext) equals statevectors('zz', x, gamma)
    of its own training and test points to 1e-12 -- the same arrays QSVM-ZZ builds its Gram from."""
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from qlowdata.kernels import StateCache
    from qlowdata.tuning import RunContext
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    idx = training_indices(class_permutations(cfg, dataset, d, 0, data["y_pool"]), 16)
    ctx = RunContext(cfg=cfg, dataset=dataset, d=d, seed=0, N=16, X_train=data["X_pool"][idx],
                     y_train=data["y_pool"][idx], X_test=data["X_test"][:20], y_test=data["y_test"][:20],
                     train_idx=idx, state_getter=lambda k, g, s: cache.get(data, dataset, d, k, g, s, fp, build=True))
    fam = VQCFamily("VQC-ZZ-L4")
    for g in GAMMAS:
        S_tr = fam._inputs(ctx, {"gamma": g}, "train")
        assert np.max(np.abs(S_tr - statevectors("zz", ctx.X_train, gamma=g))) <= 1e-12
        S_te = fam._inputs(ctx, {"gamma": g}, "test")[:20]
        assert np.max(np.abs(S_te - statevectors("zz", ctx.X_test, gamma=g))) <= 1e-12
        # and QSVM-ZZ's Gram from the same states
        K = KernelFamily("QSVM-ZZ")._train_gram(ctx, g)
        assert np.max(np.abs(K - fidelity_gram(S_tr))) <= 1e-12


# ----------------------------------------------------------------------------- dependence tests
def _vqc_out(model, d, X, gamma, seed=11):
    L = vqc_layers(model)
    theta, a, b = vqc_init(d, L, seed)
    kind = VQC_KIND[model]
    inp = torch.as_tensor(statevectors("zz", X, gamma=gamma)) if kind == "zz_z0" else torch.as_tensor(X, dtype=DTYPE)
    return vqc_forward(d, L, inp, theta, a, b, gamma, kind).detach().numpy()


def _sensitivity(model, d, rng, gamma=1.0, step=0.3, n=8):
    X = rng.uniform(0.2, np.pi - 0.5, (n, d))
    f0 = _vqc_out(model, d, X, gamma)
    out = []
    for i in range(d):
        Xp = X.copy()
        Xp[:, i] += step
        out.append(float(np.max(np.abs(_vqc_out(model, d, Xp, gamma) - f0))))
    return out


@pytest.mark.parametrize("d", [4, 8])
def test_vqc_zz_output_depends_on_every_feature(d, rng):
    """R2 registered test 2 (the opposite of the VQC-L1 light-cone test): changing any single x_i changes the
    VQC-ZZ output."""
    sens = _sensitivity("VQC-ZZ-L4", d, rng)
    assert min(sens) > 1e-4, sens


@pytest.mark.parametrize("d", [4, 8])
def test_vqc_l1_allz_output_depends_on_every_feature(d, rng):
    """R6 test: with the readout (1/d) sum_i <Z_i>, VQC-L1 sees every feature; the Tier 1 VQC-L1 (<Z_0>) does not
    see x_0 (control: the test detects a blind spot)."""
    sens = _sensitivity("VQC-L1-AllZ", d, rng)
    assert min(sens) > 1e-4, sens
    ctrl = _sensitivity("VQC-L1", d, rng)
    assert ctrl[0] < 1e-12 and min(ctrl[1:]) > 1e-4, ctrl


def test_vqc_l1_allz_readout_is_mean_of_z(rng):
    d, L = 4, 1
    X = torch.as_tensor(rng.uniform(0, np.pi, (5, d)), dtype=DTYPE)
    theta, a, b = vqc_init(d, L, 3)
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev, interface="torch")
    def zs(x):
        for i in range(d):
            qml.RY(x[..., i], wires=i)
        for i in range(d):
            qml.Rot(theta[0, i, 0], theta[0, i, 1], theta[0, i, 2], wires=i)
        for i in range(d):
            qml.CNOT(wires=[i, (i + 1) % d])
        return [qml.expval(qml.PauliZ(i)) for i in range(d)]

    ref = torch.stack(list(zs(X))).mean(0).detach().numpy()
    got = vqc_forward(d, L, X, theta, a, b, 1.0, kind="reupload_allz").detach().numpy()
    np.testing.assert_allclose(got, ref, atol=1e-12)
    # the Tier 1 path is untouched: default kind is the original <Z_0> circuit
    np.testing.assert_allclose(vqc_forward(d, L, X, theta, a, b, 1.0).detach().numpy(),
                               vqc_qnode(d, L)(X, theta, 1.0).detach().numpy(), atol=0)


@pytest.mark.parametrize("kind", ["zz_z0", "reupload_allz"])
def test_new_vqc_stacked_training_equals_separate_training(kind, rng):
    """Fit stacking (per-row parameters with StatePrep broadcasting) gives each fit its own Adam trajectory."""
    d, L = 4, (4 if kind == "zz_z0" else 1)
    jobs = []
    for n, g, lr, s in [(10, 0.5, 0.01, 1), (14, 2.0, 0.1, 2), (9, 1.0, 0.03, 3)]:
        X = rng.uniform(0, np.pi, (n, d))
        jobs.append({"X": statevectors("zz", X, gamma=g) if kind == "zz_z0" else X, "y": rng.choice([-1, 1], n),
                     "gamma": g, "lr": lr, "seed": s})
    stacked = train_vqc_stack(d, L, jobs, steps=10, max_amplitudes=1 << 30, kind=kind)
    alone = [train_vqc_stack(d, L, [j], steps=10, kind=kind)[0] for j in jobs]
    for s_, a_ in zip(stacked, alone):
        np.testing.assert_allclose(s_["theta"].numpy(), a_["theta"].numpy(), atol=1e-10)
        np.testing.assert_allclose(s_["curve"], a_["curve"], atol=1e-10)


def test_vqc_zz_rejects_unnormalised_states(rng):
    S = statevectors("zz", rng.uniform(0, np.pi, (4, 4)), gamma=1.0) * 1.01
    with pytest.raises(ValueError):
        train_vqc_stack(4, 4, [{"X": S, "y": np.array([1, -1, 1, -1]), "gamma": 1.0, "lr": 0.01, "seed": 0}], 1,
                        kind="zz_z0")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_vqc_zz_on_gpu_matches_cpu(rng, monkeypatch):
    """The GPU process runs VQC-ZZ through StatePrep on CUDA: same training trajectory as on the CPU."""
    d = 8
    X = rng.uniform(0, np.pi, (12, d))
    job = {"X": statevectors("zz", X, gamma=0.5), "y": np.array([1, -1] * 6), "gamma": 0.5, "lr": 0.03, "seed": 4}
    monkeypatch.setenv("QLOWDATA_VQC_DEVICE", "cpu")
    cpu = train_vqc_stack(d, 4, [job, dict(job, seed=5)], steps=5, kind="zz_z0")
    monkeypatch.setenv("QLOWDATA_VQC_DEVICE", "cuda")
    gpu = train_vqc_stack(d, 4, [job, dict(job, seed=5)], steps=5, kind="zz_z0")
    for c_, g_ in zip(cpu, gpu):
        np.testing.assert_allclose(g_["theta"].numpy(), c_["theta"].numpy(), atol=1e-9)
        np.testing.assert_allclose(g_["curve"], c_["curve"], atol=1e-9)


# ----------------------------------------------------------------------------- R3 finite shots
def test_finite_shot_gram_properties(rng):
    S = statevectors("angle", rng.uniform(0, np.pi, (40, 4)), gamma=1.0)
    K = fidelity_gram(S)
    Kt = fidelity_gram(S[:10], S)
    for shots in (100, 1000, 10000):
        Kh = finite_shot_gram(K, shots, np.random.default_rng(1), True)
        assert np.allclose(Kh, Kh.T, atol=0)
        assert np.linalg.eigvalsh(Kh).min() > -1e-10
        raw = finite_shot_gram(K, shots, np.random.default_rng(1), False)       # unprojected draws, for the scale
        z = (raw - K) / np.sqrt(np.maximum(K * (1 - K), 1e-12) / shots)
        assert np.mean(np.abs(z[K < 0.99]) < 4) > 0.99
        Kh2 = finite_shot_gram(K, shots, np.random.default_rng(1), True)
        assert np.array_equal(Kh, Kh2)
        Kth = finite_shot_gram(Kt, shots, np.random.default_rng(2), False)
        assert Kth.shape == Kt.shape and np.all((Kth >= 0) & (Kth <= 1))
    # many shots: the estimate converges to the exact (PSD, unit-diagonal) Gram
    Kbig = finite_shot_gram(K, 10 ** 12, np.random.default_rng(3), True)
    assert np.max(np.abs(Kbig - K)) < 1e-5


def _ctx(cfg, dataset, d, N, seed=0):
    from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from qlowdata.kernels import StateCache
    from qlowdata.tuning import RunContext
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    idx = training_indices(class_permutations(cfg, dataset, d, seed, data["y_pool"]), N)
    return RunContext(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=data["X_pool"][idx],
                      y_train=data["y_pool"][idx], X_test=data["X_test"][:50], y_test=data["y_test"][:50],
                      train_idx=idx, state_getter=lambda k, g, s: cache.get(data, dataset, d, k, g, s, fp, build=True))


def test_finite_shot_kernels_in_the_pipeline(cfg, prepared):
    """R3: QSVM and QKRR with the same embedding see the same estimated Gram; refit reuses the tuning Gram; the
    test Gram is drawn separately; without finite_shots the exact path is unchanged."""
    c3 = load_config("configs/r39/r3_s1000.yaml")
    ctx = _ctx(c3, "two_curves", 4, 32)
    ctx_exact = _ctx(cfg, "two_curves", 4, 32)
    for kind_models in (("QSVM-ZZ", "QKRR-ZZ"), ("QSVM-Angle", "QKRR-Angle")):
        a, b = (KernelFamily(m) for m in kind_models)
        Ka, Kb = a._train_gram(ctx, 0.5), b._train_gram(ctx, 0.5)
        assert np.array_equal(Ka, Kb) and np.array_equal(Ka, a._train_gram(ctx, 0.5))
        Kex = KernelFamily(kind_models[0])._train_gram(ctx_exact, 0.5)
        assert not np.array_equal(Ka, Kex) and np.max(np.abs(Ka - Kex)) < 0.2
        Kt = a._test_gram(ctx, 0.5)
        Kt_ex = KernelFamily(kind_models[0])._test_gram(ctx_exact, 0.5)
        assert Kt.shape == Kt_ex.shape and np.max(np.abs(Kt - Kt_ex)) < 0.2
    # another seed or N gives another draw
    ctx2 = _ctx(c3, "two_curves", 4, 32, seed=1)
    assert not np.array_equal(KernelFamily("QSVM-ZZ")._train_gram(ctx2, 0.5)[:5, :5],
                              KernelFamily("QSVM-ZZ")._train_gram(ctx, 0.5)[:5, :5])
    # shot counts are fixed by the three configs
    assert [load_config(f"configs/r39/r3_s{s}.yaml")["finite_shots"] for s in (100, 1000, 10000)] == [100, 1000, 10000]


# ----------------------------------------------------------------------------- R4 width-matched grid
def test_width_matched_grid_configs(cfg, prepared):
    c4 = load_config("configs/r39/r4.yaml")
    wm = c4["tuning"]["width_matched"]
    assert wm["targets"] == [0.9, 0.6, 0.3, 0.1] and wm["n_points"] == 500
    assert wm["C"] == [1.0, 10.0, 100.0] and wm["alpha"] == [0.0001, 0.01, 1.0]
    for ds in ("hidden_manifold", "two_curves", "adhoc_zz", "magic"):
        for d in (4, 8):
            bw = wm["bandwidths"][ds][d]
            for fam in ("zz", "angle", "rbf"):
                assert len(bw[fam]) == 4 and all(np.diff(bw[fam]) > 0), (ds, d, fam)
            for m in ("QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"):
                c = model_configs(c4, m, ds, d)
                assert len(c) == 12
    # the RBF bandwidth is absolute
    ctx = _ctx(c4, "two_curves", 4, 32)
    conf = model_configs(c4, "RBF-SVM", "two_curves", 4)[0]
    fam = KernelFamily("RBF-SVM")
    kp = fam.kparam(conf)
    assert kp == ("abs", conf["rbf_gamma"]) and fam._gamma_rbf(ctx, kp) == conf["rbf_gamma"]
    # and the Tier 1 parametrisation is unchanged
    assert KernelFamily("RBF-SVM").kparam({"rbf_c": 0.3, "C": 1.0}) == 0.3


def test_width_matched_bandwidths_reproduce_targets_on_one_panel(cfg, prepared):
    from qlowdata.r39 import R4_TARGETS, median_offdiag, r4_sample
    c4 = load_config("configs/r39/r4.yaml")
    X = r4_sample(cfg, "two_curves", 4)
    for fam in ("zz", "angle", "rbf"):
        for t, v in zip(R4_TARGETS, c4["tuning"]["width_matched"]["bandwidths"]["two_curves"][4][fam]):
            assert abs(median_offdiag(X, fam, v) - t) < 0.002


# ----------------------------------------------------------------------------- configs and grids
EXPECTED_UNITS = {"r2.yaml": 4 * 8 * 25 + 7 * 25, "r3_s100.yaml": 4 * 8 * 8 * 25, "r3_s1000.yaml": 4 * 8 * 8 * 25,
                  "r3_s10000.yaml": 4 * 8 * 8 * 25, "r4.yaml": 6 * 8 * 8 * 25, "r5_k1.yaml": 9 * 4 * 8 * 25,
                  "r5_k2.yaml": 9 * 4 * 8 * 25, "r6.yaml": 8 * 25}


def test_r39_configs_grids_and_paths():
    from qlowdata.run import all_units, grid_from_cfg, gpu_reserved
    from qlowdata.utils import config_hash
    hashes = set()
    for fname, n in EXPECTED_UNITS.items():
        c = load_config(f"configs/r39/{fname}")
        assert c["experiment"].startswith("r39_") and c["paths"]["results"].startswith("results/r39/")
        assert c["grid"]["random_label_N"] == [] and c["grid"]["seeds"] == 25
        assert c["tuning"]["n_configs"] == 12 and c["training"]["steps"] == 300
        assert len(all_units(grid_from_cfg(c, False))) == n, fname
        hashes.add(config_hash(c))
        if fname.startswith("r5"):
            for key in ("processed", "cache", "checksums"):
                assert c["paths"][key].startswith("data/r39/r5_k"), key
        else:
            assert c["paths"]["processed"] == "data/processed"
        for m in c["grid"]["models"]:
            assert len(model_configs(c, m, c["grid"]["datasets"][0], c["grid"]["d"][0])) == 12
    assert len(hashes) == len(EXPECTED_UNITS)
    r2 = load_config("configs/r39/r2.yaml")
    g = grid_from_cfg(r2, False)
    units = all_units(g)
    assert max(u[4] for u in units if u[1] == 8) == 512 and {u[0] for u in units if u[1] == 8} == {"adhoc_zz"}
    assert sum(gpu_reserved(u, g) for u in units) == 50
    cap = grid_from_cfg(r2, False, [{"models": ["VQC-ZZ-L4"], "d": [8], "max_N": 256}])
    assert len(all_units(cap)) == 975 - 25
    # R5 generator seeds = Tier 1 seed + 1000 k
    t1 = load_config("configs/tier1.yaml")
    for k in (1, 2):
        c = load_config(f"configs/r39/r5_k{k}.yaml")
        for name in ("hidden_manifold", "two_curves"):
            for d in (4, 8):
                assert c["datasets"][name]["generator_seed"][d] == t1["datasets"][name]["generator_seed"][d] + 1000 * k


def test_r39_results_never_go_to_tier1_folders(tmp_path):
    from qlowdata.run import results_root
    c = load_config("configs/r39/r6.yaml")
    bad = dict(c, paths=dict(c["paths"], results="results/tier1_copy"))
    with pytest.raises(SystemExit):
        results_root(bad, False)


@pytest.mark.parametrize("k", [1, 2])
def test_r5_instances_are_new_balanced_data(cfg, prepared, k):
    from qlowdata.data import load_dataset, load_dataset_meta
    c = load_config(f"configs/r39/r5_k{k}.yaml")
    for name in ("hidden_manifold", "two_curves"):
        for d in (4, 8):
            meta = load_dataset_meta(c, name, d)
            assert meta["generator_seed"] == cfg["datasets"][name]["generator_seed"][d] + 1000 * k
            new, old = load_dataset(c, name, d), load_dataset(cfg, name, d)
            assert new["X_pool"].shape == old["X_pool"].shape and new["X_test"].shape == old["X_test"].shape
            assert (new["y_pool"] == 1).sum() == (new["y_pool"] == -1).sum()
            assert (new["y_test"] == 1).sum() == (new["y_test"] == -1).sum()
            assert not np.allclose(new["X_pool"], old["X_pool"])


# ----------------------------------------------------------------------------- operational stop rules
class _Stopped(Exception):
    pass


def _rules(tmp_path, monkeypatch, **kw):
    from qlowdata import guard
    root = tmp_path / "root"
    (root / "claims").mkdir(parents=True)
    (root / "runs.parquet").mkdir()
    ref = tmp_path / "ref.json"
    ref.write_text(json.dumps({"pilot": {"VQC-ZZ-L4|8|512|gpu": 700.0},
                               "tier1": {"VQC-L4|8|256": 3856.0, "VQC-L4|8|512": 717.0, "QSVM-ZZ|4|64": 0.1}}))
    r = guard.StopRules(root, kw.pop("role", "cpu"), lambda m: None, ref_path=ref, stop_file=tmp_path / "STOP", **kw)

    def fake_stop(code, reason):
        raise _Stopped(code)
    monkeypatch.setattr(r, "stop", fake_stop)
    return r, root


def test_stop_rule_failures(tmp_path, monkeypatch):
    r, _ = _rules(tmp_path, monkeypatch)
    for _ in range(19):
        r.record({"unit": None, "test_auc": 0.8})
    r.record({"unit": None, "error": "boom"})          # 1 of 20 = 5 %: not more than 5 %
    with pytest.raises(_Stopped) as e:
        r.record({"unit": None, "test_auc": float("nan")})   # 2 of 21 > 5 %
    assert e.value.args[0] == 4
    r2, _ = _rules(tmp_path / "b", monkeypatch)
    for _ in range(5):
        r2.record({"unit": None, "error": "boom"})       # fewer than 20 finished: not evaluated yet
    r2.record({"skipped": "done"})


def test_stop_rule_run_time_and_stop_file(tmp_path, monkeypatch):
    r, root = _rules(tmp_path, monkeypatch, role="gpu")
    assert r.threshold("VQC-ZZ-L4", 8, 512) == 2100.0                       # pilot cell, 3 x 700 s
    rc, _ = _rules(tmp_path / "c", monkeypatch, role="cpu")
    assert rc.threshold("VQC-ZZ-L4", 8, 512) == 3 * 2 * 3856.0               # no CPU pilot: 2 x Tier 1 at N/2
    assert rc.threshold("QSVM-ZZ", 4, 64) == 600.0                            # floor
    assert rc.threshold("LogReg", 4, 64) == 12 * 3600.0                      # no reference: hard limit
    old = (dt.datetime.now() - dt.timedelta(seconds=2200)).isoformat(timespec="seconds")
    (root / "claims" / "adhoc_zz__d8__VQC-ZZ-L4__N512__s3.claim").write_text(f"gpu pid=1 {old}")
    with pytest.raises(_Stopped) as e:
        r.check()
    assert e.value.args[0] == 5
    (root / "claims" / "adhoc_zz__d8__VQC-ZZ-L4__N512__s3.claim").unlink()
    young = dt.datetime.now().isoformat(timespec="seconds")
    (root / "claims" / "adhoc_zz__d8__VQC-ZZ-L4__N512__s4.claim").write_text(f"gpu pid=1 {young}")
    r.check()                                                                 # running, within the limit
    (tmp_path / "STOP").write_text("")
    with pytest.raises(_Stopped) as e:
        r.check()
    assert e.value.args[0] == 6


def test_projection_simulation():
    from qlowdata.r39 import simulate_hybrid
    u = [("a", 4, s, "VQC-ZZ-L4", 8) for s in range(4)]
    t = {(4, 8): 10.0}
    assert simulate_hybrid(u, [], t, t, 2) == 20.0
    assert simulate_hybrid(u, list(reversed(u)), t, t, 1) == 20.0
    assert simulate_hybrid(u, [], t, t, 2, cpu_start_s=5.0) == 25.0


def test_failed_unit_claim_is_not_counted_as_running(tmp_path, monkeypatch):
    """A unit that raised keeps its claim (no retry in this session) but is marked failed, so the run-time
    watchdog does not mistake it for a unit that is still running."""
    from qlowdata.run import _safe_unit
    c = load_config("configs/r39/r6.yaml")
    root = tmp_path / "root"
    (root / "runs.parquet").mkdir(parents=True)
    res = _safe_unit(c, "no_such_dataset", 4, 0, "VQC-L1-AllZ", 8, [], str(root), False, role="cpu")
    assert "error" in res
    claim = root / "claims" / "no_such_dataset__d4__VQC-L1-AllZ__N8__s0.claim"
    assert claim.read_text().startswith("failed cpu ")
    r, _ = _rules(tmp_path / "g", monkeypatch)
    r.root = root
    old = (dt.datetime.now() - dt.timedelta(hours=20)).isoformat(timespec="seconds")
    claim.write_text(f"failed cpu pid=1 {old}")
    r.check()                                   # not counted as running
