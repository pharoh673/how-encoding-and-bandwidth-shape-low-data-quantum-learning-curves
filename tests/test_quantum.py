"""Stage 2: embeddings, fidelity kernels, QSVM/QKRR, VQC."""
import numpy as np
import pytest
import torch
from scipy.linalg import expm
from sklearn.svm import SVC

from qlowdata.data import generate_adhoc, load_dataset
from qlowdata.embeddings import statevectors, statevectors_lightning
from qlowdata.kernels import angle_kernel_analytic, fidelity_gram, overlap_kernel
from qlowdata.models import DTYPE, train_vqc_stack, vqc_forward, vqc_init, vqc_n_params, vqc_predict
from qlowdata.preprocess import Preprocessor


def _z_on(d, i):
    Z = np.diag([1.0, -1.0])
    out = np.array([[1.0]])
    for w in range(d):            # PennyLane: wire 0 is the most significant qubit
        out = np.kron(out, Z if w == i else np.eye(2))
    return out


def test_zz_feature_map_matches_definition(rng):
    """|Phi(x)> = U_Phi(x) H U_Phi(x) H |0>, U_Phi = exp(i[sum x_i Z_i + sum_{i<j}(pi-x_i)(pi-x_j) Z_i Z_j])."""
    d = 3
    x = rng.uniform(0, 2 * np.pi, d)
    A = sum(x[i] * _z_on(d, i) for i in range(d))
    A = A + sum((np.pi - x[i]) * (np.pi - x[j]) * _z_on(d, i) @ _z_on(d, j) for i in range(d) for j in range(i + 1, d))
    U = expm(1j * A)
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    Hd = H
    for _ in range(d - 1):
        Hd = np.kron(Hd, H)
    psi0 = np.zeros(2 ** d)
    psi0[0] = 1
    ref = U @ Hd @ U @ Hd @ psi0
    got = statevectors("zz", x[None, :], gamma=1.0, reps=2)[0]
    np.testing.assert_allclose(got, ref, atol=1e-12)


@pytest.mark.parametrize("kind", ["zz", "angle"])
@pytest.mark.parametrize("dataset,d", [("hidden_manifold", 4), ("magic", 4), ("adhoc_zz", 8), ("two_curves", 8)])
@pytest.mark.parametrize("gamma", [0.25, 2.0])
def test_kernel_symmetric_psd_unit_diagonal(cfg, prepared, kind, dataset, d, gamma):
    X = load_dataset(cfg, dataset, d)["X_pool"][:60]
    K = fidelity_gram(statevectors(kind, X, gamma))
    np.testing.assert_allclose(K, K.T, atol=0)
    np.testing.assert_allclose(np.diag(K), 1.0, atol=1e-12)
    assert np.linalg.eigvalsh(K).min() >= -1e-8
    assert K.min() >= 0 and K.max() <= 1 + 1e-12


@pytest.mark.parametrize("kind", ["zz", "angle"])
def test_statevector_kernel_equals_overlap_circuit(cfg, prepared, kind):
    X = load_dataset(cfg, "hidden_manifold", 4)["X_pool"][:5]
    for gamma in (0.5, 2.0):
        K_sv = fidelity_gram(statevectors(kind, X, gamma))
        K_ov = overlap_kernel(kind, X, gamma)
        np.testing.assert_allclose(K_sv, K_ov, atol=1e-10)


def test_angle_kernel_equals_product_formula(cfg, prepared):
    data = load_dataset(cfg, "two_curves", 8)
    XA, XB = data["X_pool"][:40], data["X_test"][:30]
    for gamma in (0.25, 0.5, 1.0, 2.0):
        K = fidelity_gram(statevectors("angle", XB, gamma), statevectors("angle", XA, gamma))
        np.testing.assert_allclose(K, angle_kernel_analytic(XB, XA, gamma), atol=1e-12)


@pytest.mark.parametrize("kind", ["zz", "angle"])
@pytest.mark.parametrize("d", [4, 8])
def test_lightning_cross_check(cfg, prepared, kind, d):
    X = load_dataset(cfg, "magic", d)["X_pool"][:4]
    a = statevectors(kind, X, 1.0)
    b = statevectors_lightning(kind, X, 1.0)
    np.testing.assert_allclose(a, b, atol=1e-10)
    np.testing.assert_allclose(fidelity_gram(a), fidelity_gram(b), atol=1e-10)


def test_vqc_lightning_output_cross_check(rng):
    import pennylane as qml
    d, L = 4, 2
    X = rng.uniform(0, np.pi, (5, d))
    theta, a, b = vqc_init(d, L, 3)
    f_dq = vqc_forward(d, L, torch.as_tensor(X), theta, torch.tensor(1.0, dtype=DTYPE), torch.tensor(0.0, dtype=DTYPE), 0.7)
    dev = qml.device("lightning.qubit", wires=d)

    @qml.qnode(dev)
    def circ(x, th):
        for layer in range(L):
            for i in range(d):
                qml.RY(0.7 * x[i], wires=i)
            for i in range(d):
                qml.Rot(*th[layer, i], wires=i)
            for i in range(d):
                qml.CNOT(wires=[i, (i + 1) % d])
        return qml.expval(qml.PauliZ(0))

    th = theta.detach().numpy()
    ref = np.array([circ(X[i], th) for i in range(5)])
    np.testing.assert_allclose(f_dq.detach().numpy(), ref, atol=1e-10)


@pytest.mark.parametrize("broadcast_theta", [False, True])
def test_vqc_gradients_match_finite_differences(rng, broadcast_theta):
    d, L, n = 4, 2, 7
    X = torch.as_tensor(rng.uniform(0, np.pi, (n, d)), dtype=DTYPE)
    y = torch.as_tensor(rng.integers(0, 2, n).astype(float), dtype=DTYPE)
    theta, a, b = vqc_init(d, L, 11)
    a = torch.tensor(0.8, dtype=DTYPE, requires_grad=True)
    b = torch.tensor(-0.1, dtype=DTYPE, requires_grad=True)
    gamma = 0.9

    def loss(th, a_, b_):
        if broadcast_theta:
            logits = vqc_forward(d, L, X, th.unsqueeze(0).expand(n, *th.shape), a_.expand(n), b_.expand(n), gamma)
        else:
            logits = vqc_forward(d, L, X, th, a_, b_, gamma)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, y)

    l = loss(theta, a, b)
    l.backward()
    g_theta = theta.grad.detach().numpy().ravel()
    h = 1e-6
    th0 = theta.detach().clone()
    fd = []
    for k in range(th0.numel()):
        e = torch.zeros_like(th0).view(-1)
        e[k] = h
        e = e.view_as(th0)
        fd.append((loss(th0 + e, a.detach(), b.detach()) - loss(th0 - e, a.detach(), b.detach())).item() / (2 * h))
    np.testing.assert_allclose(g_theta, np.array(fd), rtol=1e-5, atol=1e-8)
    fa = (loss(th0, a.detach() + h, b.detach()) - loss(th0, a.detach() - h, b.detach())).item() / (2 * h)
    fb = (loss(th0, a.detach(), b.detach() + h) - loss(th0, a.detach(), b.detach() - h)).item() / (2 * h)
    np.testing.assert_allclose([a.grad.item(), b.grad.item()], [fa, fb], rtol=1e-5, atol=1e-8)


def test_vqc_stacked_training_equals_separate_training(rng):
    """Fit-stacking is an implementation detail: each fit must follow exactly its own Adam trajectory."""
    d, L = 4, 2
    jobs = [{"X": rng.uniform(0, np.pi, (n, d)), "y": rng.choice([-1, 1], n), "gamma": g, "lr": lr, "seed": s}
            for n, g, lr, s in [(10, 0.5, 0.01, 1), (14, 2.0, 0.1, 2), (9, 1.0, 0.03, 3)]]
    stacked = train_vqc_stack(d, L, jobs, steps=15, max_amplitudes=1 << 30)
    alone = [train_vqc_stack(d, L, [j], steps=15)[0] for j in jobs]
    for s_, a_ in zip(stacked, alone):
        np.testing.assert_allclose(s_["theta"].numpy(), a_["theta"].numpy(), atol=1e-10)
        np.testing.assert_allclose(s_["curve"], a_["curve"], atol=1e-10)
        np.testing.assert_allclose(s_["grad_var_init"], a_["grad_var_init"], rtol=1e-8)
    # and a separate fit equals a hand-written torch.optim.Adam loop
    j = jobs[1]
    theta, a, b = vqc_init(d, L, j["seed"])
    opt = torch.optim.Adam([theta, a, b], lr=j["lr"])
    X = torch.as_tensor(j["X"], dtype=DTYPE)
    y = torch.as_tensor((j["y"] == 1).astype(float), dtype=DTYPE)
    for _ in range(15):
        opt.zero_grad()
        torch.nn.functional.binary_cross_entropy_with_logits(vqc_forward(d, L, X, theta, a, b, j["gamma"]), y).backward()
        opt.step()
    np.testing.assert_allclose(theta.detach().numpy(), alone[1]["theta"].numpy(), atol=1e-12)


def test_vqc_parameter_count_and_init(rng):
    assert vqc_n_params(4, 1) == 14 and vqc_n_params(4, 4) == 50 and vqc_n_params(8, 4) == 98
    theta, a, b = vqc_init(8, 4, 5)
    assert theta.shape == (4, 8, 3) and theta.numel() + 2 == vqc_n_params(8, 4)
    assert 0 <= theta.min().item() and theta.max().item() <= 2 * np.pi
    assert a.item() == 1.0 and b.item() == 0.0


def test_vqc_learns_something(cfg, prepared):
    data = load_dataset(cfg, "hidden_manifold", 4)
    idx = np.r_[np.flatnonzero(data["y_pool"] == 1)[:32], np.flatnonzero(data["y_pool"] == -1)[:32]]
    r = train_vqc_stack(4, 1, [{"X": data["X_pool"][idx], "y": data["y_pool"][idx], "gamma": 1.0, "lr": 0.1, "seed": 0}],
                        steps=300)[0]
    assert r["curve"][-1] < r["curve"][0]


def test_havlicek_sanity_qsvm_zz(cfg):
    """QSVM-ZZ at gamma=2, C=10 on Ad-hoc d=2, N=64 reaches test accuracy >= 0.95."""
    X, y, V, O, info = generate_adhoc(2, n_per_class=532, seed=cfg["datasets"]["adhoc_zz"]["generator_seed"][2],
                                      reps=2, n_calib=cfg["datasets"]["adhoc_zz"]["calibration_samples"])
    pre = Preprocessor("adhoc_zz", 2).fit(X)
    Xs = pre.transform(X)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == -1)
    tr = np.r_[pos[:32], neg[:32]]
    te = np.r_[pos[32:], neg[32:]]
    S_tr = statevectors("zz", Xs[tr], gamma=2.0)
    S_te = statevectors("zz", Xs[te], gamma=2.0)
    clf = SVC(kernel="precomputed", C=10.0).fit(fidelity_gram(S_tr), y[tr])
    acc = np.mean(clf.predict(fidelity_gram(S_te, S_tr)) == y[te])
    print(f"Havlicek sanity: d=2 Delta={info['delta']:.4f} test acc={acc:.4f} on {len(te)} points")
    assert acc >= 0.95
