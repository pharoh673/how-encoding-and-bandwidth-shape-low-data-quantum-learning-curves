"""The 11 models. Each family exposes:

    configs(cfg, d)                     -> exactly 12 hyperparameter dicts
    oof_scores(ctx, configs, folds)     -> (n_configs, N) out-of-fold scores (+ per-config cost info)
    refit(ctx, config, config_id)       -> FitResult on the full training set

Scores are "logit-like" (natural threshold 0): SVM decision values, KRR outputs on +-1 targets, logits.
"""
from __future__ import annotations

import itertools
import os
import re
import time
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import pennylane as qml
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from .kernels import EMBEDDING_OF, fidelity_gram, rbf_gamma, rbf_gram
from .utils import MODEL_ID, TAG_SHOTS, run_seedseq, seed_int

DTYPE = torch.float64


# ----------------------------------------------------------------------------- VQC device (CPU default, optional GPU)
def vqc_device() -> torch.device:
    """Device for VQC simulation: QLOWDATA_VQC_DEVICE = cpu (default) | cuda.

    Set from the command line (`--vqc-device`), not the config, because it changes the arithmetic backend only:
    the circuit, simulator (default.qubit, torch interface, backprop), float64/complex128 precision, initial
    parameters (always drawn on the CPU generator) and training loop are identical.
    """
    name = os.environ.get("QLOWDATA_VQC_DEVICE", "cpu")
    if name == "cpu":
        return torch.device("cpu")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")       # deterministic cuBLAS
    if not torch.cuda.is_available():
        raise RuntimeError("QLOWDATA_VQC_DEVICE=cuda but torch.cuda.is_available() is False")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch.device(name)


def vqc_max_amplitudes(cfg_value: int) -> int:
    """Fit-stacking memory budget; QLOWDATA_VQC_MAX_AMPLITUDES overrides the config (e.g. larger on a GPU)."""
    v = os.environ.get("QLOWDATA_VQC_MAX_AMPLITUDES")
    return int(v) if v else int(cfg_value)


@dataclass
class FitResult:
    train_scores: np.ndarray
    test_scores: np.ndarray
    n_params: float
    prob_train: np.ndarray | None = None
    prob_test: np.ndarray | None = None
    reg_train: np.ndarray | None = None
    reg_test: np.ndarray | None = None
    extras: dict = field(default_factory=dict)
    K_train: np.ndarray | None = None       # kernel models: training Gram at the selected parameter
    sim_circuits: int = 0
    hw_circuits: int = 0


# ============================================================================= configs
def kernel_configs(cfg, model, dataset=None, d=None):
    wm = cfg["tuning"].get("width_matched")
    if wm is not None:
        return width_matched_configs(cfg, model, dataset, d)
    g = cfg["tuning"]["grids"]
    kpar = ("gamma", g["gamma"]) if model.startswith("Q") else ("rbf_c", g["rbf_c"])
    rpar = ("C", g["C"]) if "SVM" in model else ("alpha", g["alpha"])
    return [{kpar[0]: float(a), rpar[0]: float(b)} for a, b in itertools.product(kpar[1], rpar[1])]


def width_matched_configs(cfg, model, dataset, d):
    """R4 (DECISIONS.md #39): per-panel bandwidths matched by kernel width on unlabelled pool points
    (tuning.width_matched.bandwidths[dataset][d][family]) x the M1 regularisation grids. Quantum kernels keep
    'gamma'; the RBF bandwidth is the absolute 'rbf_gamma' of exp(-rbf_gamma ||x - x'||^2)."""
    if dataset is None or d is None:
        raise ValueError("width-matched grid needs the panel (dataset, d)")
    wm = cfg["tuning"]["width_matched"]
    fam = "zz" if "ZZ" in model else "angle" if "Angle" in model else "rbf"
    bws = wm["bandwidths"][dataset][int(d)][fam]
    kname = "rbf_gamma" if fam == "rbf" else "gamma"
    rpar = ("C", wm["C"]) if "SVM" in model else ("alpha", wm["alpha"])
    return [{kname: float(a), rpar[0]: float(b)} for a, b in itertools.product(bws, rpar[1])]


def vqc_configs(cfg):
    g = cfg["tuning"]["grids"]
    return [{"gamma": float(a), "lr": float(b)} for a, b in itertools.product(g["gamma"], g["vqc_lr"])]


def mlp_configs(cfg):
    g = cfg["tuning"]["grids"]
    return [{"lr": float(a), "weight_decay": float(b)} for a, b in itertools.product(g["mlp_lr"], g["mlp_wd"])]


def logreg_configs(cfg):
    lo, hi, n = cfg["tuning"]["grids"]["logreg_C_logspace"]
    return [{"C": float(c)} for c in np.logspace(lo, hi, int(n))]


def gbdt_configs(cfg):
    """12 configs sampled once with a fixed seed; stratified so each min_samples_leaf value gets 12/len values."""
    g = cfg["tuning"]["grids"]["gbdt"]
    rng = np.random.default_rng(g["sample_seed"])
    leaves = list(g["min_samples_leaf"])
    n_total = cfg["tuning"]["n_configs"]
    assert n_total % len(leaves) == 0
    out = []
    for leaf in leaves:
        for _ in range(n_total // len(leaves)):
            out.append({
                "max_depth": g["max_depth"][rng.integers(len(g["max_depth"]))],
                "learning_rate": float(g["learning_rate"][rng.integers(len(g["learning_rate"]))]),
                "max_iter": int(g["max_iter"][rng.integers(len(g["max_iter"]))]),
                "min_samples_leaf": int(leaf),
            })
    return out


def model_configs(cfg, model: str, dataset: str | None = None, d: int | None = None) -> list[dict]:
    if model in ("QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"):
        c = kernel_configs(cfg, model, dataset, d)
    elif model.startswith("VQC"):
        c = vqc_configs(cfg)
    elif model == "MLP":
        c = mlp_configs(cfg)
    elif model == "GBDT":
        c = gbdt_configs(cfg)
    elif model == "LogReg":
        c = logreg_configs(cfg)
    else:
        raise KeyError(model)
    n = cfg["tuning"]["n_configs"]
    assert len(c) == n == 12, f"{model}: equal-budget violation ({len(c)} configs, expected 12)"
    return c


def vqc_layers(model: str) -> int:
    """Number of trainable layers: VQC-L1 -> 1, VQC-L4 -> 4, VQC-ZZ-L4 -> 4, VQC-L1-AllZ -> 1."""
    m = re.search(r"-L(\d+)", model)
    if m is None:
        raise ValueError(f"no layer count in model name {model!r}")
    return int(m.group(1))


# Circuit variant of each VQC model (DECISIONS.md #39 for the last two):
#   reupload_z0   : Tier 1 data re-uploading circuit, readout <Z_0>                  (VQC-L1, VQC-L4)
#   zz_z0         : ZZ feature map of QSVM-ZZ once (as the prepared state), then L trainable layers, <Z_0>
#   reupload_allz : Tier 1 re-uploading circuit, readout (1/d) sum_i <Z_i>
VQC_KIND = {"VQC-L1": "reupload_z0", "VQC-L4": "reupload_z0", "VQC-ZZ-L4": "zz_z0", "VQC-L1-AllZ": "reupload_allz"}


def vqc_n_params(d: int, L: int) -> int:
    return 3 * d * L + 2


def mlp_width(d: int) -> int:
    """Hidden width h with parameter count h(d+2)+1 closest to the VQC L=4 count 12d+2."""
    target = vqc_n_params(d, 4)
    return int(min(range(1, 200), key=lambda h: (abs(h * (d + 2) + 1 - target), h)))


def mlp_n_params(d: int, h: int) -> int:
    return h * (d + 2) + 1


# ============================================================================= finite shots (R3, DECISIONS.md #39)
def finite_shot_gram(K: np.ndarray, shots: int, rng: np.random.Generator, train: bool) -> np.ndarray:
    """Shot-noise estimate of a fidelity Gram: each entry is the frequency of the all-zero outcome of the
    compute-uncompute circuit, K_hat = Binomial(shots, K) / shots.

    train=True : square training Gram; diagonal exactly 1, upper triangle drawn and mirrored, then projected onto
                 the positive semidefinite cone (negative eigenvalues set to 0).
    train=False: rectangular test-train Gram; every entry drawn independently.
    """
    P = np.clip(np.asarray(K, dtype=np.float64), 0.0, 1.0)
    if not train:
        return rng.binomial(shots, P).astype(np.float64) / shots
    n = P.shape[0]
    iu = np.triu_indices(n, 1)
    vals = rng.binomial(shots, P[iu]).astype(np.float64) / shots
    Kh = np.eye(n)
    Kh[iu] = vals
    Kh[iu[1], iu[0]] = vals
    w, V = np.linalg.eigh(Kh)
    Kp = (V * np.clip(w, 0.0, None)) @ V.T
    return 0.5 * (Kp + Kp.T)


# ============================================================================= kernel family
class KernelFamily:
    """QSVM-ZZ/Angle, QKRR-ZZ/Angle, RBF-SVM, RBF-KRR. Training Gram per kernel parameter is built once and
    sliced for the folds; the regulariser (C or alpha) only changes the solver."""

    def __init__(self, model: str):
        self.model = model
        self.quantum = model.startswith("Q")
        self.svm = "SVM" in model
        self.kind = EMBEDDING_OF.get(model)

    def kparam(self, config):
        if self.quantum:
            return config["gamma"]
        return config["rbf_c"] if "rbf_c" in config else ("abs", float(config["rbf_gamma"]))

    @staticmethod
    def _gamma_rbf(ctx, kp):
        """Tier 1: gamma_rbf = c / (d Var(X_train)); R4: an absolute gamma_rbf (kp = ('abs', value))."""
        return kp[1] if isinstance(kp, tuple) else rbf_gamma(kp, ctx.X_train)

    def _train_gram(self, ctx, kp):
        if self.quantum:
            S = ctx.states(self.kind, kp, "train")
            K = fidelity_gram(S)
            shots = ctx.cfg.get("finite_shots")
            return K if not shots else finite_shot_gram(K, int(shots), self._shot_rng(ctx, kp, "train", shots), True)
        return rbf_gram(ctx.X_train, None, self._gamma_rbf(ctx, kp))

    def _test_gram(self, ctx, kp):
        if self.quantum:
            K = fidelity_gram(ctx.states(self.kind, kp, "test"), ctx.states(self.kind, kp, "train"))
            shots = ctx.cfg.get("finite_shots")
            return K if not shots else finite_shot_gram(K, int(shots), self._shot_rng(ctx, kp, "test", shots), False)
        return rbf_gram(ctx.X_test, ctx.X_train, self._gamma_rbf(ctx, kp))

    def _shot_rng(self, ctx, kp, split, shots):
        """R3: one seeded stream per (dataset, d, seed, N, embedding, gamma, split, shots). It does not depend on
        the model, so QSVM and QKRR with the same embedding see the same estimated Gram (and folds and refit
        reuse it)."""
        ss = run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, TAG_SHOTS, {"zz": 0, "angle": 1}[self.kind],
                         int(round(float(kp) * 2 ** 20)), 0 if split == "train" else 1, int(shots))
        return np.random.default_rng(ss)

    def _fit(self, K, y, config):
        if self.svm:
            return SVC(kernel="precomputed", C=config["C"]).fit(K, y)
        return KernelRidge(kernel="precomputed", alpha=config["alpha"]).fit(K, y.astype(float))

    def _score(self, est, K):
        return est.decision_function(K) if self.svm else est.predict(K)

    def oof_scores(self, ctx, configs, folds_per_config):
        N = ctx.N
        out = np.full((len(configs), N), np.nan)
        grams = {}
        for ci, config in enumerate(configs):
            kp = self.kparam(config)
            if kp not in grams:
                grams[kp] = self._train_gram(ctx, kp)
            K = grams[kp]
            for tr, va in folds_per_config[ci]:
                est = self._fit(K[np.ix_(tr, tr)], ctx.y_train[tr], config)
                out[ci, va] = self._score(est, K[np.ix_(va, tr)])
        n_k = len(grams)
        cost = {"sim_circuits": n_k * N if self.quantum else 0,
                "hw_circuits": n_k * N * (N - 1) // 2 if self.quantum else 0}
        return out, cost

    def refit(self, ctx, config, config_id):
        kp = self.kparam(config)
        K = self._train_gram(ctx, kp)
        Kt = self._test_gram(ctx, kp)
        est = self._fit(K, ctx.y_train, config)
        s_tr, s_te = self._score(est, K), self._score(est, Kt)
        N, Nt = ctx.N, Kt.shape[0]
        if self.svm:
            n_params = float(est.support_.size + 1)
            extras = {"n_support": int(est.support_.size)}
        else:
            n_params = float(N)
            extras = {}
        if not self.quantum:
            extras["gamma_rbf"] = self._gamma_rbf(ctx, kp)
        return FitResult(
            train_scores=s_tr, test_scores=s_te, n_params=n_params,
            reg_train=None if self.svm else s_tr, reg_test=None if self.svm else s_te,
            extras=extras, K_train=K,
            sim_circuits=(N + Nt) if self.quantum else 0,
            hw_circuits=(N * (N - 1) // 2 + N * Nt) if self.quantum else 0,
        )

    def sK_alpha(self, config):
        """Regulariser used for s_K at the selected config: KRR alpha; SVM 1/(2C) (same per-sample scale)."""
        return config["alpha"] if not self.svm else 1.0 / (2.0 * config["C"])


# ============================================================================= shared torch training loop
def adam_fullbatch(param_groups, loss_fn, steps: int, on_first_backward=None):
    """Identical loop for VQC and MLP: torch.optim.Adam, full batch, fixed steps, no early stopping.

    loss_fn() returns a 1-D tensor of per-fit losses; their sum is minimised. Fits share no parameters,
    so every fit follows exactly the trajectory it would have if trained alone (per-parameter Adam state).
    Returns (curves[steps, n_fits], final_losses[n_fits]).
    """
    opt = torch.optim.Adam(param_groups)
    curves = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        losses = loss_fn()
        losses.sum().backward()
        if step == 0 and on_first_backward is not None:
            on_first_backward()
        opt.step()
        curves.append(losses.detach().cpu().numpy().copy())
    with torch.no_grad():
        final = loss_fn().detach().cpu().numpy().copy()
    return np.stack(curves), final


def _bce_per_fit(logits, y01, sizes):
    elem = torch.nn.functional.binary_cross_entropy_with_logits(logits, y01, reduction="none")
    return torch.stack([chunk.mean() for chunk in torch.split(elem, sizes)])


# ============================================================================= VQC
@lru_cache(maxsize=None)
def vqc_qnode(d: int, L: int):
    """Data re-uploading VQC: per layer RY(gamma x_i) -> Rot(theta) -> CNOT ring; output <Z_0>.

    default.qubit, torch interface, backprop, parameter broadcasting over the batch.
    theta has shape (L, d, 3) (shared by the batch) or (B, L, d, 3) (one parameter set per batch row).
    """
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, theta, gamma):
        for layer in range(L):
            for i in range(d):
                qml.RY(gamma * x[..., i], wires=i)
            for i in range(d):
                qml.Rot(theta[..., layer, i, 0], theta[..., layer, i, 1], theta[..., layer, i, 2], wires=i)
            for i in range(d):
                qml.CNOT(wires=[i, (i + 1) % d])
        return qml.expval(qml.PauliZ(0))

    return circuit


@lru_cache(maxsize=None)
def vqc_allz_qnode(d: int, L: int):
    """R6 (DECISIONS.md #39): the Tier 1 re-uploading circuit with readout (1/d) sum_i <Z_i>."""
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, theta, gamma):
        for layer in range(L):
            for i in range(d):
                qml.RY(gamma * x[..., i], wires=i)
            for i in range(d):
                qml.Rot(theta[..., layer, i, 0], theta[..., layer, i, 1], theta[..., layer, i, 2], wires=i)
            for i in range(d):
                qml.CNOT(wires=[i, (i + 1) % d])
        return [qml.expval(qml.PauliZ(i)) for i in range(d)]

    def mean_z(x, theta, gamma):
        return torch.stack(list(circuit(x, theta, gamma))).mean(0)

    mean_z.qnode = circuit
    return mean_z


@lru_cache(maxsize=None)
def vqc_zz_qnode(d: int, L: int):
    """R2 (DECISIONS.md #39): VQC-ZZ. The input is the QSVM-ZZ feature-map state |phi(gamma x)> =
    (U_Phi(gamma x) H)^2 |0> (EMBEDDINGS['zz'], 2 repetitions), taken from the same statevector cache as the
    kernel and loaded with StatePrep; then L trainable layers of Rot(theta) on every qubit + the CNOT ring
    (i -> i+1 mod d), no re-uploading; output <Z_0>. The prepared state is data only (no gradient flows into it),
    so this is the same circuit as applying the feature map gate by gate (checked in tests/test_r39.py)."""
    dev = qml.device("default.qubit", wires=d)

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(state, theta):
        qml.StatePrep(state, wires=range(d), validate_norm=False)    # norms are checked once per job (1e-10)
        for layer in range(L):
            for i in range(d):
                qml.Rot(theta[..., layer, i, 0], theta[..., layer, i, 1], theta[..., layer, i, 2], wires=i)
            for i in range(d):
                qml.CNOT(wires=[i, (i + 1) % d])
        return qml.expval(qml.PauliZ(0))

    return circuit


def vqc_init(d: int, L: int, seed: int):
    g = torch.Generator().manual_seed(int(seed))
    theta = (torch.rand((L, d, 3), generator=g, dtype=DTYPE) * (2 * np.pi)).requires_grad_(True)
    a = torch.tensor(1.0, dtype=DTYPE, requires_grad=True)
    b = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    return theta, a, b


def vqc_forward(d, L, X, theta, a, b, gamma, kind: str = "reupload_z0"):
    """kind = VQC_KIND[model]. For zz_z0, X holds the feature-map statevectors (complex rows) and gamma is unused
    here (it was applied when the states were built)."""
    if kind == "reupload_z0":
        f = vqc_qnode(d, L)(X, theta, gamma)
    elif kind == "zz_z0":
        f = vqc_zz_qnode(d, L)(X, theta)
    elif kind == "reupload_allz":
        f = vqc_allz_qnode(d, L)(X, theta, gamma)
    else:
        raise KeyError(kind)
    return a * f + b


def _check_states(S: np.ndarray, d: int) -> None:
    S = np.asarray(S)
    if S.ndim != 2 or S.shape[1] != 2 ** d or not np.iscomplexobj(S):
        raise ValueError(f"VQC-ZZ input must be complex statevectors of shape (n, {2 ** d}), got {S.shape} {S.dtype}")
    err = float(np.max(np.abs(np.linalg.norm(S, axis=1) - 1.0)))
    if err > 1e-10:
        raise ValueError(f"VQC-ZZ input states are not normalised (max |norm - 1| = {err:.1e})")


def train_vqc_stack(d: int, L: int, jobs: list[dict], steps: int, max_amplitudes: int = 1 << 19,
                    kind: str = "reupload_z0"):
    """Train several independent VQCs (jobs: X, y(+-1), gamma, lr, seed) in stacked circuit calls.

    kind = VQC_KIND[model]; for zz_z0 every job's X holds feature-map statevectors instead of features.

    Returns a list of dicts: theta, a, b, curve, final_loss, grad_var_init, grad_theta0_init, grad_norm_init.
    Jobs are chunked so that (rows x 2^d) stays below max_amplitudes (memory of the backprop graph).
    """
    results = [None] * len(jobs)
    chunks, cur, cur_rows = [], [], 0
    for j, job in enumerate(jobs):
        rows = job["X"].shape[0]
        if cur and (cur_rows + rows) * (2 ** d) > max_amplitudes:
            chunks.append(cur)
            cur, cur_rows = [], 0
        cur.append(j)
        cur_rows += rows
    if cur:
        chunks.append(cur)

    dev = vqc_device()
    on_cpu = dev.type == "cpu"
    in_dtype = torch.complex128 if kind == "zz_z0" else DTYPE
    if kind == "zz_z0":
        for job in jobs:
            _check_states(job["X"], d)
    for chunk in chunks:
        params, groups = [], []
        Xs, ys, gs, sizes = [], [], [], []
        for j in chunk:
            job = jobs[j]
            theta, a, b = vqc_init(d, L, job["seed"])          # always drawn on the CPU generator
            if not on_cpu:
                theta, a, b = (t.detach().to(dev).requires_grad_(True) for t in (theta, a, b))
            params.append((theta, a, b))
            groups.append({"params": [theta, a, b], "lr": job["lr"]})
            n = job["X"].shape[0]
            Xs.append(torch.as_tensor(np.asarray(job["X"]), dtype=in_dtype))
            ys.append(torch.as_tensor((np.asarray(job["y"]) == 1).astype(float), dtype=DTYPE))
            gs.append(torch.full((n,), float(job["gamma"]), dtype=DTYPE))
            sizes.append(n)
        X = torch.cat(Xs)
        y01 = torch.cat(ys)
        gamma = torch.cat(gs)
        if not on_cpu:
            X, y01, gamma = X.to(dev), y01.to(dev), gamma.to(dev)
        single = len(chunk) == 1

        def loss_fn():
            if single:
                theta, a, b = params[0]
                logits = vqc_forward(d, L, X, theta, a, b, gamma, kind)
            else:
                theta_e = torch.cat([p[0].unsqueeze(0).expand(n, *p[0].shape) for p, n in zip(params, sizes)])
                a_e = torch.cat([p[1].expand(n) for p, n in zip(params, sizes)])
                b_e = torch.cat([p[2].expand(n) for p, n in zip(params, sizes)])
                logits = vqc_forward(d, L, X, theta_e, a_e, b_e, gamma, kind)
            return _bce_per_fit(logits, y01, sizes)

        grad_info = {}

        def capture():
            for k, (theta, _, _) in enumerate(params):
                gth = theta.grad.detach().reshape(-1)
                grad_info[k] = (float(gth.var(unbiased=False)), float(gth[0]), float(gth.norm()))

        curves, final = adam_fullbatch(groups, loss_fn, steps, on_first_backward=capture)
        for k, j in enumerate(chunk):
            theta, a, b = params[k]
            results[j] = {
                "theta": theta.detach().cpu().clone(), "a": a.detach().cpu().clone(), "b": b.detach().cpu().clone(),
                "curve": curves[:, k], "final_loss": float(final[k]),
                "grad_var_init": grad_info[k][0], "grad_theta0_init": grad_info[k][1],
                "grad_norm_init": grad_info[k][2],
            }
    return results


def vqc_predict(d, L, params, X, gamma, batch: int = 4096, kind: str = "reupload_z0"):
    dev = vqc_device()
    in_dtype = torch.complex128 if kind == "zz_z0" else DTYPE
    if kind == "zz_z0":
        _check_states(X, d)
    th, a, b = params["theta"], params["a"], params["b"]
    if dev.type != "cpu":
        th, a, b = th.to(dev), a.to(dev), b.to(dev)
    out = []
    with torch.no_grad():
        for s in range(0, X.shape[0], batch):
            Xb = torch.as_tensor(np.asarray(X[s:s + batch]), dtype=in_dtype)
            if dev.type != "cpu":
                Xb = Xb.to(dev)
            if Xb.shape[0] == 1:
                Xb = torch.cat([Xb, Xb])
                out.append(vqc_forward(d, L, Xb, th, a, b, gamma, kind)[:1].cpu().numpy())
            else:
                out.append(vqc_forward(d, L, Xb, th, a, b, gamma, kind).cpu().numpy())
    return np.concatenate(out)


class VQCFamily:
    def __init__(self, model: str):
        self.model = model
        self.L = vqc_layers(model)
        self.kind = VQC_KIND[model]

    def _inputs(self, ctx, config, split):
        """Circuit inputs for the training or test points: features, or (VQC-ZZ) the cached ZZ feature-map
        statevectors at the configuration's gamma -- the same arrays QSVM-ZZ builds its Gram from."""
        if self.kind == "zz_z0":
            return np.array(ctx.states("zz", config["gamma"], split))    # a writable copy (the cache is memory-mapped)
        return ctx.X_train if split == "train" else ctx.X_test

    def _seed(self, ctx, config_id):
        return seed_int(run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, MODEL_ID[self.model], config_id))

    def oof_scores(self, ctx, configs, folds_per_config):
        steps = ctx.cfg["training"]["steps"]
        jobs, where, inputs = [], [], {}
        for ci, config in enumerate(configs):
            cid = ctx.config_ids[ci]
            Xin = inputs.setdefault(ci, self._inputs(ctx, config, "train"))
            for tr, va in folds_per_config[ci]:
                jobs.append({"X": Xin[tr], "y": ctx.y_train[tr], "gamma": config["gamma"],
                             "lr": config["lr"], "seed": self._seed(ctx, cid)})
                where.append((ci, tr, va))
        res = train_vqc_stack(ctx.d, self.L, jobs, steps, vqc_max_amplitudes(ctx.cfg["runtime"]["max_amplitudes_per_batch"]),
                              kind=self.kind)
        out = np.full((len(configs), ctx.N), np.nan)
        sim = hw = 0
        P = 3 * ctx.d * self.L
        for (ci, tr, va), r in zip(where, res):
            out[ci, va] = vqc_predict(ctx.d, self.L, r, inputs[ci][va], configs[ci]["gamma"], kind=self.kind)
            sim += steps * len(tr) + len(va)
            hw += steps * len(tr) * (1 + 2 * P)
        return out, {"sim_circuits": sim, "hw_circuits": hw}

    def refit(self, ctx, config, config_id):
        steps = ctx.cfg["training"]["steps"]
        X_tr, X_te = self._inputs(ctx, config, "train"), self._inputs(ctx, config, "test")
        r = train_vqc_stack(ctx.d, self.L, [{"X": X_tr, "y": ctx.y_train, "gamma": config["gamma"],
                                             "lr": config["lr"], "seed": self._seed(ctx, config_id)}], steps,
                            vqc_max_amplitudes(ctx.cfg["runtime"]["max_amplitudes_per_batch"]), kind=self.kind)[0]
        s_tr = vqc_predict(ctx.d, self.L, r, X_tr, config["gamma"], kind=self.kind)
        s_te = vqc_predict(ctx.d, self.L, r, X_te, config["gamma"], kind=self.kind)
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        P = 3 * ctx.d * self.L
        N, Nt = ctx.N, ctx.X_test.shape[0]
        return FitResult(
            train_scores=s_tr, test_scores=s_te, n_params=float(vqc_n_params(ctx.d, self.L)),
            prob_train=sig(s_tr), prob_test=sig(s_te),
            extras={"loss_curve": r["curve"], "final_train_loss": r["final_loss"],
                    "vqc_grad_var_init": r["grad_var_init"], "vqc_grad_theta0_init": r["grad_theta0_init"],
                    "vqc_grad_norm_init": r["grad_norm_init"], "a_final": float(r["a"]), "b_final": float(r["b"]),
                    "theta_final": r["theta"].numpy()},
            sim_circuits=steps * N + N + Nt,
            hw_circuits=steps * N * (1 + 2 * P),
        )


# ============================================================================= MLP
def mlp_init(d: int, h: int, seed: int):
    """PyTorch nn.Linear default init (U(-1/sqrt(fan_in), 1/sqrt(fan_in))), drawn from a seeded generator."""
    g = torch.Generator().manual_seed(int(seed))
    u = lambda shape, fan_in: ((torch.rand(shape, generator=g, dtype=DTYPE) * 2 - 1) / np.sqrt(fan_in)).requires_grad_(True)
    return [u((h, d), d), u((h,), d), u((1, h), h), u((1,), h)]


def mlp_forward(params, X):
    W1, b1, W2, b2 = params
    return (torch.tanh(X @ W1.T + b1) @ W2.T + b2).squeeze(-1)


def train_mlp(X, y, d, h, lr, wd, seed, steps):
    params = mlp_init(d, h, seed)
    Xt = torch.as_tensor(X, dtype=DTYPE)
    y01 = torch.as_tensor((np.asarray(y) == 1).astype(float), dtype=DTYPE)
    loss_fn = lambda: _bce_per_fit(mlp_forward(params, Xt), y01, [Xt.shape[0]])
    curves, final = adam_fullbatch([{"params": params, "lr": lr, "weight_decay": wd}], loss_fn, steps)
    return params, curves[:, 0], float(final[0])


class MLPFamily:
    model = "MLP"

    def _seed(self, ctx, config_id):
        return seed_int(run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, MODEL_ID["MLP"], config_id))

    def oof_scores(self, ctx, configs, folds_per_config):
        h = mlp_width(ctx.d)
        steps = ctx.cfg["training"]["steps"]
        out = np.full((len(configs), ctx.N), np.nan)
        for ci, config in enumerate(configs):
            for tr, va in folds_per_config[ci]:
                params, _, _ = train_mlp(ctx.X_train[tr], ctx.y_train[tr], ctx.d, h, config["lr"],
                                         config["weight_decay"], self._seed(ctx, ctx.config_ids[ci]), steps)
                with torch.no_grad():
                    out[ci, va] = mlp_forward(params, torch.as_tensor(ctx.X_train[va], dtype=DTYPE)).numpy()
        return out, {"sim_circuits": 0, "hw_circuits": 0}

    def refit(self, ctx, config, config_id):
        h = mlp_width(ctx.d)
        params, curve, final = train_mlp(ctx.X_train, ctx.y_train, ctx.d, h, config["lr"], config["weight_decay"],
                                         self._seed(ctx, config_id), ctx.cfg["training"]["steps"])
        with torch.no_grad():
            s_tr = mlp_forward(params, torch.as_tensor(ctx.X_train, dtype=DTYPE)).numpy()
            s_te = mlp_forward(params, torch.as_tensor(ctx.X_test, dtype=DTYPE)).numpy()
        sig = lambda z: 1.0 / (1.0 + np.exp(-z))
        return FitResult(train_scores=s_tr, test_scores=s_te, n_params=float(mlp_n_params(ctx.d, h)),
                         prob_train=sig(s_tr), prob_test=sig(s_te),
                         extras={"loss_curve": curve, "final_train_loss": final, "mlp_width": h})


# ============================================================================= sklearn classical
class SklearnFamily:
    def __init__(self, model: str):
        self.model = model

    def _make(self, ctx, config, config_id):
        if self.model == "GBDT":
            rs = seed_int(run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, MODEL_ID["GBDT"], config_id))
            return HistGradientBoostingClassifier(max_depth=config["max_depth"], learning_rate=config["learning_rate"],
                                                  max_iter=config["max_iter"], min_samples_leaf=config["min_samples_leaf"],
                                                  early_stopping=False, random_state=rs)
        if self.model == "LogReg":
            return LogisticRegression(C=config["C"], max_iter=10000)
        raise KeyError(self.model)

    def oof_scores(self, ctx, configs, folds_per_config):
        out = np.full((len(configs), ctx.N), np.nan)
        for ci, config in enumerate(configs):
            for tr, va in folds_per_config[ci]:
                est = self._make(ctx, config, ctx.config_ids[ci]).fit(ctx.X_train[tr], ctx.y_train[tr])
                out[ci, va] = est.decision_function(ctx.X_train[va])
        return out, {"sim_circuits": 0, "hw_circuits": 0}

    def refit(self, ctx, config, config_id):
        est = self._make(ctx, config, config_id).fit(ctx.X_train, ctx.y_train)
        pos = list(est.classes_).index(1)
        if self.model == "GBDT":
            try:
                n_params = float(sum(p.get_n_leaf_nodes() for it in est._predictors for p in it))
            except Exception:  # private API
                n_params = np.nan
        else:
            n_params = float(est.coef_.size + est.intercept_.size)
        return FitResult(train_scores=est.decision_function(ctx.X_train), test_scores=est.decision_function(ctx.X_test),
                         n_params=n_params, prob_train=est.predict_proba(ctx.X_train)[:, pos],
                         prob_test=est.predict_proba(ctx.X_test)[:, pos],
                         extras={"n_iter": int(np.max(est.n_iter_))} if hasattr(est, "n_iter_") else {})


def family(model: str):
    if model in ("QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"):
        return KernelFamily(model)
    if model.startswith("VQC"):
        return VQCFamily(model)
    if model == "MLP":
        return MLPFamily()
    return SklearnFamily(model)
