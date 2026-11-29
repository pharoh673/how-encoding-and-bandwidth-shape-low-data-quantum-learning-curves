"""Fidelity kernels from cached statevectors, RBF kernels, kernel diagnostics, geometric difference."""
from __future__ import annotations

import json
from pathlib import Path

from filelock import FileLock
import numpy as np
import pennylane as qml

from .embeddings import EMBEDDINGS, statevectors
from .utils import path_of

EMBEDDING_OF = {"QSVM-ZZ": "zz", "QKRR-ZZ": "zz", "QSVM-Angle": "angle", "QKRR-Angle": "angle"}


# ----------------------------------------------------------------------------- Gram matrices
def fidelity_gram(SA: np.ndarray, SB: np.ndarray | None = None) -> np.ndarray:
    """K_ij = |<phi_i|phi_j>|^2 from statevector rows. K = |Phi_A Phi_B^dagger|^2."""
    if SB is None:
        G = SA.conj() @ SA.T
        K = np.abs(G) ** 2
        K = 0.5 * (K + K.T)  # exact symmetry
        np.fill_diagonal(K, np.abs(np.einsum("ij,ij->i", SA.conj(), SA)) ** 2)
        return K
    return np.abs(SA.conj() @ SB.T) ** 2


def rbf_gram(XA: np.ndarray, XB: np.ndarray | None, gamma_rbf: float) -> np.ndarray:
    XB_ = XA if XB is None else XB
    sq = (XA ** 2).sum(1)[:, None] + (XB_ ** 2).sum(1)[None, :] - 2.0 * XA @ XB_.T
    np.maximum(sq, 0.0, out=sq)
    K = np.exp(-gamma_rbf * sq)
    if XB is None:
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return K


def rbf_gamma(c: float, X_train: np.ndarray) -> float:
    """gamma_rbf = c / (d * Var(X)), Var over all entries of the training set (sklearn 'scale' convention)."""
    d = X_train.shape[1]
    v = float(np.var(X_train))
    return float(c / (d * v)) if v > 0 else float(c / d)


def angle_kernel_analytic(XA: np.ndarray, XB: np.ndarray, gamma: float) -> np.ndarray:
    """prod_i cos^2(gamma (x_i - x'_i) / 2)."""
    diff = XA[:, None, :] - XB[None, :, :]
    return np.prod(np.cos(gamma * diff / 2.0) ** 2, axis=-1)


def overlap_kernel(kind: str, X: np.ndarray, gamma: float, reps: int = 2) -> np.ndarray:
    """Hardware-style kernel: P(0...0) after U(x_j)^dagger U(x_i) |0>. O(N^2) circuits (test use only)."""
    X = np.asarray(X, float)
    n, d = X.shape
    dev = qml.device("default.qubit", wires=d)
    emb = EMBEDDINGS[kind]
    r = reps if kind == "zz" else 1

    @qml.qnode(dev, diff_method=None)
    def circ(x1, x2):
        emb(x1, wires=range(d), reps=r)
        qml.adjoint(emb)(x2, wires=range(d), reps=r)
        return qml.probs(wires=range(d))

    K = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            K[i, j] = circ(gamma * X[i], gamma * X[j])[0]
    return K


# ----------------------------------------------------------------------------- statevector cache
class StateCache:
    """Statevectors per (dataset, d, embedding, gamma, split), stored as .npy under data/cache/.

    The file name carries a fingerprint of the processed dataset, so regenerated data never hit a stale cache.
    Build all needed files in the parent process (prepare step) before parallel workers start.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.root = path_of(cfg, "cache")
        self._mem: dict = {}

    def path(self, dataset: str, d: int, kind: str, gamma: float, split: str, fingerprint: str) -> Path:
        return self.root / f"sv_{dataset}_d{d}_{kind}_g{gamma:g}_{split}_{fingerprint}.npy"

    def get(self, data: dict, dataset: str, d: int, kind: str, gamma: float, split: str,
            fingerprint: str, build: bool = True) -> np.ndarray:
        key = (dataset, d, kind, float(gamma), split, fingerprint)
        if key in self._mem:
            return self._mem[key]
        p = self.path(dataset, d, kind, gamma, split, fingerprint)
        if not p.is_file():
            if not build:
                raise FileNotFoundError(p)
            # Only the first builder publishes an entry. Once present it can
            # be memory-mapped without a competing replacement on Windows.
            with FileLock(str(p) + ".lock"):
                if not p.is_file():
                    X = data["X_pool"] if split == "pool" else data["X_test"]
                    states = statevectors(kind, X, gamma=gamma, reps=self.cfg["embeddings"]["zz_reps"])
                    tmp = p.with_suffix(".tmp.npy")
                    np.save(tmp, states)
                    tmp.replace(p)
        arr = np.load(p, mmap_mode="r")
        self._mem[key] = arr
        return arr


# ----------------------------------------------------------------------------- diagnostics
def kernel_diagnostics(K: np.ndarray, y: np.ndarray, alpha: float, alpha_ref: float, n_eigs: int = 20) -> dict:
    """Concentration, kernel-target alignment, spectrum of K/N, and s_K = y^T (K + alpha I)^-1 y."""
    N = K.shape[0]
    y = np.asarray(y, float)
    off = K[~np.eye(N, dtype=bool)]
    out = {
        "kdiag_offdiag_mean": float(off.mean()) if off.size else np.nan,
        "kdiag_offdiag_var": float(off.var()) if off.size else np.nan,
        "kdiag_kta": float(y @ K @ y / (N * np.linalg.norm(K, "fro"))),
    }
    ev = np.linalg.eigvalsh(K / N)[::-1]
    for i in range(n_eigs):
        out[f"kdiag_eig_{i + 1:02d}"] = float(ev[i]) if i < ev.size else np.nan
    I = np.eye(N)
    for tag, a in (("sel", alpha), ("ref", alpha_ref)):
        if a is None or not np.isfinite(a):
            out[f"kdiag_sK_{tag}"] = np.nan
            out[f"kdiag_sqrt_sK_over_N_{tag}"] = np.nan
            continue
        sK = float(y @ np.linalg.solve(K + a * I, y))
        out[f"kdiag_sK_{tag}"] = sK
        out[f"kdiag_sqrt_sK_over_N_{tag}"] = float(np.sqrt(max(sK, 0.0) / N))
    out["kdiag_sK_alpha_sel"] = float(alpha) if alpha is not None else np.nan
    out["kdiag_sK_alpha_ref"] = float(alpha_ref)
    return out


def _psd_sqrt(K: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh(0.5 * (K + K.T))
    w = np.clip(w, 0.0, None)
    return (V * np.sqrt(w)) @ V.T


def trace_normalize(K: np.ndarray) -> np.ndarray:
    """Scale so that tr(K) = n (a no-op for unit-diagonal kernels)."""
    n = K.shape[0]
    return K * (n / np.trace(K))


def geometric_difference(KQ: np.ndarray, KC: np.ndarray, lam: float) -> float:
    """g_CQ = sqrt(|| sqrt(K_Q) (K_C + lam I)^-1 sqrt(K_Q) ||_inf), both kernels trace-normalized (tr = n)."""
    KQ = trace_normalize(KQ)
    KC = trace_normalize(KC)
    S = _psd_sqrt(KQ)
    n = KC.shape[0]
    M = S @ np.linalg.solve(KC + lam * np.eye(n), S)
    M = 0.5 * (M + M.T)
    return float(np.sqrt(max(np.linalg.eigvalsh(M)[-1], 0.0)))
