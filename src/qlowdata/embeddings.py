"""Quantum feature maps. ONE implementation of U_Phi is shared by the Ad-hoc generator and the ZZ kernel.

Conventions (PennyLane): RZ(t) = exp(-i t Z / 2), IsingZZ(t) = exp(-i t Z(x)Z / 2).
Hence exp(i phi Z) = RZ(-2 phi) and exp(i phi Z_i Z_j) = IsingZZ(-2 phi).
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pennylane as qml

PI = np.pi


def u_phi(x, wires) -> None:
    """U_Phi(x) = exp(i [ sum_i x_i Z_i + sum_{i<j} (pi - x_i)(pi - x_j) Z_i Z_j ]).

    x has shape (..., d); a leading batch dimension is broadcast by PennyLane. All terms commute,
    so gate order inside U_Phi is irrelevant. All qubit pairs are used.
    """
    wires = list(wires)
    d = len(wires)
    for i in range(d):
        qml.RZ(-2.0 * x[..., i], wires=wires[i])
    for i in range(d):
        for j in range(i + 1, d):
            qml.IsingZZ(-2.0 * (PI - x[..., i]) * (PI - x[..., j]), wires=[wires[i], wires[j]])


def zz_feature_map(x, wires, reps: int = 2) -> None:
    """(U_Phi(x) H^d)^reps |0>; reps=2 gives U_Phi H U_Phi H |0> (Havlicek et al. 2019)."""
    wires = list(wires)
    for _ in range(reps):
        for w in wires:
            qml.Hadamard(wires=w)
        u_phi(x, wires)


def angle_feature_map(x, wires, reps: int = 1) -> None:
    """RY(x_i) on each qubit: product state, kernel = prod_i cos^2((x_i - x'_i)/2)."""
    for i, w in enumerate(wires):
        qml.RY(x[..., i], wires=w)


EMBEDDINGS = {"zz": zz_feature_map, "angle": angle_feature_map}


@lru_cache(maxsize=None)
def _state_qnode(kind: str, d: int, reps: int):
    dev = qml.device("default.qubit", wires=d)
    emb = EMBEDDINGS[kind]

    @qml.qnode(dev, interface="numpy", diff_method=None)
    def circuit(x):
        emb(x, wires=range(d), reps=reps)
        return qml.state()

    return circuit


def statevectors(kind: str, X: np.ndarray, gamma: float = 1.0, reps: int = 2, batch: int = 4096) -> np.ndarray:
    """Exact statevectors |phi(gamma * x)> for every row of X (default.qubit, parameter broadcasting).

    Returns complex128 array of shape (n, 2**d). N circuits, not N^2.
    """
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-D (n, d)")
    n, d = X.shape
    circ = _state_qnode(kind, d, reps if kind == "zz" else 1)
    out = np.empty((n, 2 ** d), dtype=np.complex128)
    for start in range(0, n, batch):
        xb = gamma * X[start:start + batch]
        if xb.shape[0] == 1:  # avoid PennyLane treating a size-1 batch specially
            out[start:start + 1] = np.asarray(circ(xb[0]))[None, :]
        else:
            out[start:start + batch] = np.asarray(circ(xb))
    return out


def statevectors_lightning(kind: str, X: np.ndarray, gamma: float = 1.0, reps: int = 2) -> np.ndarray:
    """Same states from lightning.qubit, one circuit per point (cross-check only)."""
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    dev = qml.device("lightning.qubit", wires=d)
    emb = EMBEDDINGS[kind]

    @qml.qnode(dev, diff_method=None)
    def circuit(x):
        emb(x, wires=range(d), reps=reps if kind == "zz" else 1)
        return qml.state()

    return np.stack([np.asarray(circuit(gamma * X[i])) for i in range(n)])
