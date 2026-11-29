"""Shared helpers for the exploratory follow-ups registered in DECISIONS.md #37 (configs/followup.yaml)."""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np
import yaml

from .utils import PROJECT_ROOT, load_config, sha256_file, to_jsonable


def load_followup(path: str = "configs/followup.yaml") -> tuple[dict, dict]:
    """(follow-up settings, base Tier 1 config). The settings carry their own sha256 for provenance."""
    p = Path(path)
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    with open(p, "r", encoding="utf-8") as fh:
        f = yaml.safe_load(fh)
    f["_path"] = str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)
    f["_sha256"] = sha256_file(p)
    return f, load_config(f["base_config"])


def out_dir(fcfg: dict, *parts: str) -> Path:
    d = PROJECT_ROOT / fcfg["results"]
    for part in parts:
        d = d / part
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_provenance(path: Path, fcfg: dict, extra: dict | None = None) -> None:
    from .utils import git_commit, package_versions
    info = {"followup_config": fcfg["_path"], "followup_config_sha256": fcfg["_sha256"],
            "git_commit": git_commit(), "package_versions": package_versions(),
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    info.update(extra or {})
    path.write_text(json.dumps(to_jsonable(info), indent=1), encoding="utf-8")


def generator_seed(base_cfg: dict, dataset: str, d: int) -> int:
    """100 * (dataset_id + 1) + d -- the pattern of tier1.yaml (HM 104/108, TC 204/208, Ad-hoc 302/304/308)."""
    return 100 * (int(base_cfg["datasets"][dataset]["id"]) + 1) + int(d)


def data_cfg(base_cfg: dict, d: int, tag: str | None = None, pool_size: int | None = None,
             test_size: int | None = None) -> dict:
    """A copy of the Tier 1 config whose generator seed for d follows the pattern above.

    tag=None keeps the Tier 1 data folders (used for d in {4, 8} with the Tier 1 pool size); otherwise new data go to
    data/followup/<tag>/processed and their statevectors to data/followup/<tag>/cache.
    """
    c = copy.deepcopy(base_cfg)
    for name in ("hidden_manifold", "two_curves", "adhoc_zz"):
        gs = dict(c["datasets"][name]["generator_seed"])
        gs.setdefault(int(d), generator_seed(c, name, d))
        c["datasets"][name]["generator_seed"] = gs
    if pool_size is not None:
        c["synthetic_pool_size"] = int(pool_size)
    if test_size is not None:
        c["synthetic_test_size"] = int(test_size)
    if tag is not None:
        c["paths"]["processed"] = f"data/followup/{tag}/processed"
        c["paths"]["cache"] = f"data/followup/{tag}/cache"
    return c


def ensure_dataset(cfg: dict, dataset: str, d: int, log=print) -> dict:
    """Build (deterministically) and save the dataset if it is not there yet; return it loaded."""
    from .data import build_dataset, load_dataset, processed_dir, save_dataset
    if not (processed_dir(cfg, dataset, d) / "meta.json").exists():
        t = time.perf_counter()
        save_dataset(cfg, dataset, d, build_dataset(cfg, dataset, d))
        log(f"[data] built {dataset} d={d} in {processed_dir(cfg, dataset, d)} ({time.perf_counter() - t:.1f}s)")
    return load_dataset(cfg, dataset, d)


def training_indices_any(perms: dict, N: int) -> np.ndarray:
    """Nested training set of size N; for odd N the +1 class gets (N + 1) / 2 points (DECISIONS.md #37)."""
    hp, hn = (N + 1) // 2, N // 2
    if perms[1].size < hp or perms[-1].size < hn:
        raise ValueError(f"pool too small for N={N}")
    return np.concatenate([perms[1][:hp], perms[-1][:hn]])


def krr_select_alpha(K: np.ndarray, y: np.ndarray, alphas, folds) -> tuple[float, np.ndarray]:
    """Pick alpha by pooled out-of-fold AUC (ties -> first), as the Tier 1 protocol; returns (alpha, cv_aucs)."""
    from sklearn.kernel_ridge import KernelRidge
    from .metrics import auc
    N = K.shape[0]
    aucs = []
    for a in alphas:
        oof = np.full(N, np.nan)
        for tr, va in folds:
            est = KernelRidge(kernel="precomputed", alpha=a).fit(K[np.ix_(tr, tr)], y[tr].astype(float))
            oof[va] = est.predict(K[np.ix_(va, tr)])
        aucs.append(auc(y, oof))
    aucs = np.asarray(aucs, float)
    best = int(np.argmax(np.where(np.isfinite(aucs), aucs, -np.inf)))
    return float(alphas[best]), aucs


def shared_folds(cfg: dict, dataset: str, d: int, seed: int, N: int, y: np.ndarray):
    """The Tier 1 shared folds for (dataset, d, seed, N) -- identical to tuning.make_folds(scope='shared')."""
    from sklearn.model_selection import StratifiedKFold
    from .tuning import n_folds
    from .utils import TAG_FOLDS, run_seedseq, seed_int
    k = n_folds(N, cfg)
    ss = run_seedseq(cfg, dataset, d, seed, N, TAG_FOLDS)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed_int(ss))
    return [(tr, va) for tr, va in skf.split(np.zeros(N), y)]


def aulc(Ns, aucs) -> float:
    x = np.log2(np.asarray(Ns, float))
    return float(np.trapezoid(np.asarray(aucs, float), x) / (x[-1] - x[0]))


# ----------------------------------------------------------------------------- exact batched simulator of the Tier 1 VQC
def _ring_inverse_perm(d: int):
    """Basis permutation of the CNOT ring CNOT(0,1) CNOT(1,2) ... CNOT(d-1,0) (wire 0 = most significant bit)."""
    import torch
    k = np.arange(2 ** d)
    bits = [(k >> (d - 1 - i)) & 1 for i in range(d)]
    for i in range(d):
        j = (i + 1) % d
        bits[j] = bits[j] ^ bits[i]
    f = np.zeros_like(k)
    for i in range(d):
        f |= bits[i] << (d - 1 - i)
    finv = np.empty_like(f)
    finv[f] = k
    return torch.as_tensor(finv)


def fast_vqc(d: int, L: int):
    """Same circuit as models.vqc_qnode (per layer RY(gamma x_i) -> Rot(theta) -> CNOT ring; output <Z_0>), written as a
    batched torch statevector simulation (one fused 2x2 unitary per qubit per layer, the ring as a basis permutation).
    Used only for the training-free gradient sweep M3; equality with vqc_qnode is checked before use."""
    import torch
    finv = _ring_inverse_perm(d)
    z0 = torch.as_tensor(1.0 - 2.0 * ((np.arange(2 ** d) >> (d - 1)) & 1), dtype=torch.float64)

    def e(z):
        return torch.exp(1j * z.to(torch.complex128))

    def f(X, theta, gamma):
        B = X.shape[0]
        psi = torch.zeros((B, 2 ** d), dtype=torch.complex128)
        psi[:, 0] = 1.0
        for layer in range(L):
            for i in range(d):
                a = gamma * X[:, i] / 2
                ry = torch.stack([torch.stack([torch.cos(a), -torch.sin(a)], -1),
                                  torch.stack([torch.sin(a), torch.cos(a)], -1)], -2).to(torch.complex128)
                phi, th, om = theta[:, layer, i, 0], theta[:, layer, i, 1], theta[:, layer, i, 2]
                c, s = torch.cos(th / 2), torch.sin(th / 2)
                rot = torch.stack([torch.stack([e(-(phi + om) / 2) * c, -e((phi - om) / 2) * s], -1),
                                   torch.stack([e(-(phi - om) / 2) * s, e((phi + om) / 2) * c], -1)], -2)
                U = rot @ ry
                p = psi.reshape(B, 2 ** i, 2, 2 ** (d - i - 1))
                psi = torch.einsum("bij,bajc->baic", U, p).reshape(B, 2 ** d)
            psi = psi[:, finv]
        return (psi.abs() ** 2) @ z0

    return f


def check_fast_vqc(ds=(3, 5), Ls=(1, 4), tol: float = 1e-12) -> float:
    """Max |difference| of outputs and gradients between fast_vqc and models.vqc_qnode on random inputs."""
    import torch
    from .models import DTYPE, vqc_qnode
    worst = 0.0
    for d in ds:
        for L in Ls:
            g = torch.Generator().manual_seed(100 * d + L)
            th = torch.rand((5, L, d, 3), generator=g, dtype=DTYPE) * 2 * np.pi
            X = torch.rand((5, d), generator=g, dtype=DTYPE) * np.pi
            t1, t2 = th.clone().requires_grad_(True), th.clone().requires_grad_(True)
            a, b = vqc_qnode(d, L)(X, t1, 0.7), fast_vqc(d, L)(X, t2, 0.7)
            a.sum().backward()
            b.sum().backward()
            worst = max(worst, float((a - b).detach().abs().max()), float((t1.grad - t2.grad).abs().max()))
    if worst > tol:
        raise RuntimeError(f"fast_vqc differs from vqc_qnode by {worst:.2e}")
    return worst
