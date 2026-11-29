"""Dataset pools (one fixed pool per dataset x d), test sets and nested balanced training subsets.

Labels are always in {-1, +1}. Processed data live in data/processed/<dataset>_d<d>/ as plain .npy
files (byte-deterministic) plus meta.json.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from .embeddings import statevectors
from .preprocess import Preprocessor
from .utils import PROJECT_ROOT, path_of, sha256_file, subset_seedseq, to_jsonable

DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]
MAGIC_COLUMNS = ["fLength", "fWidth", "fSize", "fConc", "fConc1", "fAsym", "fM3Long", "fM3Trans", "fAlpha", "fDist"]
ARRAYS = ["X_pool", "y_pool", "X_test", "y_test", "X_pool_raw", "X_test_raw"]


# ----------------------------------------------------------------------------- vendored generators
def _load_vendor(name: str):
    path = PROJECT_ROOT / "vendor" / "qml_benchmarks_data" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_qmlb_vendor_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _call_with_global_seed(fn, seed: int, *args, **kwargs):
    """qml-benchmarks generators use np.random's global state: seed it, restore it afterwards."""
    state = np.random.get_state()
    try:
        np.random.seed(seed)
        return fn(*args, **kwargs)
    finally:
        np.random.set_state(state)


def _split_balanced(X, y, n_pool_per_class, n_test_per_class, rng):
    """Disjoint balanced pool / test split, done once per class with a fixed permutation."""
    pool_idx, test_idx = [], []
    for c in (1, -1):
        idx = rng.permutation(np.flatnonzero(y == c))
        assert idx.size >= n_pool_per_class + n_test_per_class, f"class {c}: only {idx.size} samples"
        pool_idx.append(idx[:n_pool_per_class])
        test_idx.append(idx[n_pool_per_class:n_pool_per_class + n_test_per_class])
    pool_idx = np.concatenate(pool_idx)
    test_idx = np.concatenate(test_idx)
    return X[pool_idx], y[pool_idx], X[test_idx], y[test_idx]


def generate_hidden_manifold(d: int, manifold_dim: int, n_total: int, seed: int):
    gen = _load_vendor("hidden_manifold").generate_hidden_manifold_model
    X, y = _call_with_global_seed(gen, seed, n_samples=n_total, n_features=d, manifold_dimension=manifold_dim)
    return np.asarray(X, float), np.asarray(y, int)


def generate_two_curves(d: int, degree: int, offset: float, noise: float, n_total: int, seed: int):
    gen = _load_vendor("two_curves").generate_two_curves
    X, y = _call_with_global_seed(gen, seed, n_samples=n_total, n_features=d, degree=degree, offset=offset, noise=noise)
    return np.asarray(X, float), np.asarray(y, int)


def parity_diagonal(d: int) -> np.ndarray:
    """Diagonal of Z^{(x)d}: (-1)^{popcount(k)}."""
    k = np.arange(2 ** d)
    bits = ((k[:, None] >> np.arange(d)[None, :]) & 1).sum(axis=1)
    return 1.0 - 2.0 * (bits % 2)


def adhoc_observable(d: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Haar-random V and O = V^dagger Z^{(x)d} V."""
    from scipy.stats import unitary_group
    V = unitary_group.rvs(2 ** d, random_state=rng)
    O = V.conj().T @ (parity_diagonal(d)[:, None] * V)
    return V, O


def adhoc_m(X_raw: np.ndarray, O: np.ndarray, reps: int = 2) -> np.ndarray:
    """m(x) = <Phi(x)| V^dag Z^d V |Phi(x)>, |Phi(x)> = U_Phi(x) H U_Phi(x) H |0> (shared U_Phi)."""
    S = statevectors("zz", X_raw, gamma=1.0, reps=reps)
    return np.real(np.einsum("bi,ij,bj->b", S.conj(), O, S))


def generate_adhoc(d: int, n_per_class: int, seed: int, reps: int = 2, n_calib: int = 20000, batch: int = 5000):
    """Ad-hoc ZZ data (Havlicek 2019) for d qubits with the median-|m| margin rule.

    Delta = median |m(x)| over n_calib uniform draws; keep draws with |m| > Delta; label = sign(m).
    Draws continue until both classes have n_per_class samples.
    """
    rng = np.random.default_rng(seed)
    V, O = adhoc_observable(d, rng)
    Xc = rng.uniform(0.0, 2 * np.pi, size=(n_calib, d))
    mc = adhoc_m(Xc, O, reps)
    delta = float(np.median(np.abs(mc)))
    kept = {1: [], -1: []}
    n_drawn = n_kept = 0
    while min(sum(len(a) for a in kept[1]), sum(len(a) for a in kept[-1])) < n_per_class:
        Xb = rng.uniform(0.0, 2 * np.pi, size=(batch, d))
        mb = adhoc_m(Xb, O, reps)
        keep = np.abs(mb) > delta
        n_drawn += batch
        n_kept += int(keep.sum())
        for c in (1, -1):
            sel = keep & (np.sign(mb) == c)
            kept[c].append(Xb[sel])
        if n_drawn > 200 * n_per_class * 4:
            raise RuntimeError("Ad-hoc generator: acceptance too low")
    Xp = np.concatenate(kept[1])[:n_per_class]
    Xn = np.concatenate(kept[-1])[:n_per_class]
    X = np.concatenate([Xp, Xn])
    y = np.concatenate([np.ones(n_per_class, int), -np.ones(n_per_class, int)])
    n_pos_kept = sum(len(a) for a in kept[1])
    n_neg_kept = sum(len(a) for a in kept[-1])
    info = {
        "delta": delta,
        "delta_quantiles_abs_m": {q: float(np.quantile(np.abs(mc), q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        "calibration_samples": n_calib,
        "n_drawn": n_drawn,
        "acceptance_rate": n_kept / n_drawn,
        "positive_fraction_among_kept": n_pos_kept / max(1, n_pos_kept + n_neg_kept),
        "positive_fraction_all_calibration": float(np.mean(mc > 0)),
    }
    return X, y, V, O, info


def load_magic_raw(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """magic04.data: 19,020 rows x 11 columns (10 Hillas features + g/h). g -> +1 (gamma), h -> -1 (hadron)."""
    feats, labels = [], []
    with open(path, "r", encoding="ascii") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) != 11:
                raise ValueError(f"bad row in {path}: {line!r}")
            feats.append([float(v) for v in parts[:10]])
            labels.append(parts[10])
    X = np.asarray(feats, dtype=np.float64)
    lab = np.asarray(labels)
    if not set(np.unique(lab)) <= {"g", "h"}:
        raise ValueError("unexpected labels in magic04.data")
    y = np.where(lab == "g", 1, -1).astype(int)
    return X, y


# ----------------------------------------------------------------------------- build / load
def processed_dir(cfg: dict, dataset: str, d: int) -> Path:
    return path_of(cfg, "processed") / f"{dataset}_d{d}"


def build_dataset(cfg: dict, dataset: str, d: int) -> dict:
    """Generate (or load) the raw pool/test set, fit the preprocessor on the pool, return arrays + meta.

    BLAS/OpenMP are pinned to one thread while building: multi-threaded LAPACK/BLAS (e.g. in the MAGIC PCA)
    can change summation order and hence the last bit of results, which would break bitwise reproducibility.
    """
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return _build_dataset(cfg, dataset, d)


def _build_dataset(cfg: dict, dataset: str, d: int) -> dict:
    dcfg = cfg["datasets"][dataset]
    meta: dict = {"dataset": dataset, "d": d}
    extra: dict = {}
    if dataset in ("hidden_manifold", "two_curves", "adhoc_zz"):
        n_pool = cfg["synthetic_pool_size"] // 2
        n_test = cfg["synthetic_test_size"] // 2
        gseed = int(dcfg["generator_seed"][d])
        meta["generator_seed"] = gseed
        if dataset == "hidden_manifold":
            X, y = generate_hidden_manifold(d, dcfg["manifold_dim"], 2 * (n_pool + n_test), gseed)
            meta.update(manifold_dim=dcfg["manifold_dim"], generator="qml-benchmarks hidden_manifold @95e5a07")
        elif dataset == "two_curves":
            X, y = generate_two_curves(d, dcfg["degree"], dcfg["offset"], dcfg["noise"], 2 * (n_pool + n_test), gseed)
            meta.update(degree=dcfg["degree"], offset=dcfg["offset"], noise=dcfg["noise"],
                        generator="qml-benchmarks two_curves @95e5a07")
        else:
            X, y, V, O, info = generate_adhoc(d, n_pool + n_test, gseed, reps=dcfg["zz_reps"],
                                              n_calib=dcfg["calibration_samples"])
            meta.update(info)
            meta["generator"] = "Havlicek ad-hoc ZZ, median-|m| margin, shared U_Phi"
            extra["adhoc_V"] = V
        split_rng = np.random.default_rng(np.random.SeedSequence([gseed, 99]))
        Xp_raw, yp, Xt_raw, yt = _split_balanced(X, y, n_pool, n_test, split_rng)
    elif dataset == "magic":
        from sklearn.model_selection import train_test_split
        raw_path = path_of(cfg, "raw") / dcfg["file"]
        X, y = load_magic_raw(raw_path)
        meta.update(raw_file=str(raw_path.relative_to(PROJECT_ROOT)), raw_sha256=sha256_file(raw_path),
                    n_rows=int(X.shape[0]), n_gamma=int((y == 1).sum()), n_hadron=int((y == -1).sum()),
                    split_seed=dcfg["split_seed"], columns=MAGIC_COLUMNS)
        idx = np.arange(X.shape[0])
        pool_idx, test_idx = train_test_split(idx, test_size=dcfg["test_size"], stratify=y,
                                              random_state=dcfg["split_seed"], shuffle=True)
        pool_idx, test_idx = np.sort(pool_idx), np.sort(test_idx)
        Xp_raw, yp, Xt_raw, yt = X[pool_idx], y[pool_idx], X[test_idx], y[test_idx]
        extra["pool_indices"] = pool_idx.astype(np.int64)
        extra["test_indices"] = test_idx.astype(np.int64)
    else:
        raise KeyError(dataset)

    pre = Preprocessor(dataset=dataset, d=d, percentiles=tuple(cfg["preprocess"]["percentiles"]),
                       target_range=tuple(cfg["preprocess"]["target_range"]))
    pre.fit(Xp_raw)
    meta["preprocessor"] = pre.state()
    arrays = {
        "X_pool": pre.transform(Xp_raw), "y_pool": yp.astype(np.int64),
        "X_test": pre.transform(Xt_raw), "y_test": yt.astype(np.int64),
        "X_pool_raw": Xp_raw, "X_test_raw": Xt_raw,
    }
    meta["n_pool"] = int(len(yp))
    meta["n_test"] = int(len(yt))
    meta["pool_class_counts"] = {"+1": int((yp == 1).sum()), "-1": int((yp == -1).sum())}
    meta["test_class_counts"] = {"+1": int((yt == 1).sum()), "-1": int((yt == -1).sum())}
    arrays.update(extra)
    return {"arrays": arrays, "meta": meta}


def save_dataset(cfg: dict, dataset: str, d: int, built: dict) -> dict:
    out = processed_dir(cfg, dataset, d)
    out.mkdir(parents=True, exist_ok=True)
    sums = {}
    for name in built["arrays"]:
        p = out / f"{name}.npy"
        np.save(p, np.ascontiguousarray(built["arrays"][name]), allow_pickle=False)
        sums[name] = sha256_file(p)
    meta = dict(built["meta"])
    meta["array_sha256"] = sums
    with open(out / "meta.json", "w", encoding="utf-8") as fh:
        json.dump(to_jsonable(meta), fh, indent=1)
    return meta


def load_dataset(cfg: dict, dataset: str, d: int) -> dict:
    out = processed_dir(cfg, dataset, d)
    if not (out / "meta.json").exists():
        raise FileNotFoundError(f"{out} missing: run `python -m qlowdata.run --config ... --prepare` first")
    with open(out / "meta.json", "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    arr = {name: np.load(out / f"{name}.npy", allow_pickle=False) for name in meta["array_sha256"]}
    arr["meta"] = meta
    return arr


def dataset_fingerprint(cfg: dict, dataset: str, d: int) -> str:
    meta = load_dataset_meta(cfg, dataset, d)
    blob = json.dumps(meta["array_sha256"], sort_keys=True).encode()
    return __import__("hashlib").sha256(blob).hexdigest()[:12]


def load_dataset_meta(cfg: dict, dataset: str, d: int) -> dict:
    with open(processed_dir(cfg, dataset, d) / "meta.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- nested subsets
def class_permutations(cfg: dict, dataset: str, d: int, seed: int, y_pool: np.ndarray) -> dict:
    """Permute each class of the pool once per (dataset, d, seed) -- independent of the model."""
    rng = np.random.default_rng(subset_seedseq(cfg, dataset, d, seed))
    return {c: rng.permutation(np.flatnonzero(y_pool == c)) for c in (1, -1)}


def training_indices(perms: dict, N: int) -> np.ndarray:
    """Size-N training set = first N/2 of each class permutation (nested in N, identical for all models)."""
    if N % 2:
        raise ValueError("N must be even")
    h = N // 2
    if perms[1].size < h or perms[-1].size < h:
        raise ValueError(f"pool too small for N={N}")
    return np.concatenate([perms[1][:h], perms[-1][:h]])


def random_labels(cfg: dict, dataset: str, d: int, seed: int, N: int, y: np.ndarray) -> np.ndarray:
    """Random training labels for the random-label test (depends on (dataset, d, seed, N), never on the model).

    "Decorrelated" scheme (chosen 2026-10-16): within each true class, a random half of the points gets +1 and the
    other half -1. The labels stay balanced and random, and agree with the true labels on exactly 50% of the points
    (a plain permutation agrees on 37.5-75% at N = 16, depending on the seed).
    """
    from .utils import TAG_RANDOM_LABELS, run_seedseq
    rng = np.random.default_rng(run_seedseq(cfg, dataset, d, seed, N, TAG_RANDOM_LABELS))
    y = np.asarray(y)
    scheme = cfg["grid"].get("random_labels", "decorrelated")
    if scheme == "permutation":                 # plain permutation (used in the first smoke run only)
        return rng.permutation(y)
    if scheme != "decorrelated":
        raise ValueError(f"unknown random_labels scheme {scheme!r}")
    out = np.empty_like(y)
    for c in (1, -1):
        idx = np.flatnonzero(y == c)
        if idx.size % 2:
            raise ValueError("decorrelated random labels need an even number of points per class")
        flip = rng.permutation(idx.size)
        out[idx[flip[: idx.size // 2]]] = 1
        out[idx[flip[idx.size // 2:]]] = -1
    return out
