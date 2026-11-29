"""Shared helpers: project paths, config loading/hashing, seeds, provenance."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import yaml

# QLOWDATA_ROOT lets a copy of the package (e.g. a candidate version under .sync/) use the project's data and results
PROJECT_ROOT = Path(os.environ["QLOWDATA_ROOT"]).resolve() if os.environ.get("QLOWDATA_ROOT") else Path(__file__).resolve().parents[2]

MODELS = [
    "QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "VQC-L1", "VQC-L4",
    "RBF-SVM", "RBF-KRR", "GBDT", "MLP", "LogReg",
]
# Registered follow-ups R2 and R6 (DECISIONS.md #39) append their models to the END of the registry, so the
# seed streams of the 11 Tier 1 models (MODEL_ID 0-10) do not shift. MODELS stays the Tier 1 list used by the
# Tier 1 analysis.
EXTRA_MODELS = ["VQC-ZZ-L4", "VQC-L1-AllZ"]
ALL_MODELS = MODELS + EXTRA_MODELS
MODEL_ID = {m: i for i, m in enumerate(ALL_MODELS)}
QUANTUM_MODELS = MODELS[:6]
KERNEL_MODELS = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"]

# Tags appended to seed sequences for streams that are not model-specific.
TAG_FOLDS = 1_000
TAG_RANDOM_LABELS = 2_000
TAG_GEOMETRIC = 3_000
TAG_H2_SAMPLE = 4_000
TAG_SHOTS = 39_003        # R3 finite-shot Gram estimates (DECISIONS.md #39)
TAG_R4_POOL = 39_004      # R4 width-matching sample of unlabelled pool points (DECISIONS.md #39)

TRACKED_PACKAGES = [
    "numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "joblib", "torch",
    "pennylane", "pennylane_lightning", "matplotlib", "pyyaml", "pytest", "jax",
]


BUDGET_FILE = "compute_budget.yaml"


def load_config(path: str | os.PathLike) -> dict:
    """Load a config; a compute-budget amendment next to it (configs/compute_budget.yaml) is attached as
    cfg['_budget']. Keys starting with '_' are not part of the config hash."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg["_config_path"] = str(path.relative_to(PROJECT_ROOT)) if path.is_relative_to(PROJECT_ROOT) else str(path)
    bpath = path.parent / BUDGET_FILE
    if bpath.exists():
        with open(bpath, "r", encoding="utf-8") as fh:
            cfg["_budget"] = yaml.safe_load(fh) or {}
    return cfg


# ----------------------------------------------------------------------------- compute budget (DECISIONS.md #35)
def budget_caps(cfg: dict) -> list[dict]:
    """Caps of the compute-budget amendment: [{'models': [...], 'd': [...], 'max_N': int}, ...] (empty if none)."""
    return [dict(c) for c in ((cfg.get("_budget") or {}).get("caps") or [])]


def cap_max_N(caps: list[dict], model: str, d: int) -> int | None:
    """Largest N allowed for (model, d) under the caps; None = no cap."""
    out = None
    for c in caps:
        if str(model) in c["models"] and int(d) in [int(x) for x in c["d"]]:
            out = int(c["max_N"]) if out is None else min(out, int(c["max_N"]))
    return out


def in_caps(caps: list[dict], model: str, d: int, N: int) -> bool:
    m = cap_max_N(caps, model, d)
    return m is None or int(N) <= m


def without_budget(cfg: dict) -> dict:
    """The preregistered design without the amendment (--no-budget)."""
    return {k: v for k, v in cfg.items() if k != "_budget"}


def _canonical(obj):
    if isinstance(obj, dict):
        return {str(k): _canonical(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0])) if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_canonical(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def config_hash(cfg: dict) -> str:
    blob = json.dumps(_canonical(cfg), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def path_of(cfg: dict, key: str) -> Path:
    p = PROJECT_ROOT / cfg["paths"][key]
    p.mkdir(parents=True, exist_ok=True)
    return p


# ----------------------------------------------------------------------------- seeds
def subset_seedseq(cfg: dict, dataset: str, d: int, seed: int) -> np.random.SeedSequence:
    """SeedSequence([base, dataset_id, d, seed]) -- training subsets (model independent)."""
    return np.random.SeedSequence([cfg["base_seed"], cfg["datasets"][dataset]["id"], d, seed])


def run_seedseq(cfg: dict, dataset: str, d: int, seed: int, N: int, *extra: int) -> np.random.SeedSequence:
    """SeedSequence([base, dataset_id, d, seed, N, *extra]) -- inits ([model_id, config_id]) and folds."""
    return np.random.SeedSequence([cfg["base_seed"], cfg["datasets"][dataset]["id"], d, seed, N, *[int(e) for e in extra]])


def seed_int(ss: np.random.SeedSequence) -> int:
    """A 31-bit integer seed derived from a SeedSequence (for sklearn / torch)."""
    return int(ss.generate_state(1, dtype=np.uint32)[0] & 0x7FFFFFFF)


# ----------------------------------------------------------------------------- provenance
def package_versions() -> dict:
    import qlowdata
    out = {"python": sys.version.split()[0], "platform": platform.platform(), "jax_hidden_from_pennylane": qlowdata.JAX_BLOCKED}
    for name in TRACKED_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _git_head_from_files() -> str | None:
    """Read HEAD from .git without the git executable (works even where git is not on PATH)."""
    g = PROJECT_ROOT / ".git"
    try:
        head = (g / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(" ", 1)[1].strip()
        if (g / ref).exists():
            return (g / ref).read_text(encoding="utf-8").strip()
        packed = g / "packed-refs"
        if packed.exists():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0]
    except OSError:
        pass
    return None


def git_commit() -> str:
    """HEAD commit (+ '-dirty' if tracked files differ). Falls back to reading .git when git is unavailable."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10)
        if res.returncode == 0:
            dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT,
                                   capture_output=True, text=True, timeout=10).stdout.strip()
            return res.stdout.strip() + ("-dirty" if dirty else "")
    except (OSError, subprocess.SubprocessError):
        pass
    sha = _git_head_from_files()
    return (sha + "-unverified") if sha else "nogit"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if not np.isfinite(f) else f
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def limit_threads(n: int = 1) -> None:
    """Pin BLAS/OpenMP/torch to n threads inside a worker."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n)
    except Exception:  # pragma: no cover
        pass
    import torch
    torch.set_num_threads(n)
