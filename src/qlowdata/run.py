"""Entry point.

    python -m qlowdata.run --config configs/tier1.yaml [--smoke] [--prepare-only] [--timing] [--geometric] [--h2]

Steps: prepare data (+ checksums) and statevector caches -> run every (dataset, d, seed, model) task in parallel
(joblib/loky), skipping run keys that already exist (resumable) -> one parquet part file + one JSON per run.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .utils import (MODEL_ID, MODELS, PROJECT_ROOT, TAG_GEOMETRIC, budget_caps, config_hash, git_commit, in_caps,
                    limit_threads, load_config, package_versions, path_of, sha256_file, subset_seedseq, to_jsonable,
                    without_budget)

# ----------------------------------------------------------------------------- record schema
KEY_COLS = ["dataset", "d", "N", "seed", "model", "L", "label_mode"]
HP_COLS = ["hp_gamma", "hp_C", "hp_alpha", "hp_rbf_c", "hp_lr", "hp_weight_decay", "hp_max_depth",
           "hp_learning_rate", "hp_max_iter", "hp_min_samples_leaf"]
NUM_COLS = [
    "selected_config_id", "cv_auc_selected", "n_configs_evaluated", "k_folds", "n_params", "threshold",
    "train_auc", "test_auc", "train_acc", "test_acc", "train_bacc", "test_bacc", "gap_auc", "gap_acc", "gap_bacc", "train_acc_t0", "test_acc_t0",
    "train_logloss", "test_logloss", "train_mse", "test_mse",
    "wall_time_tuning_s", "wall_time_fit_s", "wall_time_diag_s",
    "sim_circuits_tuning", "sim_circuits_final", "hw_circuits_tuning", "hw_circuits_final",
    "final_train_loss", "vqc_grad_var_init", "vqc_grad_theta0_init", "vqc_grad_norm_init", "a_final", "b_final",
    "n_support", "gamma_rbf", "mlp_width", "n_iter",
    "kdiag_offdiag_mean", "kdiag_offdiag_var", "kdiag_kta",
    *[f"kdiag_eig_{i:02d}" for i in range(1, 21)],
    "kdiag_sK_sel", "kdiag_sqrt_sK_over_N_sel", "kdiag_sK_ref", "kdiag_sqrt_sK_over_N_ref",
    "kdiag_sK_alpha_sel", "kdiag_sK_alpha_ref",
    "n_test",
]
BOOL_COLS = ["failed_run"]
META_COLS = ["run_id", "config_hash", "git_commit", "timestamp_utc", "data_fingerprint"]


def arrow_schema():
    import pyarrow as pa
    fields = [pa.field("dataset", pa.string()), pa.field("d", pa.int64()), pa.field("N", pa.int64()),
              pa.field("seed", pa.int64()), pa.field("model", pa.string()), pa.field("L", pa.float64()),
              pa.field("label_mode", pa.string())]
    fields += [pa.field(c, pa.float64()) for c in HP_COLS + NUM_COLS]
    fields += [pa.field(c, pa.bool_()) for c in BOOL_COLS]
    fields += [pa.field(c, pa.string()) for c in META_COLS]
    return pa.schema(fields)


def run_key(dataset, d, N, seed, model, label_mode) -> str:
    return f"{dataset}__d{d}__{model}__N{N}__s{seed}__{label_mode}"


def results_root(cfg: dict, smoke: bool) -> Path:
    root = path_of(cfg, "results") / ("smoke" if smoke else cfg.get("results_subdir", "tier1"))
    if str(cfg.get("experiment", "")).startswith("r39"):
        # registered follow-ups (DECISIONS.md #39) write only below results/r39; Tier 1 outputs are never touched
        r39 = (PROJECT_ROOT / "results" / "r39").resolve()
        if not root.resolve().is_relative_to(r39):
            raise SystemExit(f"r39 config {cfg.get('_config_path')} would write to {root}, outside {r39}")
    (root / "runs.parquet").mkdir(parents=True, exist_ok=True)
    (root / "runs_json").mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(parents=True, exist_ok=True)
    return root


def existing_keys(root: Path) -> set:
    return {p.stem for p in (root / "runs.parquet").glob("*.parquet")}


def _num(v):
    if v is None:
        return np.nan
    if isinstance(v, (bool, np.bool_)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def write_record(root: Path, key_vals: dict, row: dict, details: dict, meta: dict, full_cfg: dict) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    rec = {**key_vals}
    rec["L"] = _num(rec["L"])
    for c in HP_COLS + NUM_COLS:
        rec[c] = _num(row.get(c))
    for c in BOOL_COLS:
        rec[c] = bool(row.get(c, False))
    for c in META_COLS:
        rec[c] = str(meta[c])
    key = run_key(*(key_vals[k] for k in ("dataset", "d", "N", "seed", "model", "label_mode")))
    table = pa.Table.from_pylist([rec], schema=arrow_schema())
    # JSON first, parquet last: the parquet part file is the "run complete" marker used for resuming.
    jpath = root / "runs_json" / f"{key}.json"
    tmpj = jpath.with_suffix(".json.tmp")
    with open(tmpj, "w", encoding="utf-8") as fh:
        json.dump(to_jsonable({"key": key_vals, "record": rec, "row_all": row, "details": details,
                               "meta": meta, "config": {k: v for k, v in full_cfg.items() if not k.startswith("_")},
                               "config_path": full_cfg.get("_config_path")}), fh)
    tmpj.replace(jpath)
    ppath = root / "runs.parquet" / f"{key}.parquet"
    tmpp = ppath.with_suffix(".parquet.tmp")
    pq.write_table(table, tmpp)
    tmpp.replace(ppath)


def load_record(root: Path, key: str) -> dict:
    with open(root / "runs_json" / f"{key}.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


# ----------------------------------------------------------------------------- prepare
def prepare(cfg: dict, datasets, ds, rebuild: bool = False, log=print) -> None:
    from .data import build_dataset, dataset_fingerprint, load_dataset, processed_dir, save_dataset
    from .embeddings import statevectors, statevectors_lightning
    from .kernels import StateCache

    lines = []
    raw_root = path_of(cfg, "raw")
    for p in sorted(raw_root.rglob("*")):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(PROJECT_ROOT).as_posix()}")
    for p in sorted((PROJECT_ROOT / "vendor").rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            lines.append(f"{sha256_file(p)}  {p.relative_to(PROJECT_ROOT).as_posix()}")
    for dataset in datasets:
        for d in ds:
            out = processed_dir(cfg, dataset, d)
            if rebuild or not (out / "meta.json").exists():
                t = time.perf_counter()
                meta = save_dataset(cfg, dataset, d, build_dataset(cfg, dataset, d))
                extra = f" Delta={meta['delta']:.4f} acceptance={meta['acceptance_rate']:.3f}" if dataset == "adhoc_zz" else ""
                log(f"[prepare] built {dataset} d={d}: pool {meta['pool_class_counts']} test {meta['test_class_counts']}"
                    f"{extra} ({time.perf_counter() - t:.1f}s)")
    for p in sorted(path_of(cfg, "processed").rglob("*")):
        if p.is_file():
            lines.append(f"{sha256_file(p)}  {p.relative_to(PROJECT_ROOT).as_posix()}")
    sums_path = PROJECT_ROOT / cfg["paths"].get("checksums", "data/CHECKSUMS.sha256")
    sums_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + "\n"
    old_content = sums_path.read_text(encoding="utf-8").replace("\r\n", "\n") if sums_path.exists() else None
    # compare sorted lines: path sorting differs between Windows and Linux file systems (DECISIONS.md #38)
    if old_content is None or sorted(old_content.splitlines()) != sorted(lines):
        sums_path.write_text(content, encoding="utf-8")
        log(f"[prepare] wrote {sums_path.relative_to(PROJECT_ROOT).as_posix()} ({len(lines)} files)")
    else:
        log(f"[prepare] {sums_path.relative_to(PROJECT_ROOT).as_posix()} unchanged ({len(lines)} files)")

    from threadpoolctl import threadpool_limits
    cache = StateCache(cfg)
    for dataset in datasets:
        for d in ds:
            data = load_dataset(cfg, dataset, d)
            fp = dataset_fingerprint(cfg, dataset, d)
            t = time.perf_counter()
            with threadpool_limits(limits=1):   # same arithmetic as the single-threaded workers
                for kind in ("zz", "angle"):
                    for g in state_gammas(cfg, dataset, d, kind):
                        for split in ("pool", "test"):
                            cache.get(data, dataset, d, kind, g, split, fp, build=True)
            # cross-check a few states against lightning.qubit
            Xc = data["X_pool"][:3]
            err = max(np.max(np.abs(statevectors(k, Xc, 1.0) - statevectors_lightning(k, Xc, 1.0))) for k in ("zz", "angle"))
            if err > 1e-10:
                raise RuntimeError(f"default.qubit vs lightning.qubit mismatch {err:.2e} on {dataset} d={d}")
            log(f"[prepare] statevector cache {dataset} d={d} ready ({time.perf_counter() - t:.1f}s), "
                f"lightning cross-check max|diff|={err:.1e}")


def state_gammas(cfg: dict, dataset: str, d: int, kind: str) -> list[float]:
    """Bandwidths whose statevectors the runs of this config read: the gamma grid, or the R4 width-matched
    bandwidths of the panel (DECISIONS.md #39)."""
    wm = cfg["tuning"].get("width_matched")
    if wm is not None:
        return [float(g) for g in wm["bandwidths"][dataset][int(d)][kind]]
    return [float(g) for g in cfg["tuning"]["grids"]["gamma"]]


# ----------------------------------------------------------------------------- work units
# A unit is one (dataset, d, seed, model, N): the true-label run plus, at N in random_label_N, the random-label run
# (which reuses the configuration selected on the true labels). Units are independent, so several processes (CPU
# workers and one GPU process) can share the grid. A unit is claimed by atomically creating
# <results>/claims/<unit>.claim; a run is finished when its parquet part file exists.
def unit_key(dataset, d, seed, model, N) -> str:
    return f"{dataset}__d{d}__{model}__N{N}__s{seed}"


def unit_run_keys(unit, rl_Ns) -> list[str]:
    dataset, d, seed, model, N = unit
    return [run_key(dataset, d, N, seed, model, lm) for lm in (("true", "random") if N in rl_Ns else ("true",))]


def claims_dir(root: Path) -> Path:
    p = Path(root) / "claims"
    p.mkdir(parents=True, exist_ok=True)
    return p


def try_claim(root: Path, ukey: str, role: str) -> bool:
    path = claims_dir(root) / f"{ukey}.claim"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, f"{role} pid={os.getpid()} {_dt.datetime.now().isoformat(timespec='seconds')}".encode())
    os.close(fd)
    return True


def clear_claims(root: Path) -> int:
    """Remove every claim (call only when no experiment process is running)."""
    n = 0
    for p in claims_dir(root).glob("*.claim"):
        p.unlink()
        n += 1
    return n


def est_cost(model: str, d: int, N: int) -> float:
    """Rough relative cost of a unit (only used to order work)."""
    w = {"VQC-L4": 1.0, "VQC-ZZ-L4": 1.0, "VQC-L1": 0.3, "VQC-L1-AllZ": 0.3, "MLP": 0.01, "GBDT": 0.005}.get(model, 0.0005)
    if model.startswith("VQC"):
        w *= 1.0 if d == 8 else 0.1
    return w * (N + 64)


def run_unit(cfg: dict, dataset: str, d: int, seed: int, model: str, N: int, rl_Ns, root_str: str, smoke: bool,
             role: str = "cpu", claim: bool = True):
    limit_threads(1)
    from .data import class_permutations, dataset_fingerprint, load_dataset, random_labels, training_indices
    from .kernels import StateCache
    from .tuning import RunContext, model_L, tune_and_fit

    root = Path(root_str)
    keys = unit_run_keys((dataset, d, seed, model, N), rl_Ns)
    if all((root / "runs.parquet" / f"{k}.parquet").exists() for k in keys):
        return {"skipped": "done"}
    if claim and not try_claim(root, unit_key(dataset, d, seed, model, N), role):
        return {"skipped": "claimed"}
    t_unit = time.perf_counter()
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp, build=False)
    idx = training_indices(class_permutations(cfg, dataset, d, seed, data["y_pool"]), N)
    base = dict(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=data["X_pool"][idx],
                y_train=data["y_pool"][idx], X_test=data["X_test"], y_test=data["y_test"], train_idx=idx,
                state_getter=getter)
    chash = config_hash(cfg)
    commit, versions = _provenance()
    n_new = 0
    test_auc = None
    for key in keys:
        if (root / "runs.parquet" / f"{key}.parquet").exists():
            continue
        label_mode = "random" if key.endswith("__random") else "true"
        if label_mode == "true":
            res = tune_and_fit(RunContext(**base), model)
        else:
            sel_id = int(load_record(root, keys[0])["record"]["selected_config_id"])
            y_rand = random_labels(cfg, dataset, d, seed, N, base["y_train"])
            res = tune_and_fit(RunContext(**{**base, "y_train": y_rand}), model, fixed_config_id=sel_id)
        res["row"]["n_test"] = len(data["y_test"])
        key_vals = {"dataset": dataset, "d": d, "N": N, "seed": seed, "model": model, "L": model_L(model),
                    "label_mode": label_mode}
        is_vqc = model.startswith("VQC")
        meta = {"run_id": key, "config_hash": chash, "git_commit": commit,
                "timestamp_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
                "data_fingerprint": fp, "package_versions": versions,
                "subset_seedseq_entropy": [cfg["base_seed"], cfg["datasets"][dataset]["id"], d, seed],
                "model_id": MODEL_ID[model], "smoke": smoke, "worker_role": role,
                "vqc_device": os.environ.get("QLOWDATA_VQC_DEVICE", "cpu") if is_vqc else None,
                "vqc_max_amplitudes": os.environ.get("QLOWDATA_VQC_MAX_AMPLITUDES") if is_vqc else None,
                "experiment": cfg.get("experiment"), "finite_shots": cfg.get("finite_shots")}
        if meta["vqc_device"] not in (None, "cpu"):
            import torch
            meta["vqc_gpu_name"] = torch.cuda.get_device_name(0)
        write_record(root, key_vals, res["row"], res["details"], meta, cfg)
        n_new += 1
        if label_mode == "true":
            test_auc = float(res["row"].get("test_auc", np.nan))
    return {"unit": (dataset, d, seed, model, N), "new_runs": n_new, "seconds": time.perf_counter() - t_unit,
            "test_auc": test_auc if test_auc is not None else 0.5}


_PROV: dict = {}


def _provenance(ttl_s: float = 600.0):
    """(git commit, package versions), cached per worker process for ttl_s: on Windows, two git subprocesses and
    13 package-metadata lookups per unit cost more than a small kernel run. The commit (with its -dirty check) is
    re-read every ttl_s."""
    now = time.monotonic()
    if not _PROV or now - _PROV["t"] > ttl_s:
        _PROV.update(t=now, commit=git_commit(), versions=package_versions())
    return _PROV["commit"], _PROV["versions"]


def _safe_unit(*args, **kwargs):
    try:
        return run_unit(*args, **kwargs)
    except Exception as exc:  # report, never kill the whole grid
        # keep the claim (the unit is not retried in this session) but mark it failed, so that the run-time
        # watchdog of qlowdata.guard does not count it as a unit that is still running
        try:
            dataset, d, seed, model, N = args[1:6]
            claim = claims_dir(Path(args[7])) / f"{unit_key(dataset, d, seed, model, N)}.claim"
            if claim.exists():
                claim.write_text(f"failed {kwargs.get('role', 'cpu')} pid={os.getpid()} "
                                 f"{_dt.datetime.now().isoformat(timespec='seconds')}", encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
        return {"unit": args[1:6], "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"}


TASK_COST_ORDER = {"VQC-L4": 0, "VQC-ZZ-L4": 0, "VQC-L1": 1, "VQC-L1-AllZ": 1, "MLP": 2, "GBDT": 3, "QSVM-ZZ": 4,
                   "QKRR-ZZ": 5, "QSVM-Angle": 6, "QKRR-Angle": 7, "RBF-SVM": 8, "RBF-KRR": 9, "LogReg": 10}


def grid_from_cfg(cfg: dict, smoke: bool, runtime_caps: list | None = None) -> dict:
    """The grid to schedule. 'caps' = caps written in the config's grid (part of the design and of its hash), the
    compute-budget caps (configs/compute_budget.yaml, DECISIONS.md #35; main grid only) and runtime caps (the
    registered R2 fallback of DECISIONS.md #39, --cap-d8). Optional grid keys (DECISIONS.md #39): 'panels'
    (list of [dataset, d]; default every dataset x d) and 'gpu_reserved' ({d: [...], min_N: n})."""
    g = cfg["smoke"] if smoke else cfg["grid"]
    caps = [dict(c) for c in (cfg["grid"].get("caps") or [])] + ([] if smoke else budget_caps(cfg)) + list(runtime_caps or [])
    panels = g.get("panels", cfg["grid"].get("panels") if not smoke else None)
    return {"datasets": list(g["datasets"]), "d": list(g["d"]), "N": list(g["N"]), "seeds": int(g["seeds"]),
            "models": list(cfg["grid"]["models"]), "random_label_N": list(g["random_label_N"]),
            "caps": caps, "panels": [(str(p[0]), int(p[1])) for p in panels] if panels else None,
            "gpu_reserved": cfg["grid"].get("gpu_reserved"), "seed_list": None, "N_only": None}


def gpu_reserved(unit, grid: dict | None = None) -> bool:
    """Units left to the GPU process in hybrid mode: VQC at d = 8 at the largest N the grid allows for that model
    (N = 1024 in the preregistered grid, 5-7 h each on a CPU worker; N = 512 under the compute budget, #35).
    A config can name them instead (grid.gpu_reserved = {d: [8], min_N: 256}, DECISIONS.md #39)."""
    dataset, d, seed, model, N = unit
    spec = (grid or {}).get("gpu_reserved")
    if spec:
        return model.startswith("VQC") and int(d) in [int(x) for x in spec["d"]] and int(N) >= int(spec["min_N"])
    if not model.startswith("VQC") or d != 8:
        return False
    caps = (grid or {}).get("caps", [])
    top = max(n for n in ((grid or {}).get("N") or [1024]) if in_caps(caps, model, d, n))
    return N == top


def all_units(grid: dict) -> list[tuple]:
    """Every unit of the scheduled grid (caps applied), before the per-process filters."""
    panels = grid.get("panels") or [(ds, d) for ds in grid["datasets"] for d in grid["d"]]
    return [(ds, d, s, m, N) for m in grid["models"] for ds, d in panels
            for s in range(grid["seeds"]) for N in grid["N"] if in_caps(grid.get("caps", []), m, d, N)]


def plan_units(grid: dict, role: str, reserve_gpu: bool, longest_first: bool = False) -> list[tuple]:
    """Ordered unit list for one process.

    cpu (alone)   : longest first (good packing on many workers)
    cpu (hybrid)  : cheapest first, skipping the GPU-reserved units -> meets the GPU process in the middle
    gpu           : VQC only; d = 8 before d = 4, largest N first (where the GPU gains most over the CPU)
    """
    units = all_units(grid)
    if grid.get("seed_list") is not None:
        units = [u for u in units if u[2] in grid["seed_list"]]
    if grid.get("N_only") is not None:
        units = [u for u in units if u[4] in grid["N_only"]]
    if grid.get("panel_only") is not None:
        units = [u for u in units if (u[0], u[1]) in grid["panel_only"]]
    if role == "gpu":
        units = [u for u in units if u[3].startswith("VQC")]
        return sorted(units, key=lambda u: (-u[1], -u[4], TASK_COST_ORDER[u[3]], u[2], u[0]))
    if reserve_gpu:
        units = [u for u in units if not gpu_reserved(u, grid)]
        sign = -1.0 if longest_first else 1.0
        return sorted(units, key=lambda u: (sign * est_cost(u[3], u[1], u[4]), u[2], u[0]))
    return sorted(units, key=lambda u: (-est_cost(u[3], u[1], u[4]), u[2], u[0]))


def check_config_hash(root: Path, cfg: dict, allow_mixed: bool) -> None:
    if allow_mixed or not existing_keys(root):
        return
    import pyarrow.dataset as pads
    chash = config_hash(cfg)
    hashes = set(pads.dataset(root / "runs.parquet", format="parquet").to_table(columns=["config_hash"])
                 .column("config_hash").to_pylist())
    if hashes - {chash}:
        raise SystemExit(f"Existing results in {root} were produced with config hash(es) {hashes - {chash}} "
                         f"!= current {chash}. Use a fresh results folder or pass --allow-mixed-config.")


def run_grid(cfg: dict, smoke: bool, n_jobs: int, log=print, allow_mixed: bool = False, models=None,
             role: str = "cpu", reserve_gpu: bool = False, runtime_caps=None, seeds=None, Ns=None, panels=None,
             guard: dict | None = None, longest_first: bool = False) -> None:
    """guard (DECISIONS.md #39): None = no operational stop rules (Tier 1 behaviour); otherwise kwargs of
    qlowdata.guard.StopRules (ref_path, stop_file, ...)."""
    grid = grid_from_cfg(cfg, smoke, runtime_caps)
    grid["seed_list"] = list(seeds) if seeds is not None else None
    grid["N_only"] = list(Ns) if Ns is not None else None
    grid["panel_only"] = [tuple(p) for p in panels] if panels is not None else None
    if models:
        unknown = set(models) - set(grid["models"])
        if unknown:
            raise SystemExit(f"unknown models: {sorted(unknown)}")
        grid["models"] = [m for m in grid["models"] if m in models]
    root = results_root(cfg, smoke)
    check_config_hash(root, cfg, allow_mixed)
    done = existing_keys(root)
    rl = grid["random_label_N"]
    units = [u for u in plan_units(grid, role, reserve_gpu, longest_first) if not all(k in done for k in unit_run_keys(u, rl))]
    grid_keys = {k for u in all_units(grid) for k in unit_run_keys(u, rl)}
    total_runs = len(grid_keys)
    for c in grid.get("caps", []):
        log(f"[budget] cap: {', '.join(c['models'])} at d in {c['d']} only up to N = {c['max_N']}")
    if any(v is not None for v in (seeds, Ns, panels)):
        log(f"[{role}] this process is limited to seeds={seeds} N={Ns} panels={panels}")
    outside = done - grid_keys
    if outside:
        log(f"[budget] {len(outside)} finished runs lie outside the scheduled grid; kept on disk, not scheduled")
    log(f"[{role}] {len(units)} units to do in this process ({len(done & grid_keys)}/{total_runs} runs of the grid "
        f"already done); n_jobs={1 if role == 'gpu' else n_jobs}; reserve_gpu={reserve_gpu}; results -> {root}")
    rules = None
    if guard is not None:
        from .guard import StopRules
        rules = StopRules(root, role, log, **guard)
        rules.check()                       # a STOP request is honoured even when nothing is left to do
    if not units:
        return
    t0 = time.perf_counter()
    if rules is not None:
        rules.start_watchdog()
        log(f"[guard] operational stop rules on: > {100 * rules.max_fail_frac:.0f} % failed units (after "
            f"{rules.min_units}), a unit over max({rules.factor:g} x reference, {rules.floor_s / 60:.0f} min), "
            f"STOP file {rules.stop_file}")
    if role == "gpu":       # one process feeds the GPU (a second one does not add throughput)
        gen = (_safe_unit(cfg, *u, rl, str(root), smoke, role=role) for u in units)
    else:
        from joblib import Parallel, delayed
        gen = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered", verbose=0)(
            delayed(_safe_unit)(cfg, *u, rl, str(root), smoke, role=role) for u in units)
    n_seen = n_new_total = 0
    # progress = runs of the grid on disk: counted incrementally, re-read from disk at most every 2 min (listing
    # thousands of part files after every unit made the result loop, not the workers, the bottleneck)
    n_done, t_sync = len(done & grid_keys), time.monotonic()
    for res in gen:
        n_seen += 1
        if rules is not None:
            rules.record(res)
            rules.check(claims=False)
        if "error" in res:
            log(f"[{role}] ERROR {res['unit']}: {res['error']}")
        elif "skipped" not in res:
            n_new_total += res["new_runs"]
            n_done += res["new_runs"]
            if time.monotonic() - t_sync > 120:
                n_done, t_sync = len(existing_keys(root) & grid_keys), time.monotonic()
            ds, d, s, m, N = res["unit"]
            log(f"[{role}] {m:<11} {ds:<15} d={d} N={N:>4} seed={s:>2} +{res['new_runs']} runs in {res['seconds']:.0f}s"
                f" | {n_done}/{total_runs} runs done"
                f" | elapsed {(time.perf_counter() - t0) / 3600:.2f} h")
    log(f"[{role}] finished: {n_new_total} new runs in this process")


# ----------------------------------------------------------------------------- timing
def _time_point(cfg: dict, dataset: str, d: int, N: int, model: str) -> dict:
    limit_threads(1)
    from .data import class_permutations, dataset_fingerprint, load_dataset, training_indices
    from .kernels import StateCache
    from .tuning import RunContext, tune_and_fit
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp, build=False)
    idx = training_indices(class_permutations(cfg, dataset, d, 0, data["y_pool"]), N)
    ctx = RunContext(cfg=cfg, dataset=dataset, d=d, seed=0, N=N, X_train=data["X_pool"][idx],
                     y_train=data["y_pool"][idx], X_test=data["X_test"], y_test=data["y_test"],
                     train_idx=idx, state_getter=getter)
    t = time.perf_counter()
    r = tune_and_fit(ctx, model)["row"]
    return {"dataset": dataset, "d": d, "N": N, "model": model, "total_s": time.perf_counter() - t,
            "tuning_s": r["wall_time_tuning_s"], "fit_s": r["wall_time_fit_s"], "test_auc": r["test_auc"]}


def run_timing(cfg: dict, n_jobs: int, log=print, dataset: str = "hidden_manifold") -> Path:
    """Time every model (full 12-config tuning + refit, one seed) at d=8 (N = 64, 256, 512) and d=4 (N = 512).

    Points run in parallel with the same n_jobs and 1 thread per worker as the real grid, so the times include
    the contention of a fully loaded machine."""
    import pandas as pd
    from joblib import Parallel, delayed
    root = path_of(cfg, "results") / "timing"
    root.mkdir(parents=True, exist_ok=True)
    points = [(d, N, m) for d, N in [(8, 512), (8, 256), (4, 512), (8, 64)] for m in cfg["grid"]["models"]]
    points.sort(key=lambda p: (TASK_COST_ORDER[p[2]], -p[0] * p[1]))
    rows = []
    gen = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator_unordered")(
        delayed(_time_point)(cfg, dataset, d, N, m) for d, N, m in points)
    for r in gen:
        rows.append(r)
        log(f"[timing] d={r['d']} N={r['N']:>4} {r['model']:<10} total {r['total_s']:8.1f}s "
            f"(tuning {r['tuning_s']:.1f}s, fit {r['fit_s']:.1f}s) test AUC {r['test_auc']:.3f}")
        pd.DataFrame(rows).to_csv(root / "timing.csv", index=False)
    est = estimate_full_run(cfg, pd.DataFrame(rows))
    est.to_csv(root / "full_run_estimate.csv", index=False)
    return root


def estimate_full_run(cfg: dict, timing) -> "pd.DataFrame":
    """Per-model t(N) = a + b N fitted on the d=8 timings; d=4 scaled by the measured d=4/d=8 ratio at N=512.
    Random-label runs: fit time + tuning/12 (one config) at N in random_label_N."""
    import pandas as pd
    g = cfg["grid"]
    out = []
    for model, df in timing.groupby("model"):
        d8 = df[df.d == 8].sort_values("N")
        A = np.vstack([np.ones(len(d8)), d8.N.values]).T
        coef_tot, *_ = np.linalg.lstsq(A, d8.total_s.values, rcond=None)
        coef_fit, *_ = np.linalg.lstsq(A, d8.fit_s.values, rcond=None)
        coef_tune, *_ = np.linalg.lstsq(A, d8.tuning_s.values, rcond=None)
        f = lambda c, n: max(float(c[0] + c[1] * n), 0.05)
        r512_8 = float(d8[d8.N == 512].total_s.iloc[0])
        r512_4 = df[(df.d == 4) & (df.N == 512)].total_s
        ratio4 = float(r512_4.iloc[0] / r512_8) if len(r512_4) else 1.0
        total = 0.0
        for d in g["d"]:
            sc = 1.0 if d == 8 else ratio4
            for N in g["N"]:
                total += sc * f(coef_tot, N)
                if N in g["random_label_N"]:
                    total += sc * (f(coef_fit, N) + f(coef_tune, N) / 12.0)
        # one task = (dataset, d, seed, model) runs all N sequentially; its d=8 length bounds the wall time
        task_d8 = sum(f(coef_tot, N) for N in g["N"])
        total *= len(g["datasets"]) * int(g["seeds"])
        out.append({"model": model, "cpu_hours": total / 3600.0, "d4_over_d8_ratio_at_512": ratio4,
                    "t512_d8_s": r512_8, "longest_task_hours": task_d8 / 3600.0})
    est = pd.DataFrame(out).sort_values("cpu_hours", ascending=False)
    tot = est.cpu_hours.sum()
    nj = cfg["runtime"]["n_jobs"]
    wall = max(tot / nj, est.longest_task_hours.max())
    est = pd.concat([est, pd.DataFrame([{"model": "TOTAL", "cpu_hours": tot},
                                        {"model": f"wall_hours_estimate_n_jobs_{nj}", "cpu_hours": wall}])])
    return est


# ----------------------------------------------------------------------------- geometric difference
def run_geometric(cfg: dict, datasets, ds, log=print) -> Path:
    import pandas as pd
    from .data import dataset_fingerprint, load_dataset
    from .kernels import StateCache, fidelity_gram, geometric_difference, rbf_gamma, rbf_gram

    rows = []
    gcfg = cfg["diagnostics"]["geometric"]
    for dataset in datasets:
        for d in ds:
            data = load_dataset(cfg, dataset, d)
            fp = dataset_fingerprint(cfg, dataset, d)
            cache = StateCache(cfg)
            rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], cfg["datasets"][dataset]["id"], d, TAG_GEOMETRIC]))
            idx = np.sort(rng.choice(len(data["y_pool"]), gcfg["n_points"], replace=False))
            X = data["X_pool"][idx]
            for c in cfg["tuning"]["grids"]["rbf_c"]:
                gr = rbf_gamma(c, X)
                KC = rbf_gram(X, None, gr)
                for kind in ("zz", "angle"):
                    for g in cfg["tuning"]["grids"]["gamma"]:
                        KQ = fidelity_gram(np.asarray(cache.get(data, dataset, d, kind, g, "pool", fp)[idx]))
                        for lam in gcfg["lambdas"]:
                            rows.append({"dataset": dataset, "d": d, "embedding": kind, "gamma": g, "rbf_c": c,
                                         "gamma_rbf": gr, "lambda": lam,
                                         "g_CQ": geometric_difference(KQ, KC, lam)})
            log(f"[geometric] {dataset} d={d} done")
    out = path_of(cfg, "results") / "tier1" / "geometric_difference.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def keep_awake() -> None:
    """On Windows, stop the PC from going to sleep while this process runs (released automatically on exit)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    except Exception:  # noqa: BLE001
        pass


# ----------------------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="qlowdata Tier 1 runner")
    ap.add_argument("--config", default="configs/tier1.yaml")
    ap.add_argument("--smoke", action="store_true", help="smoke grid (results/smoke)")
    ap.add_argument("--prepare-only", action="store_true")
    ap.add_argument("--rebuild-data", action="store_true", help="regenerate datasets even if present")
    ap.add_argument("--timing", action="store_true", help="time every model at N=512, d=8 and estimate the full run")
    ap.add_argument("--geometric", action="store_true", help="dataset-level geometric difference g_CQ")
    ap.add_argument("--h2", action="store_true", help="H2 fixed-hyperparameter KRR curves + eigenlearning theory")
    ap.add_argument("--n-jobs", type=int, default=None)
    ap.add_argument("--allow-mixed-config", action="store_true")
    ap.add_argument("--models", default=None, help="comma-separated subset of models for this process (e.g. VQC-L1,VQC-L4)")
    ap.add_argument("--vqc-device", default=None, choices=["cpu", "cuda"], help="device for VQC simulation (default cpu)")
    ap.add_argument("--vqc-max-amplitudes", type=int, default=None, help="VQC fit-stacking budget (rows x 2^d)")
    ap.add_argument("--role", default="cpu", choices=["cpu", "gpu"],
                    help="cpu: joblib worker pool (default); gpu: one process running VQC units on CUDA")
    ap.add_argument("--reserve-gpu", action="store_true",
                    help="cpu role in hybrid mode: cheapest units first, leave the largest VQC d=8 units to the GPU")
    ap.add_argument("--no-budget", action="store_true",
                    help="ignore configs/compute_budget.yaml and schedule the full preregistered grid")
    ap.add_argument("--clear-claims", action="store_true", help="remove unit claims left by stopped processes, then exit")
    # DECISIONS.md #39 (registered follow-ups R2-R6)
    ap.add_argument("--seeds", default=None, help="comma-separated seeds for this process (e.g. 0 for the R2 pilot)")
    ap.add_argument("--N", dest="Ns", default=None, help="comma-separated N values for this process")
    ap.add_argument("--panels", default=None, help="comma-separated dataset:d panels for this process")
    ap.add_argument("--cap-d8", type=int, default=None,
                    help="runtime cap: every model at d = 8 only up to this N (the registered R2 fallback)")
    ap.add_argument("--longest-first", action="store_true", help="with --reserve-gpu: longest units first (R2 pilot)")
    ap.add_argument("--guard", action="store_true", help="operational stop rules of DECISIONS.md #39 (qlowdata.guard)")
    ap.add_argument("--timing-ref", default=None, help="reference run times for stop rule 2 (JSON)")
    ap.add_argument("--stop-file", default=None, help="stop all work when this file exists")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    if args.no_budget:
        cfg = without_budget(cfg)
    runtime_caps = [{"models": list(cfg["grid"]["models"]), "d": [8], "max_N": int(args.cap_d8)}] if args.cap_d8 else []
    grid = grid_from_cfg(cfg, args.smoke, runtime_caps)
    if args.clear_claims:
        print(f"removed {clear_claims(results_root(cfg, args.smoke))} claim files")
        return
    if args.role == "gpu":
        args.vqc_device = "cuda"
        args.vqc_max_amplitudes = args.vqc_max_amplitudes or (1 << 20)
        if os.environ.get("QLOWDATA_GPU_ROLE_DEVICE") == "cpu":       # tests only: exercise the gpu role on a CPU
            args.vqc_device = "cpu"
    # runtime-only settings: exported so that joblib workers (spawned later) inherit them; not part of the config hash
    if args.vqc_device:
        os.environ["QLOWDATA_VQC_DEVICE"] = args.vqc_device
        if args.vqc_device == "cuda":
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.vqc_max_amplitudes:
        os.environ["QLOWDATA_VQC_MAX_AMPLITUDES"] = str(args.vqc_max_amplitudes)
    logdir = path_of(cfg, "results") / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    mode = ("timing" if args.timing else "prepare" if args.prepare_only else "geometric" if args.geometric
            else "h2" if args.h2 else "smoke" if args.smoke
            else str(cfg["experiment"]) if str(cfg.get("experiment", "")).startswith("r39") else "tier1") \
        + ("-gpu" if args.role == "gpu" else "")
    logfile = open(logdir / f"{mode}_{stamp}_{os.getpid()}.log", "a", encoding="utf-8")

    def log(msg):
        line = f"{_dt.datetime.now().strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    log(f"[qlowdata] config={cfg['_config_path']} hash={config_hash(cfg)} commit={git_commit()} mode={mode}")
    keep_awake()
    log(f"[qlowdata] versions={json.dumps(package_versions())}")
    if args.timing:
        all_ds = sorted(set(["hidden_manifold"]))
        prepare(cfg, all_ds, [4, 8], rebuild=args.rebuild_data, log=log)
        root = run_timing(cfg, args.n_jobs or cfg["runtime"]["n_jobs"], log=log)
        import pandas as pd
        log("[timing] full-run estimate:\n" + pd.read_csv(root / "full_run_estimate.csv").to_string(index=False))
        return
    prepare(cfg, grid["datasets"], grid["d"], rebuild=args.rebuild_data, log=log)
    if args.prepare_only:
        return
    if args.geometric:
        log(f"[geometric] wrote {run_geometric(cfg, grid['datasets'], grid['d'], log=log)}")
        return
    if args.h2:
        from .h2 import run_h2
        log(f"[h2] wrote {run_h2(cfg, args.n_jobs or cfg['runtime']['n_jobs'], log=log)}")
        return
    log(f"[qlowdata] VQC device={os.environ.get('QLOWDATA_VQC_DEVICE', 'cpu')} "
        f"max_amplitudes={os.environ.get('QLOWDATA_VQC_MAX_AMPLITUDES', cfg['runtime']['max_amplitudes_per_batch'])}"
        + (f" models={args.models}" if args.models else ""))
    if args.role == "gpu" and args.vqc_device == "cuda":
        import torch
        if not torch.cuda.is_available():
            log("[gpu] CUDA is not available; exiting")
            raise SystemExit(3)
        log(f"[gpu] {torch.cuda.get_device_name(0)}")
    split = lambda v, f: [f(x.strip()) for x in v.split(",") if x.strip()] if v else None
    panels = split(args.panels, lambda x: (x.split(":")[0], int(x.split(":")[1])))
    guard = ({"ref_path": args.timing_ref, "stop_file": args.stop_file} if args.guard else None)
    run_grid(cfg, args.smoke, args.n_jobs or cfg["runtime"]["n_jobs"], log=log, allow_mixed=args.allow_mixed_config,
             models=[m.strip() for m in args.models.split(",")] if args.models else None,
             role=args.role, reserve_gpu=args.reserve_gpu, runtime_caps=runtime_caps,
             seeds=split(args.seeds, int), Ns=split(args.Ns, int), panels=panels, guard=guard,
             longest_first=args.longest_first)
    log("[qlowdata] done")


if __name__ == "__main__":
    main()
