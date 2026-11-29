"""Registered follow-ups R2-R6 (DECISIONS.md #39): config generation, the R4 width-matching rule, the timing
reference for the operational stop rules, the R2 pilot projection and the status report.

    python -m qlowdata.r39 make-configs          # writes configs/r39/*.yaml (done once, committed)
    python -m qlowdata.r39 verify-r4             # recomputes the R4 bandwidths from the data; exit 1 if they differ
    python -m qlowdata.r39 timing-ref            # results/r39/timing_reference.json (Tier 1 medians + R2 pilot)
    python -m qlowdata.r39 project [--smoke]     # R2 pilot projection -> results/r39/r2_fallback.json
    python -m qlowdata.r39 status                # runs done / total, failures, ETA
"""
from __future__ import annotations

import argparse
import copy
import datetime as _dt
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np
import yaml

from .utils import PROJECT_ROOT, TAG_R4_POOL, config_hash, load_config

R39_DIR = "configs/r39"
RESULTS = PROJECT_ROOT / "results" / "r39"
STOP_FILE = RESULTS / "STOP"
TIMING_REF = RESULTS / "timing_reference.json"
FALLBACK_FILE = RESULTS / "r2_fallback.json"

N_GRID = [8, 16, 32, 64, 128, 256, 512, 1024]
ALL_DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]
KERNEL6 = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle", "RBF-SVM", "RBF-KRR"]
QKERNEL4 = ["QSVM-ZZ", "QSVM-Angle", "QKRR-ZZ", "QKRR-Angle"]
NON_VQC9 = KERNEL6 + ["GBDT", "MLP", "LogReg"]
SHOTS = [100, 1000, 10000]
R4_TARGETS = [0.9, 0.6, 0.3, 0.1]
R4_POINTS = 500
R2_THRESHOLD_H = 13.0
R2_FALLBACK_CAP = 256
CPU_WORKERS = 9

# experiment name -> config file (order = launch order of the CPU queue after the pilot)
EXPERIMENTS = {
    "r39_r2": "r2.yaml",
    "r39_r3_s100": "r3_s100.yaml", "r39_r3_s1000": "r3_s1000.yaml", "r39_r3_s10000": "r3_s10000.yaml",
    "r39_r4": "r4.yaml",
    "r39_r5_k1": "r5_k1.yaml", "r39_r5_k2": "r5_k2.yaml",
    "r39_r6": "r6.yaml",
}


# ============================================================================= R4 width matching
def r4_sample(cfg: dict, dataset: str, d: int):
    """500 unlabelled pool points, drawn once per panel with SeedSequence([base, dataset_id, d, TAG_R4_POOL])."""
    from .data import load_dataset
    data = load_dataset(cfg, dataset, d)
    rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], cfg["datasets"][dataset]["id"], d, TAG_R4_POOL]))
    idx = np.sort(rng.choice(len(data["y_pool"]), R4_POINTS, replace=False))
    return data["X_pool"][idx]


def median_offdiag(X: np.ndarray, family: str, bw: float, reps: int = 2) -> float:
    from .embeddings import statevectors
    from .kernels import fidelity_gram, rbf_gram
    if family == "rbf":
        K = rbf_gram(X, None, bw)
    else:
        K = fidelity_gram(statevectors(family, X, gamma=bw, reps=reps))
    iu = np.triu_indices(X.shape[0], 1)
    return float(np.median(K[iu]))


def match_width(X: np.ndarray, family: str, target: float, reps: int = 2) -> tuple[float, float]:
    """Smallest bandwidth with median off-diagonal kernel value = target: scan a log grid upwards to the first
    crossing (10 points per decade), then bisect in log-bandwidth (30 steps). Returns (raw bandwidth, achieved
    median)."""
    lo_e, hi_e, n = ((-6.0, 4.0, 101) if family == "rbf" else (-4.0, 2.0, 61))
    grid = 10.0 ** np.linspace(lo_e, hi_e, n)
    prev = None
    for b in grid:
        m = median_offdiag(X, family, b, reps)
        if m < target:
            if prev is None:
                raise RuntimeError(f"{family}: median already below {target} at the smallest bandwidth")
            a, c = math.log(prev), math.log(b)
            for _ in range(30):
                mid = 0.5 * (a + c)
                if median_offdiag(X, family, math.exp(mid), reps) < target:
                    c = mid
                else:
                    a = mid
            bw = math.exp(0.5 * (a + c))
            return bw, median_offdiag(X, family, bw, reps)
        prev = b
    raise RuntimeError(f"{family}: median never falls below {target}")


def round_sig(x: float, sig: int = 4) -> float:
    return float(f"{x:.{sig - 1}e}")


def r4_bandwidths(cfg: dict, panels, log=print) -> tuple[dict, list]:
    reps = cfg["embeddings"]["zz_reps"]
    out, rows = {}, []
    for dataset, d in panels:
        X = r4_sample(cfg, dataset, d)
        for fam in ("zz", "angle", "rbf"):
            vals = []
            for t in R4_TARGETS:
                raw, ach = match_width(X, fam, t, reps)
                r = round_sig(raw)
                vals.append(r)
                rows.append({"dataset": dataset, "d": d, "family": fam, "target": t, "bandwidth_raw": raw,
                             "bandwidth": r, "median_at_raw": ach, "median_at_rounded": median_offdiag(X, fam, r, reps)})
            out.setdefault(dataset, {}).setdefault(int(d), {})[fam] = vals
            log(f"[r4] {dataset} d={d} {fam}: {vals}")
    return out, rows


# ============================================================================= configs
HEADER = """# Registered follow-up {name} (DECISIONS.md #39). Generated by `python -m qlowdata.r39 make-configs` from
# configs/tier1.yaml; differences from Tier 1: {diff}
# Every value here is part of this config's own hash. Results go to {results}; no Tier 1 file is written.
"""


def _base(tier1: dict, name: str, results: str) -> dict:
    c = copy.deepcopy({k: v for k, v in tier1.items() if not k.startswith("_")})
    c["experiment"] = name
    c["results_subdir"] = "runs"
    c["paths"]["results"] = results
    c["grid"]["random_label_N"] = []
    c["grid"]["N"] = list(N_GRID)
    c["grid"]["seeds"] = 25
    c.pop("h2", None)
    return c


def make_configs(log=print) -> dict:
    tier1 = load_config("configs/tier1.yaml")
    out_dir = PROJECT_ROOT / R39_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    cfgs, diffs = {}, {}

    # R2: VQC-ZZ-L4, d = 4 on all four datasets, d = 8 on Ad-hoc ZZ (N <= 512)
    c = _base(tier1, "r39_r2", "results/r39/r2")
    c["grid"].update({"datasets": list(ALL_DATASETS), "d": [4, 8], "models": ["VQC-ZZ-L4"],
                      "panels": [[ds, 4] for ds in ["hidden_manifold", "two_curves", "magic", "adhoc_zz"]] + [["adhoc_zz", 8]],
                      "caps": [{"models": ["VQC-ZZ-L4"], "d": [8], "max_N": 512}],
                      "gpu_reserved": {"d": [8], "min_N": 256}})
    c["smoke"] = {"datasets": ["hidden_manifold"], "d": [4], "N": [8, 16], "seeds": 1, "random_label_N": [],
                  "panels": [["hidden_manifold", 4]]}
    cfgs["r2.yaml"], diffs["r2.yaml"] = c, ("model VQC-ZZ-L4 only; panels HM, TC, MAGIC, Ad-hoc at d = 4 and Ad-hoc "
                                            "at d = 8 (N <= 512); no random-label runs")

    # R3: finite-shot fidelity kernels
    for S in SHOTS:
        c = _base(tier1, f"r39_r3_s{S}", f"results/r39/r3_s{S}")
        c["finite_shots"] = int(S)
        c["grid"].update({"datasets": list(ALL_DATASETS), "d": [4, 8], "models": list(QKERNEL4)})
        c["smoke"] = {"datasets": ["two_curves"], "d": [4], "N": [16, 64], "seeds": 1, "random_label_N": []}
        cfgs[f"r3_s{S}.yaml"], diffs[f"r3_s{S}.yaml"] = c, (f"the 4 fidelity-kernel models with Gram entries "
                                                            f"estimated from {S} shots; no random-label runs")

    # R4: width-matched bandwidth grid (values computed from unlabelled pool points)
    c = _base(tier1, "r39_r4", "results/r39/r4")
    c["paths"]["cache"] = "data/r39/cache_r4"
    c["grid"].update({"datasets": list(ALL_DATASETS), "d": [4, 8], "models": list(KERNEL6)})
    panels = [(ds, d) for ds in ALL_DATASETS for d in (4, 8)]
    bws, rows = r4_bandwidths(tier1, panels, log=log)
    c["tuning"]["width_matched"] = {"targets": list(R4_TARGETS), "n_points": R4_POINTS, "C": [1.0, 10.0, 100.0],
                                    "alpha": [0.0001, 0.01, 1.0], "bandwidths": bws}
    c["smoke"] = {"datasets": ["two_curves"], "d": [4], "N": [16, 64], "seeds": 1, "random_label_N": []}
    cfgs["r4.yaml"], diffs["r4.yaml"] = c, ("the 6 kernel models on the width-matched grid (tuning.width_matched); "
                                            "own statevector cache; no random-label runs")
    import pandas as pd
    pd.DataFrame(rows).to_csv(out_dir / "r4_bandwidths.csv", index=False)

    # R5: two new generator instances of Hidden Manifold and Two Curves
    for k in (1, 2):
        c = _base(tier1, f"r39_r5_k{k}", f"results/r39/r5_k{k}")
        c["datasets"] = {name: copy.deepcopy(tier1["datasets"][name]) for name in ("hidden_manifold", "two_curves")}
        for name in c["datasets"]:
            c["datasets"][name]["generator_seed"] = {int(d): int(s) + 1000 * k
                                                     for d, s in tier1["datasets"][name]["generator_seed"].items()}
        c["paths"].update({"processed": f"data/r39/r5_k{k}/processed", "cache": f"data/r39/r5_k{k}/cache",
                           "checksums": f"data/r39/r5_k{k}/CHECKSUMS.sha256"})
        c["grid"].update({"datasets": ["hidden_manifold", "two_curves"], "d": [4, 8], "models": list(NON_VQC9)})
        c["smoke"] = {"datasets": ["hidden_manifold"], "d": [8], "N": [16, 64], "seeds": 1, "random_label_N": []}
        cfgs[f"r5_k{k}.yaml"], diffs[f"r5_k{k}.yaml"] = c, (f"Hidden Manifold and Two Curves with generator seed = Tier 1 "
                                                          f"seed + {1000 * k}; the 9 non-VQC models; own data, cache "
                                                          f"and checksum file; no random-label runs")

    # R6: VQC-L1 with the all-qubit readout, Two Curves d = 4
    c = _base(tier1, "r39_r6", "results/r39/r6")
    c["grid"].update({"datasets": ["two_curves"], "d": [4], "models": ["VQC-L1-AllZ"]})
    c["smoke"] = {"datasets": ["two_curves"], "d": [4], "N": [8, 16], "seeds": 1, "random_label_N": []}
    cfgs["r6.yaml"], diffs["r6.yaml"] = c, "model VQC-L1-AllZ only, Two Curves d = 4; no random-label runs"

    hashes = {}
    for fname, c in cfgs.items():
        text = HEADER.format(name=c["experiment"], diff=diffs[fname], results=c["paths"]["results"]) + "\n" + \
            yaml.safe_dump(c, sort_keys=False, default_flow_style=None, width=120)
        (out_dir / fname).write_text(text, encoding="utf-8")
        hashes[fname] = config_hash(load_config(f"{R39_DIR}/{fname}"))
        log(f"[configs] wrote {R39_DIR}/{fname} hash {hashes[fname]}")
    return hashes


def verify_r4(log=print, tol: float = 0.002) -> bool:
    """On this machine's data: the median off-diagonal kernel value of the 500 matching points at every
    configured R4 bandwidth equals its target within tol (the values were rounded to 4 significant digits)."""
    cfg = load_config(f"{R39_DIR}/r4.yaml")
    tier1 = load_config("configs/tier1.yaml")
    bws = cfg["tuning"]["width_matched"]["bandwidths"]
    ok, worst = True, 0.0
    for dataset, by_d in bws.items():
        for d, fams in by_d.items():
            X = r4_sample(tier1, dataset, int(d))
            for fam, vals in fams.items():
                for t, v in zip(R4_TARGETS, vals):
                    m = median_offdiag(X, fam, float(v), cfg["embeddings"]["zz_reps"])
                    worst = max(worst, abs(m - t))
                    if abs(m - t) > tol:
                        log(f"[verify-r4] MISMATCH {dataset} d={d} {fam}: bandwidth {v} gives median {m:.4f}, target {t}")
                        ok = False
    log(f"[verify-r4] {'OK' if ok else 'FAILED'}: R4 bandwidths give the target median kernel values on this "
        f"machine's data (max deviation {worst:.1e}, tolerance {tol:g})")
    return ok


# ============================================================================= timing reference
def tier1_medians() -> dict:
    import pandas as pd
    p = PROJECT_ROOT / "results" / "tier1" / "runs_all.parquet"
    if not p.exists():
        return {}
    t = pd.read_parquet(p, columns=["model", "d", "N", "label_mode", "wall_time_tuning_s", "wall_time_fit_s",
                                    "wall_time_diag_s"])
    t = t[t.label_mode == "true"]
    t = t.assign(w=t.wall_time_tuning_s + t.wall_time_fit_s + t.wall_time_diag_s.fillna(0.0))
    med = t.groupby(["model", "d", "N"]).w.median()
    return {f"{m}|{int(d)}|{int(N)}": float(v) for (m, d, N), v in med.items()}


def run_times(root: Path, model: str | None = None) -> list[dict]:
    """(d, N, device, seconds, seed, dataset) of the finished true-label runs in a results root."""
    out = []
    for p in sorted((root / "runs_json").glob("*__true.json")):
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        r, k, meta = j["record"], j["key"], j["meta"]
        if model and k["model"] != model:
            continue
        sec = sum(float(r.get(c) or 0.0) for c in ("wall_time_tuning_s", "wall_time_fit_s", "wall_time_diag_s"))
        dev = "gpu" if (meta.get("worker_role") == "gpu" or (meta.get("vqc_device") or "cpu") != "cpu") else "cpu"
        out.append({"dataset": k["dataset"], "d": int(k["d"]), "N": int(k["N"]), "seed": int(k["seed"]),
                    "device": dev, "seconds": sec})
    return out


def r2_root(smoke: bool = False) -> Path:
    return RESULTS / "r2" / ("smoke" if smoke else "runs")


def write_timing_reference(smoke: bool = False, log=print) -> Path:
    pilot = {}
    rows = [r for r in run_times(r2_root(smoke), "VQC-ZZ-L4") if r["seed"] == 0]
    cells = {}
    for r in rows:
        cells.setdefault((r["d"], r["N"], r["device"]), []).append(r["seconds"])
    for (d, N, dev), v in cells.items():
        pilot[f"VQC-ZZ-L4|{d}|{N}|{dev}"] = float(np.median(v))
    ref = {"written": _dt.datetime.now().isoformat(timespec="seconds"), "pilot": pilot, "tier1": tier1_medians()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / ("timing_reference_smoke.json" if smoke else "timing_reference.json")
    path.write_text(json.dumps(ref, indent=1), encoding="utf-8")
    log(f"[timing-ref] {path.relative_to(PROJECT_ROOT)}: {len(pilot)} pilot cells, {len(ref['tier1'])} Tier 1 cells")
    return path


# ============================================================================= R2 projection
def _scale(t_ref: float, n_ref: int, n: int) -> float:
    return t_ref * (n + 64) / (n_ref + 64)


def r2_cell_times(pilot: dict) -> tuple[dict, dict]:
    """Per-unit run time estimates t_cpu[(d, N)], t_gpu[(d, N)] from the pilot (seed 0). Cells the pilot did not
    time on a device are scaled from the nearest timed N on that device with the cost model (N + 64)."""
    t_cpu, t_gpu = {}, {}
    for key, v in pilot.items():
        _, d, N, dev = key.split("|")
        (t_cpu if dev == "cpu" else t_gpu)[(int(d), int(N))] = float(v)
    for tab in (t_cpu, t_gpu):
        for d in (4, 8):
            have = sorted(N for (dd, N) in tab if dd == d)
            if not have:
                continue
            for N in N_GRID:
                if (d, N) not in tab:
                    near = min(have, key=lambda n: abs(math.log2(n) - math.log2(N)))
                    tab[(d, N)] = _scale(tab[(d, near)], near, N)
    for k, v in list(t_cpu.items()):        # d = 4 on the GPU: assume CPU speed if never timed
        t_gpu.setdefault(k, v)
    for k, v in list(t_gpu.items()):
        t_cpu.setdefault(k, 3.0 * v)
    return t_cpu, t_gpu


def simulate_hybrid(units_cpu: list, units_gpu: list, t_cpu: dict, t_gpu: dict, n_cpu: int,
                    cpu_start_s: float = 0.0) -> float:
    """Makespan (s) of the claim-based hybrid scheduler: n_cpu workers take units from units_cpu in order (they
    start at cpu_start_s), one GPU process takes units from units_gpu in order; a unit is run once."""
    taken = set()
    ic = ig = 0
    events = [(cpu_start_s, 1, i) for i in range(n_cpu)] + [(0.0, 0, -1)]
    heapq.heapify(events)
    end = 0.0
    while events:
        t, kind, _w = heapq.heappop(events)
        end = max(end, t)
        if kind == 0:
            while ig < len(units_gpu) and units_gpu[ig] in taken:
                ig += 1
            if ig < len(units_gpu):
                u = units_gpu[ig]
                taken.add(u)
                heapq.heappush(events, (t + t_gpu[(u[1], u[4])], 0, -1))
        else:
            while ic < len(units_cpu) and units_cpu[ic] in taken:
                ic += 1
            if ic < len(units_cpu):
                u = units_cpu[ic]
                taken.add(u)
                heapq.heappush(events, (t + t_cpu[(u[1], u[4])], 1, _w))
    return end


def r3r5_cpu_estimate(tier1: dict, smoke: bool = False) -> float:
    """Wall time (s) of R3, R4 and R5 on CPU_WORKERS workers, from Tier 1 median run times + 0.5 s per unit."""
    from .run import all_units, grid_from_cfg
    tot = 0.0
    for name in ("r39_r3_s100", "r39_r3_s1000", "r39_r3_s10000", "r39_r4", "r39_r5_k1", "r39_r5_k2"):
        cfg = load_config(f"{R39_DIR}/{EXPERIMENTS[name]}")
        for u in all_units(grid_from_cfg(cfg, smoke)):
            tot += tier1.get(f"{u[3]}|{u[1]}|{u[4]}", 1.0) + 0.5
    return tot / CPU_WORKERS


def r2_projection(smoke: bool = False, pilot_elapsed_h: float = 0.0, cap_d8: int | None = None, log=print) -> dict:
    from .run import existing_keys, grid_from_cfg, plan_units, unit_run_keys
    cfg = load_config(f"{R39_DIR}/r2.yaml")
    ref = json.loads((RESULTS / ("timing_reference_smoke.json" if smoke else "timing_reference.json")).read_text())
    t_cpu, t_gpu = r2_cell_times(ref["pilot"])
    caps = [{"models": ["VQC-ZZ-L4"], "d": [8], "max_N": int(cap_d8)}] if cap_d8 else []
    grid = grid_from_cfg(cfg, smoke, caps)
    done = existing_keys(r2_root(smoke))
    todo = lambda us: [u for u in us if not all(k in done for k in unit_run_keys(u, []))]
    ucpu, ugpu = todo(plan_units(grid, "cpu", True)), todo(plan_units(grid, "gpu", False))
    for u in ucpu + ugpu:                      # cells the pilot could not time (smoke grids)
        t_cpu.setdefault((u[1], u[4]), 60.0)
        t_gpu.setdefault((u[1], u[4]), 60.0)
    cpu_start = r3r5_cpu_estimate(ref["tier1"], smoke)
    make = simulate_hybrid(ucpu, ugpu, t_cpu, t_gpu, CPU_WORKERS, cpu_start)
    out = {"pilot_elapsed_h": pilot_elapsed_h, "cpu_joins_after_r3_r5_h": cpu_start / 3600.0,
           "remaining_units": len(set(ucpu) | set(ugpu)), "makespan_after_pilot_h": make / 3600.0,
           "projection_h": pilot_elapsed_h + make / 3600.0,
           "worker_hours_cpu_cells": sum(t_cpu[(u[1], u[4])] for u in ucpu) / 3600.0}
    return out


def pilot_units(smoke: bool = False) -> list[tuple]:
    """The R2 pilot: seed 0, all N, Hidden Manifold d = 4 and Ad-hoc ZZ d = 8 (smoke: the smoke grid)."""
    from .run import all_units, grid_from_cfg
    cfg = load_config(f"{R39_DIR}/r2.yaml")
    units = all_units(grid_from_cfg(cfg, smoke))
    if smoke:
        return units
    return [u for u in units if u[2] == 0 and (u[0], u[1]) in {("hidden_manifold", 4), ("adhoc_zz", 8)}]


def pilot_complete(smoke: bool = False, log=print) -> bool:
    from .run import existing_keys, unit_run_keys
    done = existing_keys(r2_root(smoke))
    units = pilot_units(smoke)
    missing = [u for u in units if unit_run_keys(u, [])[0] not in done]
    if missing:
        log(f"[r2-pilot] INCOMPLETE: {len(missing)} of {len(units)} pilot runs missing: {missing}")
        return False
    log(f"[r2-pilot] all {len(units)} pilot runs finished")
    return True


def decide_fallback(smoke: bool = False, pilot_elapsed_h: float = 0.0, log=print) -> dict:
    path = RESULTS / ("r2_fallback_smoke.json" if smoke else "r2_fallback.json")
    if path.exists():
        dec = json.loads(path.read_text(encoding="utf-8"))
        log(f"[r2-pilot] decision already recorded ({path.name}): fallback={dec['fallback']} "
            f"(projection {dec['projection_h']:.1f} h)")
        return dec
    full = r2_projection(smoke, pilot_elapsed_h, None, log)
    fb = full["projection_h"] > R2_THRESHOLD_H
    dec = {"decided": _dt.datetime.now().isoformat(timespec="seconds"), "rule": f"projection > {R2_THRESHOLD_H} h -> "
           f"cap d = 8 at N <= {R2_FALLBACK_CAP} (DECISIONS.md #39)", "threshold_h": R2_THRESHOLD_H,
           "projection_h": full["projection_h"], "projection": full, "fallback": bool(fb),
           "cap_d8": R2_FALLBACK_CAP if fb else None, "smoke": smoke}
    if fb:
        dec["projection_with_fallback"] = r2_projection(smoke, pilot_elapsed_h, R2_FALLBACK_CAP, log)
    path.write_text(json.dumps(dec, indent=1), encoding="utf-8")
    log(f"[r2-pilot] projected R2 wall time {full['projection_h']:.1f} h (pilot {pilot_elapsed_h:.2f} h + "
        f"{full['makespan_after_pilot_h']:.1f} h; the CPU joins after R3-R5, about {full['cpu_joins_after_r3_r5_h']:.1f} h)")
    if fb:
        log(f"[r2-pilot] over {R2_THRESHOLD_H:g} h: registered fallback applied, d = 8 capped at N <= {R2_FALLBACK_CAP} "
            f"(projection with the cap {dec['projection_with_fallback']['projection_h']:.1f} h)")
    else:
        log(f"[r2-pilot] within {R2_THRESHOLD_H:g} h: full R2 grid (d = 8 up to N = 512)")
    return dec


# ============================================================================= status
def status(smoke: bool = False, out=print) -> int:
    from .run import all_units, existing_keys, grid_from_cfg, unit_run_keys
    import pandas as pd
    out(f"Registered follow-ups R2-R6 (DECISIONS.md #39) -- {_dt.datetime.now():%Y-%m-%d %H:%M}"
        + ("  [SMOKE]" if smoke else ""))
    fb = RESULTS / ("r2_fallback_smoke.json" if smoke else "r2_fallback.json")
    dec = json.loads(fb.read_text()) if fb.exists() else None
    caps = [{"models": ["VQC-ZZ-L4"], "d": [8], "max_N": int(dec["cap_d8"])}] if dec and dec.get("cap_d8") else []
    rows, tot_done, tot_all = [], 0, 0
    remaining = {}
    for name, fname in EXPERIMENTS.items():
        cfg = load_config(f"{R39_DIR}/{fname}")
        grid = grid_from_cfg(cfg, smoke, caps if name == "r39_r2" else [])
        root = Path(cfg["paths"]["results"])
        root = PROJECT_ROOT / root / ("smoke" if smoke else cfg.get("results_subdir", "tier1"))
        keys = {k for u in all_units(grid) for k in unit_run_keys(u, [])}
        done = existing_keys(root) & keys if (root / "runs.parquet").exists() else set()
        errors = 0
        logdir = PROJECT_ROOT / cfg["paths"]["results"] / "logs"
        for lp in logdir.glob("smoke*.log" if smoke else "r39_*.log") if logdir.exists() else []:
            try:
                errors += sum(1 for line in lp.read_text(encoding="utf-8", errors="replace").splitlines() if "] ERROR (" in line)
            except OSError:
                pass
        claims = {p.stem + "__true" for p in (root / "claims").glob("*.claim")} if (root / "claims").exists() else set()
        rows.append({"experiment": name.replace("r39_", ""), "runs done": len(done), "of": len(keys),
                     "%": f"{100 * len(done) / max(len(keys), 1):.0f}", "in progress": len(claims - done),
                     "errors logged": errors})
        tot_done += len(done)
        tot_all += len(keys)
        remaining[name] = [u for u in all_units(grid) if unit_run_keys(u, [])[0] not in done]
    out(pd.DataFrame(rows).to_string(index=False))
    out(f"total: {tot_done} / {tot_all} runs")
    if dec:
        out(f"R2 pilot decision: projection {dec['projection_h']:.1f} h -> "
            + (f"fallback applied (d = 8 capped at N <= {dec['cap_d8']})" if dec["fallback"] else "full grid (d = 8 up to N = 512)"))
    else:
        out("R2 pilot decision: not made yet (pilot running or not started)")
    # ETA (rough): R2 by the hybrid simulation, the rest from Tier 1 run times on 9 workers
    ref_p = RESULTS / ("timing_reference_smoke.json" if smoke else "timing_reference.json")
    if ref_p.exists():
        ref = json.loads(ref_p.read_text())
        t1 = ref["tier1"]
        other = sum(t1.get(f"{u[3]}|{u[1]}|{u[4]}", 1.0) + 0.5 for n, us in remaining.items() if n not in ("r39_r2", "r39_r6")
                    for u in us) / CPU_WORKERS
        r6 = sum(t1.get(f"VQC-L1|{u[1]}|{u[4]}", 60.0) for u in remaining["r39_r6"]) / CPU_WORKERS
        eta = other + r6
        if remaining["r39_r2"] and ref.get("pilot"):
            from .run import plan_units
            cfg = load_config(f"{R39_DIR}/r2.yaml")
            grid = grid_from_cfg(cfg, smoke, caps)
            rem = set(remaining["r39_r2"])
            ucpu = [u for u in plan_units(grid, "cpu", True) if u in rem]
            ugpu = [u for u in plan_units(grid, "gpu", False) if u in rem]
            t_cpu, t_gpu = r2_cell_times(ref["pilot"])
            for u in ucpu + ugpu:
                t_cpu.setdefault((u[1], u[4]), 60.0)
                t_gpu.setdefault((u[1], u[4]), 60.0)
            eta = max(simulate_hybrid(ucpu, ugpu, t_cpu, t_gpu, CPU_WORKERS, other), other) + r6
        elif remaining["r39_r2"]:
            eta += sum(t1.get(f"VQC-L4|{u[1]}|{u[4]}", 600.0) for u in remaining["r39_r2"]) / (CPU_WORKERS + 3)
        fin = _dt.datetime.now() + _dt.timedelta(seconds=eta)
        out(f"ETA (rough): about {eta / 3600:.1f} h of work left -> finished around {fin:%a %H:%M}")
    stop_note = RESULTS / "LAST_STOP_REASON.txt"
    if stop_note.exists():
        lines = [x for x in stop_note.read_text(encoding="utf-8").splitlines() if x.strip()]
        if lines:
            out(f"last stop recorded: {lines[-1]}")
    if STOP_FILE.exists():
        out("STOP file present: the processes stop (or have stopped); START/RESUME removes it.")
    return 0


# ============================================================================= CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description="registered follow-ups R2-R6 (DECISIONS.md #39)")
    ap.add_argument("cmd", choices=["make-configs", "verify-r4", "timing-ref", "project", "status"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pilot-elapsed-h", type=float, default=0.0)
    a = ap.parse_args(argv)
    if a.cmd == "make-configs":
        make_configs()
    elif a.cmd == "verify-r4":
        sys.exit(0 if verify_r4() else 1)
    elif a.cmd == "timing-ref":
        write_timing_reference(a.smoke)
    elif a.cmd == "project":
        if not pilot_complete(a.smoke):
            sys.exit(2)
        dec = decide_fallback(a.smoke, a.pilot_elapsed_h)
        print(f"R2_FALLBACK={'1' if dec['fallback'] else '0'}")
    elif a.cmd == "status":
        sys.exit(status(a.smoke))


if __name__ == "__main__":
    main()
