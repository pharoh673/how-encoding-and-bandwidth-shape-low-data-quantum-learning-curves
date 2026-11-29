"""Work units, claims and the hybrid CPU + GPU-process scheduler (the GPU role is exercised on the CPU here)."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from qlowdata.run import (clear_claims, gpu_reserved, grid_from_cfg, plan_units, run_unit, try_claim, unit_key,
                          unit_run_keys)
from qlowdata.utils import PROJECT_ROOT, budget_caps, cap_max_N, config_hash, without_budget


def test_plan_units_partition(cfg):
    """The scheduled grid under the compute-budget amendment (DECISIONS.md #35): VQC at d = 8 stops at N = 512."""
    grid = grid_from_cfg(cfg, smoke=False)
    all_units = plan_units(grid, "cpu", False)
    assert len(all_units) == 11 * 4 * 2 * 25 * 8 - 2 * 4 * 25                     # minus VQC-L1/L4, d = 8, N = 1024
    assert sum(len(unit_run_keys(u, grid["random_label_N"])) for u in all_units) == 22000 - 200
    assert not any(u[3].startswith("VQC") and u[1] == 8 and u[4] == 1024 for u in all_units)
    assert sum(1 for u in all_units if u[4] == 1024) == 9 * 4 * 2 * 25 + 2 * 4 * 25  # everything else keeps N = 1024
    cpu_h = plan_units(grid, "cpu", True)
    gpu = plan_units(grid, "gpu", False)
    assert all(u[3].startswith("VQC") for u in gpu)
    assert not any(gpu_reserved(u, grid) for u in cpu_h)
    assert set(cpu_h) | set(gpu) == set(all_units)                 # every unit can be done by someone
    reserved = {u for u in all_units if gpu_reserved(u, grid)}
    assert reserved == {u for u in all_units if u[3].startswith("VQC") and u[1] == 8 and u[4] == 512}
    assert gpu[0][1] == 8 and gpu[0][4] == 512 and gpu[0][3] == "VQC-L4"   # GPU starts with the biggest units left
    assert cpu_h[0][4] == 8 and not cpu_h[0][3].startswith("VQC")    # CPU (hybrid) starts with the cheapest


def test_plan_units_preregistered_grid_without_budget(cfg):
    grid = grid_from_cfg(without_budget(cfg), smoke=False)
    all_units = plan_units(grid, "cpu", False)
    assert len(all_units) == 11 * 4 * 2 * 25 * 8
    assert sum(len(unit_run_keys(u, grid["random_label_N"])) for u in all_units) == 22000
    gpu = plan_units(grid, "gpu", False)
    assert gpu[0][1] == 8 and gpu[0][4] == 1024
    assert {u for u in all_units if gpu_reserved(u, grid)} == {u for u in all_units if u[3].startswith("VQC")
                                                               and u[1] == 8 and u[4] == 1024}


def test_compute_budget_is_outside_the_config_hash(cfg):
    assert cfg["_budget"]["caps"] == [{"models": ["VQC-L1", "VQC-L4"], "d": [8], "max_N": 512}]
    assert config_hash(cfg) == config_hash(without_budget(cfg)) == "abba29e129210e69"   # preregistered hash
    assert grid_from_cfg(cfg, smoke=True)["caps"] == []                                # smoke grid unaffected
    assert cap_max_N(budget_caps(cfg), "VQC-L4", 8) == 512 and cap_max_N(budget_caps(cfg), "VQC-L4", 4) is None
    assert cap_max_N(budget_caps(cfg), "QSVM-ZZ", 8) is None


def test_claims_are_exclusive(tmp_path):
    k = unit_key("hidden_manifold", 4, 0, "VQC-L1", 16)
    assert try_claim(tmp_path, k, "cpu") is True
    assert try_claim(tmp_path, k, "gpu") is False
    assert clear_claims(tmp_path) == 1
    assert try_claim(tmp_path, k, "gpu") is True


def _tmp_config(tmp_path):
    c = yaml.safe_load(open(PROJECT_ROOT / "configs" / "tier1.yaml"))
    for k in ("raw", "processed", "cache"):
        c["paths"][k] = str(PROJECT_ROOT / c["paths"][k])
    c["paths"]["results"] = str(tmp_path / "results")
    c["smoke"] = {"datasets": ["hidden_manifold"], "d": [4], "N": [16, 32], "seeds": 2, "random_label_N": [16]}
    p = tmp_path / "cfg.yaml"
    yaml.safe_dump(c, open(p, "w"), sort_keys=False)
    return p


def test_hybrid_cpu_and_gpu_role_share_the_grid_exactly_once(tmp_path, prepared):
    """Two processes (cpu pool + 'gpu' role forced onto the CPU) split the units; every run exists once and equals
    a run done alone by a single process."""
    cfgp = _tmp_config(tmp_path)
    models = "VQC-L1,LogReg,QSVM-Angle"
    env = {**os.environ, "QLOWDATA_GPU_ROLE_DEVICE": "cpu", "PYTHONPATH": str(PROJECT_ROOT / "src")}
    base = [sys.executable, "-m", "qlowdata.run", "--config", str(cfgp), "--smoke", "--models", models]
    gpu = subprocess.Popen(base + ["--role", "gpu"], env=env, cwd=PROJECT_ROOT, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    cpu = subprocess.run(base + ["--role", "cpu", "--reserve-gpu", "--n-jobs", "2"], env=env, cwd=PROJECT_ROOT,
                         capture_output=True, text=True)
    gpu_out = gpu.communicate()[0]
    assert cpu.returncode == 0, cpu.stdout + cpu.stderr
    assert gpu.returncode == 0, gpu_out
    runs = sorted(p.stem for p in (tmp_path / "results" / "smoke" / "runs.parquet").glob("*.parquet"))
    # 3 models x 2 seeds x (N=16 true + random, N=32 true) = 18 runs, each written once
    assert len(runs) == 18 and len(set(runs)) == 18
    assert "[gpu]" in gpu_out and "units to do" in gpu_out
    import json
    by_role = {}
    for p in (tmp_path / "results" / "smoke" / "runs_json").glob("*.json"):
        by_role.setdefault(json.loads(p.read_text())["meta"]["worker_role"], []).append(p.stem)
    assert set(by_role) <= {"cpu", "gpu"} and sum(map(len, by_role.values())) == 18
    # a unit computed by the shared scheduler equals the same unit computed alone
    from qlowdata.utils import load_config
    cfg = load_config(cfgp)
    alone = tmp_path / "alone"
    (alone / "runs.parquet").mkdir(parents=True)
    (alone / "runs_json").mkdir()
    run_unit(cfg, "hidden_manifold", 4, 1, "VQC-L1", 16, [16], str(alone), True, role="cpu", claim=False)
    import pandas as pd
    for lm in ("true", "random"):
        k = f"hidden_manifold__d4__VQC-L1__N16__s1__{lm}"
        a = pd.read_parquet(alone / "runs.parquet" / f"{k}.parquet")
        b = pd.read_parquet(tmp_path / "results" / "smoke" / "runs.parquet" / f"{k}.parquet")
        for col in ("test_auc", "train_auc", "selected_config_id", "threshold", "final_train_loss"):
            assert np.isclose(a[col].iloc[0], b[col].iloc[0], rtol=0, atol=1e-12), col
