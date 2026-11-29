"""GPU benchmark for the VQC: is GPU simulation faster than the CPU run, and does it give the same results?

Run from the project folder in a SECOND PowerShell window (the experiment can keep running):
    python scripts/bench_gpu.py

Uses the project code in src/ (QLOWDATA_CANDIDATE_SRC overrides it; the first benchmark, 2026-10-17, ran the
then-uncommitted GPU option from .sync/candidate/src). Only reads results/tier1. Writes results/logs/bench_gpu.txt and bench_gpu.json.
Takes roughly 15-30 minutes.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAND = Path(os.environ.get("QLOWDATA_CANDIDATE_SRC", ROOT / "src"))
os.environ["QLOWDATA_ROOT"] = str(ROOT)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(CAND))

import numpy as np  # noqa: E402
import qlowdata  # noqa: E402  (hides JAX from PennyLane, see qlowdata/__init__.py)
import torch  # noqa: E402

from qlowdata.data import class_permutations, dataset_fingerprint, load_dataset, training_indices  # noqa: E402
from qlowdata.kernels import StateCache  # noqa: E402
from qlowdata.models import DTYPE, model_configs, train_vqc_stack, vqc_forward, vqc_init  # noqa: E402
from qlowdata.tuning import RunContext, make_folds, tune_and_fit  # noqa: E402
from qlowdata.utils import MODEL_ID, limit_threads, load_config, run_seedseq, seed_int  # noqa: E402

DRY = os.environ.get("QLOWDATA_BENCH_DRY") == "1"     # test mode without a GPU: "cuda" -> cpu, small sizes
GPU = "cpu" if DRY else "cuda"
LOG = ROOT / "results" / "logs"
LOG.mkdir(parents=True, exist_ok=True)
REPORT: dict = {}
LINES: list[str] = []


def out(msg=""):
    print(msg, flush=True)
    LINES.append(msg)
    (LOG / "bench_gpu.txt").write_text("\n".join(LINES) + "\n", encoding="utf-8")


def save():
    (LOG / "bench_gpu.json").write_text(json.dumps(REPORT, indent=1, default=float), encoding="utf-8")


def set_device(name: str, max_amp: int | None = None):
    os.environ["QLOWDATA_VQC_DEVICE"] = name
    if max_amp:
        os.environ["QLOWDATA_VQC_MAX_AMPLITUDES"] = str(max_amp)
    else:
        os.environ.pop("QLOWDATA_VQC_MAX_AMPLITUDES", None)


def sync():
    if torch.cuda.is_available() and not DRY:
        torch.cuda.synchronize()


def vram_peak_gb():
    return torch.cuda.max_memory_allocated() / 2 ** 30 if not DRY else 0.0


def vram_reset():
    if not DRY:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def ctx_for(cfg, dataset, d, N, seed=0):
    data = load_dataset(cfg, dataset, d)
    fp = dataset_fingerprint(cfg, dataset, d)
    cache = StateCache(cfg)
    getter = lambda kind, gamma, split: cache.get(data, dataset, d, kind, gamma, split, fp, build=False)
    idx = training_indices(class_permutations(cfg, dataset, d, seed, data["y_pool"]), N)
    return RunContext(cfg=cfg, dataset=dataset, d=d, seed=seed, N=N, X_train=data["X_pool"][idx],
                      y_train=data["y_pool"][idx], X_test=data["X_test"], y_test=data["y_test"], train_idx=idx,
                      state_getter=getter)


def cv_jobs(ctx, model):
    """The exact CV job list a real run trains (12 configs x k folds), plus the refit job of config 0."""
    configs = model_configs(ctx.cfg, model)
    ids = list(range(12))
    ctx.config_ids = ids
    folds = make_folds(ctx, model, ids)
    jobs = []
    for ci, conf in enumerate(configs):
        s = seed_int(run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, MODEL_ID[model], ci))
        for tr, _ in folds[ci]:
            jobs.append({"X": ctx.X_train[tr], "y": ctx.y_train[tr], "gamma": conf["gamma"], "lr": conf["lr"], "seed": s})
    refit = [{"X": ctx.X_train, "y": ctx.y_train, "gamma": configs[0]["gamma"], "lr": configs[0]["lr"], "seed": 0}]
    return jobs, refit


def per_step_seconds(d, L, jobs, max_amp, k1=2, k2=12):
    """Seconds per Adam step for this job list. The difference of a 12-step and a 2-step run cancels set-up
    costs; each is timed twice (minimum kept). If noise makes the difference non-positive, the 12-step
    average (an upper bound) is used."""
    train_vqc_stack(d, L, jobs[:1], steps=1, max_amplitudes=max_amp)          # warm-up

    def timed(k):
        best = float("inf")
        for _ in range(2):
            sync()
            t = time.perf_counter()
            train_vqc_stack(d, L, jobs, steps=k, max_amplitudes=max_amp)
            sync()
            best = min(best, time.perf_counter() - t)
        return best

    t1, t2 = timed(k1), timed(k2)
    diff = (t2 - t1) / (k2 - k1)
    return diff if diff > 0.2 * t2 / k2 else t2 / k2


def cpu_reference(dataset, d, model, N, seed):
    p = ROOT / "results" / "tier1" / "runs_json" / f"{dataset}__d{d}__{model}__N{N}__s{seed}__true.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def compare_with_cpu(res, ref):
    if ref is None:
        return {"cpu_reference": "missing"}
    r = res["row"]
    cv_g = np.asarray(res["details"]["cv_auc_per_config"], float)
    cv_c = np.asarray(ref["details"]["cv_auc_per_config"], float)
    return {"same_selected_config": int(r["selected_config_id"]) == int(ref["record"]["selected_config_id"]),
            "max_abs_diff_cv_auc": float(np.max(np.abs(cv_g - cv_c))),
            "test_auc_gpu": r["test_auc"], "test_auc_cpu": ref["record"]["test_auc"],
            "abs_diff_test_auc": abs(r["test_auc"] - ref["record"]["test_auc"]),
            "abs_diff_train_auc": abs(r["train_auc"] - ref["record"]["train_auc"]),
            "abs_diff_final_train_loss": abs(r["final_train_loss"] - ref["record"]["final_train_loss"]),
            "cpu_wall_s": ref["record"]["wall_time_tuning_s"] + ref["record"]["wall_time_fit_s"]}


def worker_mode(n_steps_file: str):
    """Child process for the concurrency test: per-step time of the N=512 d=8 VQC-L4 CV stack."""
    limit_threads(1)
    cfg = load_config("configs/tier1.yaml")
    set_device(GPU, 1 << 19)
    jobs, _ = cv_jobs(ctx_for(cfg, "hidden_manifold", 8, 64 if DRY else 512), "VQC-L4")
    ps = per_step_seconds(8, 4, jobs, 1 << 19)
    Path(n_steps_file).write_text(str(ps), encoding="utf-8")


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        return worker_mode(sys.argv[2])
    limit_threads(1)
    cfg = load_config("configs/tier1.yaml")
    t_start = time.perf_counter()
    out(f"GPU benchmark  candidate code: {CAND}")
    out(f"torch {torch.__version__}  CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available() and not DRY:
        out("RESULT: no CUDA device -> stay on CPU")
        REPORT["cuda"] = False
        save()
        return
    if not DRY:
        props = torch.cuda.get_device_properties(0)
        REPORT["gpu"] = {"name": props.name, "capability": f"{props.major}.{props.minor}",
                         "vram_gb": props.total_memory / 2 ** 30, "torch_cuda": torch.version.cuda}
        out(f"GPU: {props.name}  compute {props.major}.{props.minor}  VRAM {props.total_memory / 2 ** 30:.1f} GB")
    else:
        out("DRY RUN: 'GPU' is the CPU, sizes reduced")

    # ------------------------------------------------------------------ A. correctness
    out("\n[A1] one forward + gradient, d=8 L=4, 64 points: CPU vs GPU")
    rng = np.random.default_rng(0)
    X = torch.as_tensor(rng.uniform(0, np.pi, (64, 8)), dtype=DTYPE)
    y = torch.as_tensor(rng.integers(0, 2, 64).astype(float), dtype=DTYPE)
    res = {}
    for dev in ("cpu", GPU):
        th, a, b = vqc_init(8, 4, 1)
        th, a, b = (t.detach().to(dev).requires_grad_(True) for t in (th, a, b))
        lg = vqc_forward(8, 4, X.to(dev), th, a, b, 0.7)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lg, y.to(dev))
        loss.backward()
        res[dev] = (lg.detach().cpu().numpy(), th.grad.detach().cpu().numpy())
    res["gpu"] = res[GPU]
    a1 = {"max_abs_diff_logits": float(np.max(np.abs(res["cpu"][0] - res["gpu"][0]))),
          "max_abs_diff_grad": float(np.max(np.abs(res["cpu"][1] - res["gpu"][1])))}
    REPORT["A1_forward_grad"] = a1
    out(f"     logits max|diff| {a1['max_abs_diff_logits']:.2e}   gradient max|diff| {a1['max_abs_diff_grad']:.2e}")

    out("[A2] 3 stacked fits, 60 Adam steps: CPU vs GPU")
    jobs = [{"X": rng.uniform(0, np.pi, (n, 8)), "y": rng.choice([-1, 1], n), "gamma": g, "lr": lr, "seed": s}
            for n, g, lr, s in [(10, 0.5, 0.01, 1), (14, 2.0, 0.1, 2), (11, 1.0, 0.03, 3)]]
    r = {}
    for dev in ("cpu", "gpu"):
        set_device("cpu" if dev == "cpu" else GPU)
        r[dev] = train_vqc_stack(8, 4, jobs, steps=60, max_amplitudes=1 << 30)
    a2 = {"max_abs_diff_theta": max(float((x["theta"] - z["theta"]).abs().max()) for x, z in zip(r["cpu"], r["gpu"])),
          "max_abs_diff_loss_curve": max(float(np.max(np.abs(x["curve"] - z["curve"]))) for x, z in zip(r["cpu"], r["gpu"]))}
    REPORT["A2_training"] = a2
    out(f"     theta max|diff| {a2['max_abs_diff_theta']:.2e}   loss-curve max|diff| {a2['max_abs_diff_loss_curve']:.2e}")
    save()

    out("[A3] full tuned run on GPU vs the CPU run of the experiment: Hidden Manifold d=8 VQC-L4 N=16 seed 0")
    set_device(GPU, 1 << 19)
    t = time.perf_counter()
    g16 = tune_and_fit(ctx_for(cfg, "hidden_manifold", 8, 16), "VQC-L4")
    a3 = compare_with_cpu(g16, cpu_reference("hidden_manifold", 8, "VQC-L4", 16, 0))
    a3["gpu_wall_s"] = time.perf_counter() - t
    REPORT["A3_full_run_N16"] = a3
    out(f"     {json.dumps(a3, default=float)}")
    save()

    # ------------------------------------------------------------------ B. speed
    out("\n[B1] full tuned run on GPU: Hidden Manifold d=8 VQC-L4 N=128 seed 0 (CPU run in the experiment: ~1,690 s)")
    t = time.perf_counter()
    nb1 = 16 if DRY else 128
    g128 = tune_and_fit(ctx_for(cfg, "hidden_manifold", 8, nb1), "VQC-L4")
    b1 = compare_with_cpu(g128, cpu_reference("hidden_manifold", 8, "VQC-L4", nb1, 0))
    b1["gpu_wall_s"] = time.perf_counter() - t
    REPORT["B1_full_run_N128"] = b1
    out(f"     GPU {b1['gpu_wall_s']:.0f} s vs CPU {b1.get('cpu_wall_s', float('nan')):.0f} s   {json.dumps(b1, default=float)}")
    save()

    out("[B2] seconds per Adam step for the real CV stack (12 configs x 3 folds) and the refit, d=8")
    REPORT["B2_per_step"] = []
    for model, L in (("VQC-L4", 4), ("VQC-L1", 1)):
        for N in ((32, 64) if DRY else (256, 512, 1024)):
            jobs, refit = cv_jobs(ctx_for(cfg, "hidden_manifold", 8, N), model)
            set_device(GPU, 1 << 19)
            rf_s = per_step_seconds(8, L, refit, 1 << 19)          # one job: the budget does not matter
            for budget in (1 << 18, 1 << 19, 1 << 20):
                set_device(GPU, budget)
                try:
                    cv_s = per_step_seconds(8, L, jobs, budget)
                    proj = 300 * (cv_s + rf_s)
                    row = {"model": model, "d": 8, "N": N, "budget": budget, "cv_step_s": cv_s, "refit_step_s": rf_s,
                           "projected_run_s": proj, "peak_vram_gb": vram_peak_gb()}
                except torch.cuda.OutOfMemoryError:
                    row = {"model": model, "d": 8, "N": N, "budget": budget, "oom": True}
                vram_reset()
                REPORT["B2_per_step"].append(row)
                out(f"     {model} N={N:>4} budget 2^{budget.bit_length() - 1}: " +
                    ("OUT OF MEMORY" if row.get("oom") else
                     f"CV {row['cv_step_s']:.3f} s/step, refit {row['refit_step_s']:.3f} s/step -> run ~{row['projected_run_s'] / 60:.1f} min, "
                     f"VRAM {row['peak_vram_gb']:.1f} GB"))
                save()
            if model == "VQC-L1" and N == (64 if DRY else 512):
                break

    out("[B3] d=4 on GPU (CPU is often faster here: 16 amplitudes)")
    REPORT["B3_d4"] = []
    for model, L in (("VQC-L4", 4), ("VQC-L1", 1)):
        jobs, refit = cv_jobs(ctx_for(cfg, "hidden_manifold", 4, 64 if DRY else 512), model)
        set_device(GPU, 1 << 20)
        cv_s = per_step_seconds(4, L, jobs, 1 << 20)
        rf_s = per_step_seconds(4, L, refit, 1 << 20)
        row = {"model": model, "d": 4, "N": 512, "cv_step_s": cv_s, "refit_step_s": rf_s, "projected_run_s": 300 * (cv_s + rf_s)}
        REPORT["B3_d4"].append(row)
        out(f"     {model} d=4 N=512: run ~{row['projected_run_s'] / 60:.1f} min on GPU")
        save()

    out("[B4] two GPU processes at once (VQC-L4 d=8 N=512): does the GPU take more work in parallel?")
    single = next(r["cv_step_s"] for r in REPORT["B2_per_step"] if r.get("N") == (64 if DRY else 512) and r.get("budget") == 1 << 19
                  and r["model"] == "VQC-L4" and not r.get("oom"))
    files = [LOG / f"bench_gpu_worker{i}.txt" for i in range(2)]
    procs = [subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(f)], cwd=str(ROOT)) for f in files]
    for p in procs:
        p.wait()
    par = [float(f.read_text()) for f in files if f.exists()]
    b4 = {"single_process_cv_step_s": single, "two_process_cv_step_s": par,
          "throughput_gain": (2 * single / max(par)) if len(par) == 2 else None}
    REPORT["B4_two_processes"] = b4
    out(f"     one process {single:.3f} s/step; two processes {', '.join(f'{x:.3f}' for x in par)} s/step each "
        f"-> throughput x{b4['throughput_gain']:.2f}" if b4["throughput_gain"] else f"     {b4}")
    REPORT["total_benchmark_minutes"] = (time.perf_counter() - t_start) / 60
    save()
    out(f"\nDONE in {REPORT['total_benchmark_minutes']:.1f} min. Results: results/logs/bench_gpu.json")


if __name__ == "__main__":
    main()
