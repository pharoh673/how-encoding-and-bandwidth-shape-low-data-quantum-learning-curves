# Compute environment

| Recorded experiment | Environment |
|---|---|
| Tier 1 and R2–R6 | Windows 11 desktop, Intel Core i5-14400, NVIDIA GeForce RTX 5060 Ti, Python 3.12.0 and PyTorch 2.10.0+cu128. The historical hybrid launcher used nine CPU workers and one GPU process. |
| First follow-up set | Linux container, Python 3.12.3 and CPU PyTorch 2.10.0. |
| Saved-results replay | Windows and Ubuntu 24.04 with separate Python 3.12 environments. |

The GPU benchmark reported compute capability 12.0 and 7.93 GiB of
available device memory. Its two complete tuned comparisons selected the
same configurations and returned the same test AUCs on CPU and GPU.
[GPU benchmark record](../results/benchmarks/bench_gpu_2026-10-17.json) · [Device and scheduling decisions](../DECISIONS.md#implementation-decisions-and-interpretations)

The study uses the PennyLane `default.qubit` statevector simulator.
`lightning.qubit` was used as a statevector cross-check. Finite-shot
experiments simulate sampling noise. Supplement Section S1 records the
historical package versions and configuration hashes. [Supplement](../manuscript/main_7_supplement.pdf)

The [original environment freeze](../preregistration/5deacd3/requirements.txt)
is archived for provenance. Use the [reviewer requirements](../requirements.txt)
and [setup instructions](README.md) for a new environment.
