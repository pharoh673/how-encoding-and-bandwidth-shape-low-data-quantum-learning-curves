# Implementation decisions and interpretations

Every point below is either an interpretation of an underspecified item in the Tier 1 design or an
implementation detail that could matter to a reviewer. Items marked **[confirmed 2026-10-16]** were put to the author
before any result was produced, who chose the option described; the config key that switches the
behaviour is given where one exists.

## Data
1. **Two Curves**: degree D = 5, offset = 0.1, noise = 0.05 (the author's values, read from
   `offline_qml_vault/numpy_npz/two_curves_d4.npz`). Hidden Manifold: m = 3.
2. **Synthetic pool and test set** come from one call of the generator (one hidden manifold / one
   curve / one labelling function), split per class into a disjoint balanced pool (2,000) and test set
   (2,000). A second generator call would draw a different manifold or curve, i.e. a different task, so
   "independent draw" is implemented as disjoint i.i.d. samples of the same task.
3. **Generators**: vendored, byte-identical copies of qml-benchmarks @95e5a07 (`vendor/qml_benchmarks_data`),
   loaded by file path and called under a fixed `np.random.seed` (global state restored afterwards).
   Two Curves standardises its own output inside the generator (upstream behaviour, kept).
4. **Ad-hoc ZZ**: Delta = median |m(x)| over 20,000 calibration draws (not reused as data). Samples are
   then drawn until each class has 2,000 points with |m| > Delta (pool 1,000 + test 1,000 per class).
   Delta is written to `data/processed/adhoc_zz_d*/meta.json` and printed by `--prepare-only`.
   ONE `u_phi` function (`embeddings.py`) is used by the generator and the ZZ kernel; a test checks it
   against the matrix exponential of the stated Hamiltonian.
5. **MAGIC**: g -> +1 (gamma), h -> -1 (hadron). Stratified 5,000-event test set (`split_seed` 403);
   the 14,020-event pool keeps the natural 65/35 class ratio, so the test set is imbalanced
   (3,242 / 1,758). Training subsets are balanced; balanced accuracy is reported throughout.
6. **Preprocessing** (fitted once per dataset x d on the pool): standardise -> [PCA to d, MAGIC only] ->
   robust MinMax. For Hidden Manifold and Two Curves the standardisation has no effect on the final
   features (both steps are per-feature affine) but is kept to follow the design literally.

## Seeds and folds
7. **[confirmed 2026-10-16] CV folds** (`tuning.fold_seed_scope`): default `shared` = one stratified k-fold split per
   (dataset, d, seed, N), seeded by SeedSequence([base, dataset_id, d, seed, N, 1000]) and used by every
   model and every config, so tuning is paired like the training subsets. The literal design text
   ("extend that sequence with [N, model_id, config_id]" for folds) is available as `per_config`.
8. **Initialisations**: SeedSequence([base, dataset_id, d, seed, N, model_id, config_id]); the same
   initial parameters are used in every CV fold and in the refit of that config.
9. **[confirmed 2026-10-16, after the smoke run] Random labels** (`grid.random_labels: decorrelated`):
   seeded by SeedSequence([base, dataset_id, d, seed, N, 2000]) (model independent). Within each true class
   a random half of the points gets +1 and the other half -1, so the labels are balanced and agree with the
   truth on exactly 50% of the points. (The smoke run used a plain permutation, which agreed with the truth
   on 37.5-75% of points at N = 16 depending on the seed, so random-label test AUCs ranged 0.2-0.77.)
   Hyperparameters and initialisation seed are those selected on the true labels; the threshold comes from
   OOF predictions on the random labels (same folds, same rule). Test labels are the true ones.

## Models and training
10. **VQC**: a = 1, b = 0 at initialisation (theta ~ U[0, 2pi]). float64 / complex128 throughout.
    Adam with PyTorch defaults (betas 0.9/0.999, eps 1e-8). Several independent fits (CV folds x configs)
    are evaluated in one broadcast circuit call ("fit stacking", memory budget
    `runtime.max_amplitudes_per_batch`); each fit keeps its own parameters and Adam state, and a test
    shows the trajectories equal separate training to 1e-10.
11. **MLP**: same `adam_fullbatch` loop as the VQC; weight decay is torch Adam's (L2 added to the
    gradient). Widths: d = 4 -> 8 hidden units (49 parameters vs VQC L=4: 50); d = 8 -> 10 (101 vs 98).
    PyTorch's default `nn.Linear` initialisation, drawn from a seeded generator.
12. **RBF bandwidth** (`kernels.rbf_gamma`): gamma_rbf = c / (d * Var(X)), Var over all entries of the
    N-point training set (sklearn's `gamma="scale"` convention), computed once per run and used in every
    fold and in the refit. **[confirmed 2026-10-16]** (the alternative, the pool's variance, was declined).
13. **[confirmed 2026-10-16] GBDT space** (sampled once, seed 7, 3 configs per leaf value): max_depth {2, 3, 4, None},
    learning_rate {0.01, 0.03, 0.1, 0.3}, max_iter {50, 100, 200, 400}, min_samples_leaf
    {1, 2, 5, 20}; early stopping off. At N = 8 the CV folds have 6 points, so leaf sizes 5 and 20 are
    constant predictors there; when every non-constant config scores below chance in CV, the protocol
    keeps a constant model (this happens for some seeds; logged, never altered).
14. **Logistic regression**: lbfgs, L2, max_iter 10,000, C = logspace(-3, 3, 12).
15. **Kernel solvers**: SVC / KernelRidge with precomputed Gram matrices for both quantum and RBF kernels.

## Selection, metrics, records
16. Selection ties -> first config in grid order; a config whose OOF AUC is not finite is never chosen.
17. Scores are decision values / logits / KRR outputs (natural threshold 0). Threshold = argmax balanced
    accuracy over midpoints between consecutive OOF scores; ties -> the candidate closest to 0.
    Accuracy at the natural threshold 0 is stored as a secondary column (`train_acc_t0`, `test_acc_t0`):
    under random labels the OOF threshold can sit far from the refit model's scores, so train AUC and
    `train_acc_t0` are the clearer memorisation measures for H4.
18. **n_params**: VQC 3dL+2; MLP h(d+2)+1; LogReg d+1; GBDT total leaves; SVM #SV + 1; KRR N.
19. **s_K** is stored at the selected regulariser (KRR: alpha; SVM: alpha = 1/(2C), the same per-sample
    scale as the KRR objective) and at a fixed alpha_ref = 1e-3 for every kernel model. The H4 analysis
    states which one it uses.
20. **Gradient variance at initialisation**: variance across the 3dL circuit parameters of dL/dtheta at
    the run's actual initialisation on the full training set (first step of the refit). dL/dtheta_0 is
    stored too, so the across-seed variance (barren-plateau definition) can be computed in the analysis.
21. Log-loss for VQC, MLP, LogReg and GBDT; MSE (targets +-1) for KRR models; neither for SVMs.
22. **Circuit counts**: simulator count = statevector / forward evaluations (each broadcast row = 1);
    kernels: tuning 4 x N (one statevector per point and gamma), final N + N_test. Hardware-equivalent:
    the design's formulas for the final fit; for tuning, QSVM/QKRR 4 x N(N-1)/2 (all fold Gram entries
    are sub-blocks of the N x N matrix) and VQC sum over fits of steps x n_fold x (1 + 2P), P = 3dL.
23. **Geometric difference**: 500 random pool points; trace normalisation is a no-op (unit diagonals);
    all lambda in {1e-4, 1e-3, 1e-2, 1e-1} and all RBF c are stored; spectral norm.
24. **Records**: `results/<tier1|smoke>/runs.parquet/` is a parquet dataset with one part file per run
    (append-only; a run counts as done when its part file exists), plus `runs_json/<key>.json` with the
    full config, package versions, git commit, config hash, CV AUC of every config, OOF scores and loss
    curves. A run folder refuses to mix config hashes unless `--allow-mixed-config` is passed.

## Added after the smoke run (2026-10-16), before the full run
25. **[confirmed] H4 metric**: the primary random-label "training accuracy" is accuracy at threshold 0
    (`train_acc_t0`) together with training AUC. Under random labels the OOF predictions carry no signal, so
    the OOF threshold can sit far from the refit scores (smoke example: QSVM-ZZ, Hidden Manifold, N = 16:
    0.625 at the OOF threshold, 1.000 at threshold 0, train AUC 1.000). The OOF-threshold accuracy is still
    reported.
26. **[confirmed] H2 settings** (`h2:` in the config): alpha = 0.01; QKRR-ZZ and QKRR-Angle at
    gamma in {0.5, 1, 2}; RBF-KRR at c in {0.3, 1, 3} with gamma_rbf = c / (d Var(pool)), i.e. a kernel that is
    fixed across N (the theory needs one kernel; this is the only place the pool variance is used); 25 seeds,
    the same nested training subsets as the main grid, true labels. Eigen-sample: the whole 2,000-point pool
    (synthetic) or a fixed random 2,000-point subset of the MAGIC pool. The formulas were checked against
    Simon et al. (TMLR 2023, arXiv:2110.03922, Eqs. 1, 6-10, 12; App. B.2). Primary prediction: the
    off-training-set corrected MSE when the training points belong to the eigen-sample (synthetic), the
    plain prediction for MAGIC; both are stored.
27. **JAX workaround**: PennyLane 0.43.2 cannot be imported next to JAX 0.11.2 (installed in the venv for
    other projects). `qlowdata/__init__.py` imports PennyLane once with JAX hidden and then removes the
    block (keeping it would break SciPy's array-API helpers). The venv itself is not modified.
28. **Bitwise reproducibility of the data**: dataset generation and the statevector cache run with
    BLAS/OpenMP pinned to one thread; multi-threaded LAPACK changed 2 of 56,080 MAGIC values in the last bit.
    Rebuilding on the same machine is bit-identical. Across platforms (Windows vs Linux builds of the same
    packages) labels and indices are identical and floating-point features differ by at most 6e-13; the
    committed `data/processed` files are the ones generated on the Windows PC used for the runs.
29. **Cross-platform check**: 228 smoke runs repeated on Linux (same package versions) selected the same
    hyperparameters with identical CV AUCs; test AUCs agreed to within 2e-4 (libsvm round-off).
30. **Long runs on Windows**: `qlowdata.run` asks Windows not to sleep while it runs
    (SetThreadExecutionState); runs are resumable in any case.

## Changes during the run (2026-10-17)
31. **Stall.** The first stage-6 session stopped making progress after 80 VQC-L4 (d = 8) runs, N <= 256, when the
    PC went to sleep; the SetThreadExecutionState request (#30) did not prevent it on this machine. Sleep while
    plugged in was set to "Never" and the launcher now warns when it is not. The 80 finished runs are kept.
32. **Optional GPU backend for the VQC** (`--vqc-device cuda`, a command-line runtime setting, not part of the
    config hash). Same simulator (PennyLane default.qubit, torch interface, backprop, parameter broadcasting),
    same float64/complex128 precision, same initial parameters (always drawn on the CPU generator), same
    training loop; tensors simply live on the GPU. cuBLAS is put in deterministic mode. The CPU path of the
    new code was checked to be bit-identical to the preregistered code.
    Benchmark on the RTX 5060 Ti (`scripts/bench_gpu.py`, `results/logs/bench_gpu.json`): one forward pass and
    gradient agree to 3e-16 / 2e-17; parameters after 60 Adam steps to 2.3e-9; two complete tuned runs of
    VQC-L4, d = 8 (Hidden Manifold, seed 0, N = 16 and N = 128) selected the same configuration with identical
    CV AUCs and identical train/test AUCs; final training losses differ by <= 5e-9. Time per run at N = 128:
    196 s (GPU) vs 1,696 s (one of 10 CPU workers); a second GPU process adds no throughput.
33. **Hybrid scheduling.** The grid is split into units (dataset, d, seed, model, N) that processes claim
    atomically (`results/tier1/claims/`). One GPU process takes VQC units (d = 8 first, largest N first); 9 CPU
    workers take the cheapest units first and leave VQC d = 8, N = 1024 to the GPU. VQC runs are therefore
    computed partly on the CPU and partly on the GPU; each run's JSON records `vqc_device` and `worker_role`.
    Given #32 the analysis treats all runs identically. Run results do not depend on which process computes a
    unit (test: tests/test_scheduler.py).
34. **Time estimate revised.** Measured per-run CPU times at full load grow faster than the stage-5 timing run
    suggested (VQC-L4, d = 8: 801 s at N = 64, 1,693 s at N = 128). Simulating the remaining grid from these
    measurements gives about 100-180 h on the CPU alone and about 53-63 h with the hybrid scheme.


## Amendment during the run (2026-10-18)
35. **Amendment 1, compute budget: the VQC at d = 8 runs to N = 512 only** (requested by the author, 2026-10-18).
    This is a deviation from the preregistered grid; it will be listed as such in RESULTS.md.
    * *Rule.* VQC-L1 and VQC-L4 at d = 8 use N in {8, ..., 512}. Every other model, and the VQC at d = 4, keeps
      N = 8 ... 1024. Dropped: 200 of the 22,000 planned runs (2 models x 4 datasets x 25 seeds at N = 1024); the
      scheduled grid has 21,800 runs. The rule lives in `configs/compute_budget.yaml`, read by `qlowdata.run` and
      `qlowdata.analysis`; `configs/tier1.yaml` and its hash `abba29e129210e69` are unchanged, because the rule
      decides which runs exist, not how any run is computed. `--no-budget` (both programs) restores the
      preregistered grid, e.g. to complete the cell later.
    * *Why.* Run time. VQC-L4, d = 8, N = 1024 took a median 1,334 s per run on the GPU (23 runs; about 20,000 s
      on a CPU worker), and VQC-L1 at that size about 5 min. Simulating the 1,171 runs still missing (measured
      per-unit times, hybrid scheduler) gave about 50 h without the cap and about 28 h with it.
    * *When, and what was known.* During the run, with 20,829 of 22,000 runs finished. The decision was based on
      the run times in the logs; the Section 4 analysis had not been run (no `results/tier1/analysis` existed).
      The analysis changes below were tested on synthetic results only.
    * *Runs finished before the amendment outside the cap* (VQC-L4, d = 8, N = 1024, the first seeds of each
      dataset) stay on disk and in `runs_all.parquet`. They are left out of every test, table and figure,
      because the cell is incomplete and partial seeds would unbalance the paired comparisons, and are listed in
      `analysis/outside_budget_runs.csv` (descriptive only); their compute is kept in `cost_table.csv`.
      PREREGISTRATION.md says "No run is excluded"; that sentence was written for failed runs, and this
      exclusion is recorded here as part of the deviation.
    * *Analysis rules, fixed now before any analysis.*
      - AULC of a capped model = trapezoid of test AUC over log2 N for N = 8 ... 512, divided by 6
        (preregistered: 8 ... 1024, divided by 7). `aulc_per_seed.csv` has an `N_max` column.
      - A paired comparison of two models with different N ranges uses the AULC of both over their common
        range (N <= 512); `paired_tests_aulc.csv` and `h3_win_loss.csv` record it as `N_max_aulc`. This
        concerns, at d = 8: the 8 VQC contrasts against the best classical model (H3), the 8 against RBF-SVM and
        the 16 QSVM-VQC contrasts on full-range AULC (exploratory). The best classical model of each panel is
        still chosen on full-range AULC (classical models are not capped).
      - H2b at d = 8: gain VQC-L4 - VQC-L1 over N <= 512 (both capped). H1c (crossover N*) at d = 8 is
        evaluated up to N = 512. The exploratory power-law fits for the VQC at d = 8 use 7 values of N.
      - Unaffected: H1a and H1b (N <= 64), H2a (separate KRR runs), H4a (N = 16), H4b (kernel models).
      - *Sensitivity analysis (pre-specified):* every model in every panel truncated at N <= 512, so all AULCs
        share one range (this includes d = 4, where the VQC has data up to N = 1024), and every decision rule
        applied again. Outputs: `analysis/sensitivity_N_le_512/` and
        `analysis/sensitivity_verdict_comparison.csv`. Both are reported; the main analysis is the one above.
    * *Scheduling.* The units reserved for the GPU process are now VQC at d = 8, N = 512, the largest left, so
      the GPU starts there. Progress lines count runs of the scheduled grid (x/21,800).
36. **"-dirty" in the recorded commit.** Runs so far record `git_commit = 0501bbd...-dirty`. The only working-tree
    differences from that commit were line endings: five smoke and timing output tables (`figures/smoke/*.csv`,
    `results/timing/*.csv`), written on Windows with CRLF, same content as committed. Code, config, tests,
    vendored code and raw data matched the commit (the launcher checks this before every session). The five files
    were rewritten with LF endings on 2026-10-18, so runs from the next session on record a clean commit.
