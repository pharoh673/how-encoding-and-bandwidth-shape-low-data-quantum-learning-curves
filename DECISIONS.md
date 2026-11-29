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
36. **"-dirty" in the recorded commit** (corrected 2026-10-25). 20,935 of the 21,800 analysed runs record
    `<commit>-dirty`: all 20,762 analysed runs of commit 0501bbd (2026-10-17) and the 173 runs of commit 2b7bd92
    finished between 2026-10-18 01:35 and 03:40 (Tehran time). The remaining 865 runs record a clean commit: the 80
    of the first launch (5deacd3) and the 785 finished from 2026-10-18 12:24 on. In every case the only differences
    between the working tree and the commit were line endings in tracked output files that the runs never read:
    the five smoke and timing tables (`figures/smoke/*.csv`, `results/timing/*.csv`, written on Windows with CRLF)
    and, after the amendment commit, the two GPU benchmark files. Git reported them as modified because the index
    recorded the size of the other line-ending version. Code, config, tests, vendored code and raw data matched the
    commit; the launcher checks this before every session. The earlier text of this entry said the 01:26 session of
    2026-10-18 would record a clean commit; it did not. The index was refreshed on the PC at about 12:24 that day.

## Follow-up analyses, registered before running (2026-10-25)
37. **Exploratory follow-ups M1-M5 and O1.** Registered here, in a commit made before any of them was run. They do
    not change the preregistered verdicts (RESULTS.md). Their results go to `FOLLOWUP_RESULTS.md`,
    `results/followup/` and `results/robustness_bandwidth/`, and are reported as exploratory. Settings are in
    `configs/followup.yaml` and `configs/robustness_bandwidth.yaml`; data seeds for new values of d follow the
    existing pattern generator_seed = 100 (dataset id + 1) + d (HM 100 + d, TC 200 + d, Ad-hoc 300 + d).
    * **M2, spectral diagnostics of the existing kernel runs** (`scripts/spectral_diagnostics.py`). For every
      true-label run of the 6 kernel models, the training Gram K at the selected hyperparameter is rebuilt from
      the statevector cache (RBF: from the recorded gamma_rbf). From its eigenpairs (mu_i, u_i):
      d_eff(lambda) = sum_i mu_i / (mu_i + lambda) at the selected regulariser (lambda = alpha for KRR,
      1/(2C) for SVM, as for s_K), also divided by N; centred KTA
      <HKH, yy^T> / (||HKH||_F ||yy^T||_F), with H = I - 11^T/N; target power p_i = (u_i^T y)^2 / N, its
      cumulative curve, k_90 (smallest k with 90 % of the power), and the decomposition
      s_K / N = sum_i p_i / (mu_i + lambda). Spearman correlations of the generalisation gap (train AUC - test
      AUC) with each measure are reported pooled and within (dataset, d, N) cells (mean over cells), as for H4b.
      **MAGIC H2a check:** eigenlearning is recomputed with eigen-samples of M = 2,000, 4,000 and 8,000 nested
      random points of the MAGIC pool (fixed seed), and, as a diagnostic only, with the 5,000-point test set as
      the eigen-sample. Rule: if the median signed relative error on MAGIC moves at least halfway to 0 for
      M = 8,000 or for the test-set sample, the 8-13 % under-prediction is attributed to the eigen-sample;
      otherwise to effects the theory does not model (label noise on independent points, finite N).
    * **M1, bandwidth and regularisation robustness** (`configs/robustness_bandwidth.yaml`, config hash
      `cd13d8158700ff07`). The
      6 kernel models are rerun on the full Tier 1 grid (true labels, same data, seeds, folds and protocol, 12
      configs each), with gamma in {2^-5, 2^-3, 2^-1, 2}, RBF c in {0.03, 0.3, 3, 30}, SVM C in {1, 10, 100} and
      KRR alpha in {1e-4, 1e-2, 1}. **Branch rule** for the paper: take the 12 contrasts QSVM-ZZ vs RBF-SVM and
      QKRR-ZZ vs RBF-KRR (both on the widened grid) in the 6 non-Ad-hoc panels (HM, MAGIC, TC x d = 4, 8), with
      the statistic median over seeds of the paired AULC difference (ZZ - RBF, N = 8 ... 1024).
      **Branch A, "collapse"**: difference >= -0.01 in at least 10 of 12 contrasts (tuned to a small enough
      bandwidth, the entangling kernel behaves like a classical smooth kernel).
      **Branch B, "misaligned"**: difference < -0.01 in at least 10 of 12 (the ZZ bias stays misaligned even at
      small bandwidth). Otherwise **"mixed"**, reported per panel. Also reported: grid-edge rates on the widened
      grid and comparisons with the preregistered grid.
      **Dense fixed-bandwidth curves** (`scripts/bandwidth_curves.py`): KRR with alpha chosen by the same inner
      CV from {1e-4, 1e-2, 1} at each fixed gamma in {2^-6, 2^-5, ..., 2^1} (ZZ and Angle), and RBF at
      c in {0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30}; all 8 panels, N = 8 ... 1024, 25 seeds; AULC per bandwidth.
      **Small-gamma analysis of the ZZ map:** with u = gamma x, the pair phases are
      (pi - u_i)(pi - u_j) = pi^2 - pi (u_i + u_j) + u_i u_j. To first order in gamma the state moves along
      x-independent generators around the fixed state Phi(0), so
      K(x, x') = 1 - gamma^2 (x - x')^T G (x - x') + O(gamma^3), with G the Fubini-Study metric of Phi at u = 0.
      Prediction: as gamma -> 0 the ZZ kernel approaches the stationary anisotropic Gaussian
      exp(-gamma^2 Delta^T G Delta). Checked numerically (G by finite differences) by the deviation of K_ZZ from
      that Gaussian as a function of gamma.
    * **M3, scaling with d without training** (`scripts/dsweep.py`). d = 2 ... 12 (MAGIC: PCA, d <= 10; HM:
      d >= 3; Ad-hoc: uniform inputs on [0, pi]^d, without the label-margin acceptance step), 500 preprocessed
      pool points per dataset, gamma in {2^-5, 2^-3, 2^-1, 1, 2}: off-diagonal mean and variance and effective
      rank (participation ratio) of the ZZ and Angle Grams, against the Haar value 1/2^d. VQC: variance over 128
      random initialisations theta ~ U[0, 2pi) (as in training) of d<Z_0>/d theta_k, averaged over parameters k
      and over 8 inputs per dataset, for L in {1, 4} and gamma in {0.25, 1}. Fit of log variance vs d for d >= 4
      (slope with CI). Expected, not a decision rule: exponential decay for ZZ at gamma >= 1 and for the VQC;
      no exponential decay for Angle at small gamma.
    * **M4, double-descent location** (`scripts/double_descent.py`). Fixed alpha = 0.01; QKRR-ZZ and QKRR-Angle at
      gamma in {0.5, 1, 2}, and RBF-KRR at c in {0.3, 1, 3} as a control without finite rank; all 4 datasets; 25
      seeds; d in {3, 4, 5}; N in {16, 27, 32, 48, 64, 81, 96, 128, 192, 243, 256, 384, 512, 768, 1024}, plus
      {1536, 2048} at d = 5. For odd N the +1 class gets (N + 1)/2 points; subsets stay nested.
      Data: d = 4 reuses the Tier 1 data (pool 2,000); d = 3 is new with pool 2,000; d = 5 is new with a
      synthetic pool of 4,000. Synthetic test sets are 2,000 points; MAGIC keeps its 14,020 / 5,000 split.
      Eigenlearning theory: eigen-sample = the synthetic pool (OTS correction) or 4,000 random MAGIC pool points.
      **Predictions** (rank bounds: span of the embedded density matrices <= 4^d for ZZ, 3^d for the real
      product states of Angle):
      **P1:** for QKRR-ZZ at gamma in {1, 2}, mean test MSE over seeds is maximal over the N grid at exactly
      N = 4^d (64, 256, 1024) on HM, TC and MAGIC, and on Ad-hoc at gamma = 1. Ad-hoc at gamma = 2 is the
      oracle kernel; there the prediction is a curve without an interior peak.
      **P2:** for QKRR-Angle the maximum lies at N <= 3^d (27, 81, 243).
      **P3:** RBF-KRR has no maximum at N = 4^d beyond what its smooth spectrum gives.
      Scored as the number of (dataset, gamma, d) cells meeting P1 and P2 exactly.
    * **O1, classical models on explicit ZZ phase features (Ad-hoc, d in {4, 8})** (`scripts/phase_features.py`).
      Features are computed at the generating scale (raw coordinates u = 2x in [0, 2pi]):
      (a) the d + d(d-1)/2 phases u_i and (pi - u_i)(pi - u_j);
      (b) cos and sin of each of those phases.
      Each set is scaled to [0, pi] by the same robust min-max fitted on the pool. The 5 classical models
      (RBF-SVM, RBF-KRR, GBDT, MLP with the Tier 1 widths, LogReg) use their preregistered 12-config grids and
      the same folds, seeds and N grid (true labels). **Rule:** if any classical model on either feature set
      comes within 0.01 AULC of QSVM-ZZ or QKRR-ZZ at d = 4 (paired median difference >= -0.01), the Ad-hoc "win"
      is reproducible by classical feature engineering. If all stay at least 0.05 below at both d, the win needs
      the (U_Phi H)^2 interference structure, at least relative to these classical function classes. Anything
      in between is reported as such.
    * **M5, equivalence and per-N statistics** (`scripts/equivalence_tests.py`). TOST with margin 0.01 AULC on
      per-seed AULC (VQC at d = 8 on the common range N <= 512) for QSVM-Angle vs RBF-SVM, QKRR-Angle vs
      RBF-KRR, QSVM-Angle vs VQC-L4 and QKRR-Angle vs VQC-L4 in all 8 panels. Two one-sided Wilcoxon
      signed-rank tests; p_TOST = max of the two. Holm within the Angle-vs-RBF family (16) and within the
      Angle-vs-VQC family (16). Equivalence is declared at adjusted p_TOST < 0.05; 90 % bootstrap CIs are also
      reported. Per-N tables: median test AUC with 95 % bootstrap CI per model, panel and N, and paired per-N
      differences for the same contrasts (descriptive).
    * Figures F1-F6 for the paper are produced by `scripts/make_figures.py` from these outputs.
38. **Execution notes for the follow-ups of #37** (2026-10-25). Nothing here changes a registered setting or rule.
    * **Where they ran.** M1-M5 and O1 were computed in a Linux container from commit `cab97ec`, with the
      follow-up scripts not yet committed (Python 3.12.3; numpy, scipy, scikit-learn, pandas, PennyLane and
      pennylane-lightning at the versions pinned in `requirements.txt`; torch 2.10.0 CPU build). Scripts and
      outputs are committed together in the next commit. Every output folder has a provenance file with the config
      hash, the commit and the package versions; `scripts/run_followups.ps1` reruns everything on the Windows PC.
      Cross-platform agreement: the Grams rebuilt for M2 reproduce the s_K and KTA values stored by the PC runs to
      3e-13 and 4e-16, and the post-hoc MAGIC check below recomputes the 3,600 MAGIC H2 test MSEs exactly.
      Rebuilding the Tier 1 datasets on Linux gives the same arrays up to 1 ulp in a few entries (6 of 8,000 for
      HM at d = 4; max 8.9e-16), so `tests/test_data.py::test_generator_seed_reproducibility`, which asks for
      bitwise equality, fails on Linux for HM, TC and MAGIC and passes on the PC. No analysis rebuilds data: every
      step loads the saved processed files (checksummed), and the new follow-up datasets (`data/followup/`) are
      committed so that the PC uses the same arrays.
    * **"-dirty" on part of the M1 rerun.** The prepare step of `qlowdata.run` rewrote `data/CHECKSUMS.sha256` on
      Linux with the same hashes in a different order (path sorting differs between the two file systems), so git
      saw a modified tracked file. The first 286 of the 9,600 runs in `results/robustness_bandwidth` record
      `cab97ec-dirty`; the file was restored during the run and the other 9,314 record `cab97ec`. Data and code were
      identical for all of them. Fix: `prepare()` now compares the checksum lines as a sorted list and rewrites
      the file only when a hash or a path differs.
    * **Simulator for the M3 VQC gradients.** PennyLane adjoint differentiation took about 1.5 s per gradient,
      too slow for 128 initialisations x 8 inputs x 4 datasets x d = 2 ... 12. M3 uses `qlowdata.followup.fast_vqc`,
      a batched PyTorch statevector simulation of the same circuit (per-layer rotations fused into one 2 x 2 gate
      per qubit, CNOT ring as a basis permutation, readout <Z_0>), differentiated with torch autograd. It
      reproduces the training circuit to 7e-16 (checked at the start of every M3 run and in
      `tests/test_followup.py`). Tier 1 results are unaffected.
    * **O1 restart.** The O1 job was stopped by a 2-hour limit of the container session after 173 of 500 tasks
      and restarted; finished tasks are skipped from their part files, so nothing was recomputed or lost.
    * **O1 MLP input layer.** The Tier 1 MLP takes its input size from the qubit count d; on the phase features it
      takes it from the feature count (10 / 20 at d = 4, 36 / 72 at d = 8). Widths, grid and training are
      unchanged.
    * **Not registered: VQC-L1 does not depend on x_0.** With one layer, the CNOT ring maps the readout Z_0 to
      Z_1 Z_2 ... Z_{d-1} (Heisenberg picture), so the output ignores everything that acts on qubit 0 before the
      ring: its data rotation and its trainable rotations. The gradient with respect to the qubit-0 parameters is
      exactly 0 (M3: variance ~1e-33), and VQC-L1 is a model of d - 1 of the d features. Shown in
      `tests/test_followup.py`. It is a property of the preregistered ansatz, not a bug; it does not change any
      verdict and is reported as a caveat wherever VQC-L1 appears.
    * **Post-hoc diagnostics, not registered,** reported as such in `FOLLOWUP_RESULTS.md`:
      (a) `scripts/magic_balance_check.py`: eigenlearning with a class-balanced MAGIC eigen-sample, against the H2
      fits scored on a class-balanced test subset (H2 training sets are balanced; the MAGIC pool and test set are
      not);
      (b) `scripts/anisotropy_check.py`: ZZ at gamma = 2^-8, 2^-7, RBF at c = 0.001, 0.003, and an RBF with the
      anisotropy of the small-gamma ZZ metric, to test the mechanism behind the M1 "mixed" branch;
      (c) `scripts/light_cone_check.py`: RBF-SVM and RBF-KRR without x_0 (and without x_{d-1} as a control), to
      measure how much the VQC-L1 light cone can contribute to the H2b depth gain.

## Registered follow-ups R2-R6, registered before running (2026-10-27)
39. **Registered follow-ups R2-R6** (requested by the author on 2026-10-27, after the pre-writing audit, verdict B).
    Registered here, together with their configs, in a commit made before any of them was run; the code, the
    pre-launch tests and the launcher follow in the next commit, also before launch. They are reported as
    registered follow-ups; the preregistered verdicts do not change. Nothing beyond R2-R6 is run (the audit's
    S1-S9 are skipped).
    * **Where things are.** Settings: `configs/r39/*.yaml` (generated from `configs/tier1.yaml` by
      `python -m qlowdata.r39 make-configs`). Config hashes: R2 `1ce35bddb70952ae`; R3 S = 100 `50daec7b10d55886`,
      S = 1,000 `413c170a49a796de`, S = 10,000 `12732bc968a1252b`; R4 `3ba2120b5028e1d3`; R5 k = 1
      `eb3c71f9f8045be7`, k = 2 `31a34f7d1c30a9c4`; R6 `0ecc6ae6e5b90305`. Code: `src/qlowdata/models.py` (new models,
      finite-shot Grams, width-matched grid), `src/qlowdata/run.py` (panels, filters, runtime cap),
      `src/qlowdata/guard.py` (operational stop rules), `src/qlowdata/r39.py` (R4 rule, pilot projection,
      status). Pre-launch tests: `tests/test_r39.py`. Launcher: `scripts/run_r39.ps1` (status:
      `scripts/r39_status.ps1`, safe stop: `scripts/r39_stop.ps1`). New results go only to `results/r39/` and the
      new R5 data to `data/r39/`; `results/tier1/runs_all.parquet` and every other Tier 1 or follow-up file is
      only read (the launcher compares SHA-256 hashes before and after; a config of an `r39_*` experiment
      cannot write outside `results/r39/`).
    * **Common protocol (as Tier 1).** 12 configurations per model; nested CV with the shared folds
      (k = min(5, N/2) for N <= 16, k = 3 for N >= 32); selection by pooled out-of-fold AUC (ties: first in grid
      order); threshold maximising balanced accuracy on the pooled OOF scores; refit on the whole training set;
      N = 8 ... 1024; 25 seeds with the Tier 1 training subsets; true labels only (no random-label runs).
      AULC = trapezoid of test AUC over log2 N divided by the log2 range. Paired comparisons on per-seed AULC:
      median paired difference with a percentile bootstrap 95 % CI (10,000 resamples, seed 2026), two-sided
      Wilcoxon signed-rank, Holm within the family named. **TOST**: margin **0.01 AULC** (registered), two
      one-sided Wilcoxon tests, p_TOST = the larger, equivalence at Holm-adjusted p_TOST < 0.05; margins 0.005
      and 0.02 are reported as sensitivity (descriptive). The Tier 1 runs (exact kernels, preregistered grids)
      are the reference arms where a contrast needs them.
    * **New models are appended to the model registry** (`utils.ALL_MODELS`): `VQC-ZZ-L4` (MODEL_ID 11) and
      `VQC-L1-AllZ` (MODEL_ID 12). The 11 Tier 1 models keep ids 0-10, so no existing seed stream shifts;
      `utils.MODELS` (the Tier 1 list used by the Tier 1 analysis) is unchanged. Initial parameters come from
      SeedSequence([base, dataset id, d, seed, N, model id, config id]) as for every VQC.
    * **R2, ZZ-encoded VQC (`VQC-ZZ-L4`), the explicit counterpart of QSVM-ZZ.**
      *Model.* The QSVM-ZZ feature map exactly, |phi(gamma x)> = (U_Phi(gamma x) H^d)^2 |0> (`EMBEDDINGS["zz"]`,
      2 repetitions, all qubit pairs, input scaled by gamma), applied once; then 4 trainable layers, each Rot(theta)
      on every qubit followed by the CNOT ring (i -> i + 1 mod d); no re-uploading; output a <Z_0> + b. Loss,
      Adam, 300 full-batch steps, theta ~ U[0, 2 pi), a = 1, b = 0 at the start, threshold rule and folds as
      VQC-L4; 3dL + 2 parameters (50 at d = 4, 98 at d = 8). The feature-map state is read from the statevector
      cache that QSVM-ZZ uses and loaded with `qml.StatePrep` (default.qubit, torch, backprop); no gradient flows
      into it, so the circuit is the same as applying the feature map gate by gate.
      *Pre-launch tests* (`tests/test_r39.py`): (i) the state after the feature map equals
      `statevectors("zz", x, gamma)` to 1e-12 for every gamma of the grid at d = 4 and 8, the StatePrep circuit
      equals the gate-by-gate circuit to 1e-12, and the states a run reads equal `statevectors` of its own
      training and test points to 1e-12; (ii) the output depends on every x_i: changing any single x_i by 0.3
      changes the output by more than 1e-4 (d = 4 and 8), the opposite of the VQC-L1 light-cone result of #38;
      (iii) stacked training equals separate training; (iv) on the PC, the GPU and CPU training trajectories
      agree to 1e-9.
      *Grid.* gamma in {0.25, 0.5, 1, 2} (the preregistered QSVM-ZZ grid) x learning rate in {0.01, 0.03, 0.1}.
      *Data.* d = 4 on Hidden Manifold, Two Curves, MAGIC and Ad-hoc ZZ, N = 8 ... 1024; d = 8 on Ad-hoc ZZ only,
      N = 8 ... 512 (the Amendment 1 cap). Tier 1 processed data and statevector caches. 975 runs.
      *Backend.* As Tier 1; one GPU process (DECISIONS #32-33 backend) is reserved the d = 8 runs at N >= 256 and
      then continues downward, the CPU workers take the cheapest runs first.
      *Registered rule.* Per panel (5 panels), the median over seeds of the paired AULC difference VQC-ZZ-L4 -
      QSVM-ZZ with its bootstrap 95 % CI; AULC over N = 8 ... 1024 at d = 4 and over the common range
      N = 8 ... 512 at d = 8 (N <= 256 if the fallback below applies). (a) If the difference is at least +0.02
      with the CI above 0 in 2 or more of the 4 d = 4 panels, or on Ad-hoc d = 8: "model family matters for the
      entangling encoding", and the title changes. (b) If it lies within +-0.02 in at least 3 of the 4 d = 4
      panels and on Ad-hoc d = 8: the title holds for both encodings. (c) Otherwise: mixed, reported per panel
      with its sign. (a) takes precedence if both hold. Also reported, descriptive: VQC-ZZ-L4 vs VQC-L4 (same
      family, different encoding), VQC-ZZ-L4 vs QKRR-ZZ, per-N medians and generalisation gaps.
      *Fills.* Figure 2a (new rows), Table 2, the second paragraph of 4.2, the RQ2 sentence of the abstract, the
      title, and a Discussion paragraph set against Schuld et al. (2021) and Jerbi et al. (2023).
    * **R2 pilot and registered fallback.** Pilot = the R2 runs of seed 0 at every N on Hidden Manifold d = 4
      (8 runs) and Ad-hoc ZZ d = 8 (7 runs); they are part of the R2 grid and are kept. The GPU runs Ad-hoc
      d = 8 at N = 256 and 512, 9 CPU workers the other 13. *Projection* = the pilot's wall time + the simulated
      makespan of the remaining R2 runs under the hybrid scheduler (one GPU process; 9 CPU workers that join after
      R3-R5, whose duration is estimated from the Tier 1 median run times plus 0.5 s per run), with per-run times
      from the pilot (a cell the pilot did not time on a device is scaled from the nearest timed N on that device
      by (N + 64)). **If the projection exceeds 13 h, d = 8 is capped at N <= 256** (Ad-hoc d = 8 then has
      N = 8 ... 256; 950 runs). The decision and the numbers are written to `results/r39/r2_fallback.json`
      before the full R2 starts and are kept on resume. If any of the 15 pilot runs is missing, R2 is not
      launched and the other runs go on (reported).
    * **R3, finite-shot fidelity kernels.** *Estimator:* each estimated Gram entry is K_hat = Binomial(S, K) / S,
      with K the exact fidelity, i.e. the probability of the all-zero outcome of the compute-uncompute circuit.
      Training Gram: diagonal exactly 1, entries i < j drawn and mirrored, then projected onto the positive
      semidefinite cone (negative eigenvalues set to 0) before any use; CV folds are slices of this one matrix and
      the refit reuses it. Test Gram: every entry drawn independently. One seeded stream per (dataset, d, seed,
      N, embedding, gamma, split, S): SeedSequence([base, dataset id, d, seed, N, 39003, embedding (0 ZZ,
      1 Angle), round(gamma 2^20), split (0 train, 1 test), S]); it does not depend on the model, so QSVM and
      QKRR of one embedding see the same estimate. Kernel diagnostics use the estimated Gram.
      *Models and grid:* QSVM-ZZ, QSVM-Angle, QKRR-ZZ, QKRR-Angle on the preregistered 12-setting grids,
      re-tuned by inner CV on the estimated Grams. *Data:* all 8 panels, N = 8 ... 1024, 25 seeds.
      **Shot counts S in {100, 1,000, 10,000}**, one config each (3 x 6,400 = 19,200 runs).
      *Registered predictions, scored and reported whatever they show:* P3a: at S = 1,000 the Angle kernels lose
      less than 0.01 AULC: median over seeds of the paired difference (exact Tier 1 run - S = 1,000 run) < 0.01
      in each of the 16 (QSVM-Angle, QKRR-Angle) x panel cells; reported as the number of cells. P3b: ZZ at d = 8
      falls to chance at S <= 1,000: median AULC of QSVM-ZZ and QKRR-ZZ <= 0.55 in each of the 4 d = 8 panels at
      S = 100 and at S = 1,000 (16 cells). *Interpretation:* where P3a fails, every "equivalent" sentence about
      the Angle kernels carries a shot caveat. *Fills:* an appendix figure (AULC vs shots, exact = S -> infinity),
      a Limitations sentence and one Discussion sentence on the cost of estimating concentrated kernels.
    * **R4, CV-tuned bandwidth grid matched by kernel width.** *Rule (no labels, no test data):* for each family
      (ZZ, Angle, RBF) and panel, 500 unlabelled pool points (drawn without replacement with
      SeedSequence([base, dataset id, d, 39004])); the 4 bandwidths at which the median off-diagonal kernel value
      on those points is 0.9, 0.6, 0.3 and 0.1: first crossing on a log grid with 10 points per decade (ZZ and
      Angle from 1e-4, RBF from 1e-6), then 30 bisection steps in log bandwidth, rounded to 4 significant digits.
      The values are fixed in `configs/r39/r4.yaml` (computed once from the committed data; achieved medians in
      `configs/r39/r4_bandwidths.csv`); the launcher re-checks them on the PC (median within 0.002 of the target).
      For ZZ and Angle the bandwidth is gamma; for RBF it is the absolute gamma_RBF of exp(-gamma_RBF |x - x'|^2)
      (not the Tier 1 c / (d Var(X_train)) scaling), so the matched width holds for every training set.
      *Grid:* the 4 bandwidths x SVM C in {1, 10, 100} or KRR alpha in {1e-4, 1e-2, 1} (the M1 regularisation
      grids) = 12. *Models and data:* the 6 kernel models, all 8 panels, N = 8 ... 1024, 25 seeds (9,600 runs);
      own statevector cache (`data/r39/cache_r4`). The preregistered grid stays primary; R4 is a third bandwidth
      grid chosen after the results were seen and is labelled so.
      *Registered analysis:* (i) the M1 branch rule on the R4 grid: the 12 contrasts QSVM-ZZ vs RBF-SVM and
      QKRR-ZZ vs RBF-KRR in the 6 non-Ad-hoc panels, statistic = median paired AULC difference (ZZ - RBF):
      branch A "collapse" if >= -0.01 in at least 10 of 12, branch B "misaligned" if < -0.01 in at least 10 of 12,
      otherwise mixed; (ii) TOST (margin 0.01) of QSVM-Angle vs RBF-SVM and QKRR-Angle vs RBF-KRR on the R4 grid
      in all 8 panels, Holm within the 16 (as M5); the registered question is Two Curves d = 4.
      *Interpretation:* if Angle stays at least 0.01 AULC below RBF on Two Curves d = 4 (median paired difference
      <= -0.01), the "grid edge" explanation of that exception is deleted; if the branch on R4 is not A, the
      stretched-Gaussian explanation of the remaining ZZ gap is reported as weakened.
    * **R5, new instances of the two synthetic generators.** *Data:* Hidden Manifold and Two Curves with
      generator seed = Tier 1 seed + 1,000 k, k = 1, 2 (HM 1104 / 1108 and 2104 / 2108, TC 1204 / 1208 and
      2204 / 2208 at d = 4 / 8); pool 2,000 and test 2,000, balanced, independent draws, Tier 1 preprocessing;
      built once and committed under `data/r39/r5_k*/` with their own checksum files (#38: a rebuild on another
      platform can differ in the last bit). Dataset ids stay 0 and 1, so the training-subset seeds are those of
      Tier 1. *Models:* the 6 kernel and the 5 classical models, i.e. QSVM-ZZ, QSVM-Angle, QKRR-ZZ, QKRR-Angle,
      RBF-SVM, RBF-KRR, GBDT, MLP, LogReg, on the preregistered grids; no VQC. N = 8 ... 1024, 25 seeds
      (2 x 7,200 = 14,400 runs). *Registered analysis, per instance (Tier 1 = k 0, k 1, k 2):* (i) TOST
      (margin 0.01) of QSVM-Angle vs RBF-SVM and QKRR-Angle vs RBF-KRR in the 4 panels, Holm within the 8
      contrasts of the instance; (ii) each quantum kernel model vs the panel's best classical model (H3 rule:
      highest median AULC among the 5 classical models), Wilcoxon, Holm over the 16 contrasts of the instance,
      win / loss / tie; the spread across the three instances is reported. *Interpretation:* if on a new instance
      Angle is not equivalent to RBF, or the ZZ shortfall reverses (a Holm-significant QSVM-ZZ or QKRR-ZZ win
      against the best classical model), the generality sentence is qualified accordingly.
    * **R6, VQC-L1 that sees every feature (`VQC-L1-AllZ`).** *Model:* VQC-L1 (one re-uploading layer) with the
      readout (1/d) sum_i <Z_i> instead of <Z_0>; output a (1/d) sum_i <Z_i> + b; everything else as VQC-L1
      (grid gamma x learning rate, 14 parameters at d = 4). *Pre-launch test:* the output depends on every x_i,
      and, as a control, the Tier 1 VQC-L1 does not depend on x_0. *Data:* Two Curves d = 4, N = 8 ... 1024,
      25 seeds (200 runs). *Analysis (descriptive):* paired AULC VQC-L1-AllZ - VQC-L1 and VQC-L4 - VQC-L1-AllZ on
      Two Curves d = 4 (median, CI): how much of the d = 4 depth gain (H2b) the light cone accounts for.
      Expected, not a decision rule: VQC-L4 stays ahead of VQC-L1-AllZ (CI above 0).
    * **Order (registered schedule, `scripts/run_r39.ps1`).** Pre-launch tests (the whole suite including
      `tests/test_r39.py`, then the R4 bandwidth check), data and caches, the R2 pilot, the projection and the
      fallback decision; then the full R2 on the GPU while 9 CPU workers run R3 (S = 100, 1,000, 10,000), R4, R5
      (k = 1, 2); then the CPU workers join R2; then R6; then a leftover pass on 10 workers. Every finished run is
      a part file; rerunning the launcher skips finished runs and redoes unfinished ones. Windows sleep is
      switched off for the session and restored at the end.
    * **Operational stop rules** (`src/qlowdata/guard.py`); never on results. (1) More than 5 % of the units
      finished by a process failed (an exception or a non-finite test AUC), evaluated once 20 units have
      finished. (2) A unit has run longer than max(3 x reference, 10 min); the reference of an R2 unit is the
      pilot's run time for the same (d, N, device), otherwise the Tier 1 median run time of the same model (base
      model VQC-L4 for VQC-ZZ-L4, VQC-L1 for VQC-L1-AllZ) at (d, N), or twice its value at N/2 if that is larger;
      a unit without any reference stops at 12 h. (3) The STOP file `results/r39/STOP` (safe stop by the author).
      Rules 1 and 2 stop the experiment concerned (both its processes; exit codes 4 and 5) and the launcher goes
      on with the others; the STOP file stops everything (exit code 6). A restart clears the stop marks and
      redoes the unfinished units.
    * **Fixed now:** the shot counts {100, 1,000, 10,000}; TOST margin 0.01 (0.005 and 0.02 as sensitivity);
      the R2 thresholds +-0.02 and the CI rule; the 13 h projection threshold and the N <= 256 cap; the R4
      targets {0.9, 0.6, 0.3, 0.1} on 500 points; the R5 seeds; the stop-rule constants (5 %, 20 units, 3 x,
      10 min, 12 h). The analysis script is written after the runs and applies exactly these rules; any departure
      will be listed as a deviation.
40. **Execution notes for #39** (2026-10-28). Nothing here changes a registered setting or rule.
    * **First session interrupted.** Started 2026-10-28 00:02 (Tehran time) at commit `0512b2b`; the pilot
      finished at 00:19 (projection 5.4 h, no fallback; `results/r39/r2_fallback.json`). At 02:15 the launcher
      window received a stop from outside (PowerShell "pipeline has been stopped"; the GPU window ended at the
      same time, most likely a Windows restart or closed windows). Finished at that point: the 15 pilot runs, R2
      Ad-hoc d = 8 N = 512 seeds 1-15, R3 S = 100 and S = 1,000 (6,400 runs each). The launcher's clean-up ran
      (sleep settings restored, STOP written). Restarted 11:58 with the same command; finished runs were skipped.
    * **Result loop was the bottleneck, not the workers.** After every finished unit the parent process re-listed
      every part file and re-read every claim file of the experiment (for the progress count and the run-time
      watchdog). With thousands of short kernel runs this cost about 0.7 s per unit on the PC, so R3 took about
      1.3 h per shot count instead of about 0.5 h; the workers had finished long before the log did. Fixed in the
      next commit: the progress count is incremental (re-read from disk every 2 min), the run-time rule is checked
      only by the watchdog thread with each claim read once, and the git commit and package versions are cached
      per worker for 10 min. No computation changes (models, tuning, kernels, data untouched); runs finished after
      the restart on the new commit record that commit.
41. **Completion and analysis of #39** (2026-10-28). Nothing here changes a registered setting or rule.
    * **Completion.** All 44,375 registered runs finished: R2 975, R3 3 x 6,400, R4 9,600, R5 2 x 7,200, R6 200, one
      config hash per experiment, no unit raised an error, no non-finite test AUC. The operational stop rules never
      fired; the only stops were the external interruption at 02:15 and the STOP request for #40. R2 fallback not
      applied (projection 5.4 h <= 13 h), so Ad-hoc ZZ at d = 8 runs to N = 512 as registered. R2: 137 runs on the
      GPU (RTX 5060 Ti), 838 on CPU workers. Commits recorded: `0512b2b` (R3, the R2 pilot and the first 43 R2
      runs, the first 687 R4 runs) and `4d83e13` (the rest); no run records "-dirty". The Tier 1 flag
      `failed_run` (train AUC < 0.6) marks 207 runs (R3 11, R4 125, R5 71); all are kept, as in Tier 1.
      Combined tables: `results/r39/<experiment>/runs_all.parquet`.
    * **Analysis** (`scripts/r39_analysis.py` -> `results/r39/analysis/`), written after the runs, rules as
      registered. Readings of the registration text: (i) R5 "the 6 kernel and the 5 classical models" = the 9
      distinct models (RBF-SVM and RBF-KRR belong to both groups); (ii) R5 instance k = 0 applies the R5 rule to the
      Tier 1 runs of Hidden Manifold and Two Curves; (iii) the R3 exact arm and the R2 / R6 Tier 1 arms are the
      Tier 1 runs of the same model and seed (preregistered grid, true labels, VQC at d = 8 to N = 512).
    * **Post hoc, not registered:** the audit checks of 2026-10-27 (`scripts/audit_posthoc_checks.py` ->
      `results/r39/analysis/audit_posthoc/`) and A1, the MAGIC class-balance check over 5 subsamples
      (`scripts/magic_balance_subsamples.py`).
