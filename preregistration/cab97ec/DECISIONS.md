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
