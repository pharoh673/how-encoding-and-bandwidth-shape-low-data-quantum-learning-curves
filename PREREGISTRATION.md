# Preregistration — Tier 1 experiment

**Thesis:** Quantum Machine Learning in the Low-Data Regime: Sample-Efficiency and Generalization of QSVM and VQC
**Written:** 2026-10-16, before the full Tier 1 run. Committed to git before `scripts/run_stage6.ps1` is
started; that script refuses to run if this file, the config or the code differ from the committed version.
**Config:** `configs/tier1.yaml`, config hash `abba29e129210e69` (stored with every run).
**Claim type:** inductive bias and sample complexity on exact statevector simulators. No claim of
computational quantum advantage is made or tested.

## What was seen before writing this document (pilot, not part of the confirmatory results)

* Smoke run on the author's PC: Ad-hoc ZZ and Hidden Manifold, d = 4, N in {16, 64}, 3 seeds, all 11 models, random-label
  test (`results/smoke`). It used plain-permutation random labels; the confirmatory run uses decorrelated labels
  (DECISIONS.md #9).
* Timing run: Hidden Manifold, seed 0, d = 8 (N = 64, 256, 512) and d = 4 (N = 512) (`results/timing`).
* Two choices were made after seeing the pilot: the decorrelated random-label scheme and the H4 accuracy measure
  (DECISIONS.md #9, #25). Every other choice was fixed before the pilot. All interpretations of the design are
  listed in DECISIONS.md.

## Design (summary; the config is authoritative)

* Datasets x d: Hidden Manifold (m = 3), Two Curves (D = 5, offset 0.1, noise 0.05), Ad-hoc ZZ (Havlicek 2019,
  d qubits, margin Delta = median |m|: 0.1687 at d = 4, 0.0424 at d = 8), MAGIC Gamma Telescope (UCI magic04,
  standardise -> PCA(d)); d in {4, 8}. Synthetic pool 2,000 / test 2,000 (balanced); MAGIC pool 14,020 /
  stratified test 5,000.
* N in {8, 16, 32, 64, 128, 256, 512, 1024}, balanced, nested across N, identical for all models; 25 seeds.
* 11 models: QSVM-ZZ, QSVM-Angle, QKRR-ZZ, QKRR-Angle, VQC-L1, VQC-L4, RBF-SVM, RBF-KRR, GBDT, MLP, LogReg.
* Tuning: exactly 12 configurations per model (asserted in code), inner stratified k-fold CV on the training set
  (k = min(5, N/2) for N <= 16, k = 3 otherwise; folds shared by all models), selection by AUC of the pooled
  out-of-fold predictions, refit on the full training set. The test set is used only for the final evaluation.
* Random-label test at N in {16, 64}: hyperparameters selected on the true labels are reused.

## Primary outcome and general rules

* Primary performance metric: **test ROC AUC**. Sample efficiency: **AULC** = trapezoid of test AUC over log2 N
  (N = 8 ... 1024) divided by the log2 range (7), per seed.
* Paired comparisons use the 25 seeds as pairs (same training subsets for every model).
* Tests: two-sided Wilcoxon signed-rank; Holm correction within each family named below; alpha = 0.05.
  Effect sizes: median paired difference with a percentile bootstrap 95% CI (10,000 resamples, seed 2026).
* No run is excluded. Failed VQC runs (train AUC < 0.6) are flagged and kept in every analysis.
* A "panel" is one dataset x d combination (8 panels).

## H1 — QSVM vs VQC at small N

*Statement:* for N <= 64, QSVM >= VQC with lower seed variance; a re-uploading VQC may overtake at larger N.

* Contrasts: {QSVM-ZZ, QSVM-Angle} x {VQC-L1, VQC-L4} in each panel = 32 contrasts.
* Statistic: partial AULC over N in {8, 16, 32, 64}; Wilcoxon, Holm over the 32 contrasts.
* **H1a (QSVM >= VQC) is supported** if no contrast shows VQC significantly better (Holm p < 0.05 with negative
  median QSVM - VQC difference) **and** the median paired difference QSVM - VQC is >= 0 in at least 24 of the 32
  contrasts (75%).
* **H1b (lower seed variance) is supported** if the across-seed IQR of test AUC, averaged over N <= 64, is lower
  for the QSVM than for the VQC in at least 24 of the 32 contrasts. Paired bootstrap CIs are reported.
* **H1c (crossover, descriptive):** N* = smallest N from which the median paired difference VQC - QSVM in test
  AUC stays > 0 for every larger N; reported per contrast (none if it never happens). No decision rule.

## H2 — kernel learning curves follow spectral theory; depth helps most on Two Curves

* Fixed-hyperparameter KRR learning curves (true labels, the same nested subsets, 25 seeds): QKRR-ZZ and
  QKRR-Angle at gamma in {0.5, 1, 2}; RBF-KRR at c in {0.3, 1, 3} with gamma_rbf = c / (d Var(pool)); alpha = 0.01.
* Eigenlearning prediction (Simon et al. 2023; Canatar et al. 2021), formulas checked against the paper:
  kappa from sum_i lambda_i/(lambda_i+kappa) + alpha/kappa = N; L_i = lambda_i/(lambda_i+kappa);
  E_0 = N/(N - sum L_i^2); E = E_0 sum_i (1-L_i)^2 v_i^2, with lambda_i the eigenvalues of K/M on a 2,000-point
  eigen-sample (the synthetic pool; a fixed 2,000-point subset of the MAGIC pool) and v_i the target coefficients
  in the normalised eigenbasis. Primary prediction: off-training-set corrected E_OTS = (M E - N E_tr)/(M - N),
  E_tr = alpha^2/(N^2 kappa^2) E, for synthetic data (training points lie in the eigen-sample); E for MAGIC.
* **H2a is supported** if R^2 between log(mean measured test MSE over seeds) and log(primary prediction), pooled
  over all panels, kernels, parameters and N, is >= 0.90. R^2 per kernel and per dataset, and with the
  uncorrected prediction, are reported.
* **H2b (VQC depth helps most on Two Curves) is supported** if, at both d, the median per-seed AULC gain
  VQC-L4 - VQC-L1 is largest on Two Curves **and** the bootstrap 95% CI of (median gain on Two Curves - median
  gain on dataset X) lies above 0 for each of the other three datasets.
* Descriptive: kernel spectra, kernel-target alignment and off-diagonal concentration at the selected gamma.

## H3 — quantum models win only on quantum-structured data

* In each panel the **best tuned classical model** is the classical model (RBF-SVM, RBF-KRR, GBDT, MLP, LogReg)
  with the highest median AULC. Each of the 6 quantum models is compared with it on per-seed AULC: Wilcoxon,
  Holm over the 48 contrasts. Win = quantum significantly better; loss = classical significantly better;
  otherwise tie.
* **H3 is supported** if (i) on Ad-hoc ZZ at least one quantum model wins at d = 4 and at d = 8, and (ii) no
  quantum model wins on Hidden Manifold, Two Curves or MAGIC at either d.
* Also reported (separate Holm family of 48): each quantum model vs RBF-SVM.

## H4 — memorisation and complexity measures

* **H4a is supported** if, at N = 16, the median (over seeds) random-label **training accuracy at threshold 0**
  is >= 0.90 for every one of the 11 models in every panel. Training AUC and the accuracy at the out-of-fold
  threshold are reported alongside; N = 64 is reported descriptively.
* **H4b:** over all true-label runs of the 6 kernel models (all panels and N), Spearman rho between the
  generalisation gap (train AUC - test AUC) and sqrt(s_K/N) (s_K = y^T (K + alpha I)^-1 y at the selected
  regulariser: alpha for KRR, 1/(2C) for SVM), compared with rho between the gap and sqrt(T/N) (T = recorded
  parameter count). **Supported** if rho_sK > rho_T and the 95% bootstrap CI of rho_sK - rho_T (resampling seeds as
  clusters, 2,000 resamples) excludes 0. Reported as well: s_K at the fixed alpha_ref = 1e-3, rho_T over all 11
  models, and each dataset separately.

## Exploratory (no decision rules)

Learning curves (median, IQR); paired tests of each quantum model vs RBF-SVM and vs the best classical model on
AULC; power-law fits eps(N) = a N^-alpha + eps_inf to eps = 1 - AUC per seed (median, bootstrap CI);
N_target = smallest N reaching 90% of the best model's median AUC at N = 512 (and a chance-corrected variant);
geometric difference g_CQ (ZZ vs RBF, Angle vs RBF, 500 pool points, every gamma, c and lambda); cost table
(wall time for tuning and final fit, simulator and hardware-equivalent circuit counts).

## Changes after this commit

Any change to the config, code or analysis after this commit is recorded with its date and reason in
DECISIONS.md and visible in the git history; results produced under a different config hash are kept apart.
