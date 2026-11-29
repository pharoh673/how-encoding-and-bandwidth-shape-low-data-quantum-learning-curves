# Results: Tier 1 confirmatory analysis

Thesis: *Quantum Machine Learning in the Low-Data Regime: Sample-Efficiency and Generalization of QSVM and VQC.*
Claim type: inductive bias and sample complexity on exact statevector simulators; no claim of computational quantum
advantage.

* Preregistration: `PREREGISTRATION.md`, commit `96c165a` (2026-10-16), not modified since.
* Config: `configs/tier1.yaml`, hash `abba29e129210e69`. All 21,800 analysed runs carry it.
* Analysis: `python -m qlowdata.analysis --config configs/tier1.yaml --results results/tier1 --out figures/tier1`
  (code at commit `2b7bd92`), run automatically at the end of stage 6 on 2026-10-19. Outputs are in
  `results/tier1/analysis/` (tables, `verdicts.json`) and `figures/tier1/`.
* Execution ledger (completeness, failures, compute, provenance): `RUN_SUMMARY_COMPACT.md`.

The verdicts below are the output of the preregistered decision rules, reproduced unchanged. Notes that go beyond
the rules are marked **[exploratory]**. Medians over 25 seeds; brackets are 95 % percentile-bootstrap CIs
(10,000 resamples, seed 2026). AULC = trapezoid of test AUC over log2 N divided by the log2 range.

## Summary

| hypothesis | verdict |
|---|---|
| H1a: QSVM >= VQC for N <= 64 | not supported |
| H1b: QSVM has lower seed variance for N <= 64 | not supported |
| H1c: crossover N* | descriptive (no rule) |
| H2a: eigenlearning predicts the fixed-hyperparameter KRR curves (R^2_log >= 0.90) | **supported** |
| H2b: VQC depth helps most on Two Curves | **supported** |
| H3: quantum models win only on quantum-structured data | **supported** |
| H4a: every model fits random labels at N = 16 | not supported |
| H4b: sqrt(s_K/N) tracks the generalisation gap better than sqrt(T/N) | not supported (opposite sign) |

The pre-specified sensitivity analysis of Amendment 1 (every model and panel truncated at N <= 512) gives the
same seven verdicts (`analysis/sensitivity_verdict_comparison.csv`).

## H1: QSVM vs VQC at small N

*Rule (PREREGISTRATION.md):* partial AULC over N in {8, 16, 32, 64} for the 32 contrasts
{QSVM-ZZ, QSVM-Angle} x {VQC-L1, VQC-L4} x 8 panels. Wilcoxon, Holm over the 32.
"H1a is supported if no contrast shows VQC significantly better ... and the median paired difference QSVM - VQC
is >= 0 in at least 24 of the 32 contrasts." "H1b is supported if the across-seed IQR of test AUC, averaged over
N <= 64, is lower for the QSVM than for the VQC in at least 24 of the 32 contrasts."

*Result:*
* VQC significantly better (Holm p < 0.05) in **10/32** contrasts; median QSVM - VQC >= 0 in **16/32**.
  **H1a not supported.**
* QSVM lower IQR in **15/32**. **H1b not supported.**

Tables: `h1_partial_aulc_tests.csv`, `h1_iqr.csv`, `h1_crossover.csv`.

**[exploratory]** The pooled count hides two opposite patterns:
* **QSVM-ZZ vs VQC:** VQC better in 10/16, QSVM better in 3/16 (Ad-hoc d = 4 against both VQCs; Two Curves
  d = 4 against VQC-L1); e.g. Hidden Manifold d = 8, partial AULC 0.730 vs 0.971.
* **QSVM-Angle vs VQC:** VQC better in 0/16, QSVM better in 4/16, 12 ties.
* Lower IQR: QSVM-Angle in 11/16, QSVM-ZZ in 4/16.
* Crossover (H1c): VQC-L4 is ahead of QSVM-Angle from N* = 128 in 4 of 8 panels, by at most 0.02 AUC.
  Against QSVM-ZZ, N* = 8 in 9 of 16 contrasts.

## H2: spectral theory and VQC depth

*H2a rule:* R^2 between log(mean measured test MSE) and log(primary eigenlearning prediction), pooled over
panels, kernels, parameters and N, must be >= 0.90.
*Result:* **R^2 = 0.966** (uncorrected prediction: 0.926; 576 points). **H2a supported.** By kernel: QKRR-Angle
0.975, RBF-KRR 0.977, QKRR-ZZ 0.878. By dataset: Hidden Manifold 0.991, Ad-hoc 0.981, Two Curves 0.978, MAGIC
0.559. Tables: `h2_r2.csv`, `h2_theory_vs_measured.csv`.

*H2b rule:* at both d, the median per-seed AULC gain VQC-L4 - VQC-L1 is largest on Two Curves, and the bootstrap
CI of (Two Curves gain - gain on X) lies above 0 for each other dataset X.
*Result:*

| | Two Curves gain | other datasets |
|---|---|---|
| d = 4 | 0.204 [0.186, 0.221] | 0.0003 (Ad-hoc), 0.009 (HM), 0.002 (MAGIC) |
| d = 8 | 0.135 [0.129, 0.168] | 0.001, 0.009, -0.007 |

Every CI of the Two Curves difference lies above 0.119 (at d = 8 over N <= 512, Amendment 1).
**H2b supported.** Table: `h2_vqc_depth_gain.csv`.

## H3: quantum models vs the best tuned classical model

*Rule:* in each panel the best classical model is the one with the highest median AULC; each of the 6 quantum
models is compared with it (Wilcoxon, Holm over 48). "H3 is supported if (i) on Ad-hoc ZZ at least one quantum
model wins at d = 4 and at d = 8, and (ii) no quantum model wins on Hidden Manifold, Two Curves or MAGIC at either
d."

*Result:* 4 wins, 26 losses, 18 ties.
* All 4 wins are on Ad-hoc, by QSVM-ZZ and QKRR-ZZ: +0.358 [0.334, 0.369] at d = 4 (vs GBDT) and
  +0.038 [0.029, 0.043] at d = 8 (vs LogReg).
* No win elsewhere (26 losses, 10 ties). **H3 supported.**

Tables: `h3_win_loss.csv`, `h3_win_loss_matrix.csv`; the family against RBF-SVM is in `paired_tests_aulc.csv`.

**[exploratory]** The Ad-hoc labels are generated by the ZZ map with gamma = 2, which is in the kernel grid, so the
wins are a positive control, not evidence of advantage. At d = 8 the matched kernel reaches AUC 0.56 at N = 256
and 0.66 at N = 1024, while every classical model stays at about 0.50.

## H4: memorisation and complexity measures

*H4a rule:* "at N = 16, the median (over seeds) random-label training accuracy at threshold 0 is >= 0.90 for every
one of the 11 models in every panel."
*Result:* 57 of 88 model x panel cells (64.8 %); the cells that fall short are LogReg, MLP, QKRR-Angle,
QSVM-Angle, RBF-KRR, RBF-SVM, VQC-L1 and VQC-L4 in at least one panel. **H4a not supported.**
Table: `h4_random_labels.csv`.

*H4b rule:* over all true-label runs of the 6 kernel models, rho_sK = Spearman(gap, sqrt(s_K/N)) must exceed
rho_T = Spearman(gap, sqrt(T/N)), with the 95 % seed-cluster bootstrap CI of rho_sK - rho_T excluding 0.
*Result:* rho_sK = -0.157, rho_T = +0.448, difference -0.605 [-0.636, -0.571]. **H4b not supported**; the effect
goes the other way. Table: `h4_gap_correlations.csv`.

### Construct-validity notes [exploratory]

These notes do not change the verdicts; they record what the tests could and could not measure.
* **H4a.** LogReg at d = 4 is linear in 4 features (VC dimension 5) and cannot fit 16 random labels in general;
  VQC-L1 has 14 parameters at d = 4. The rule ("every one of the 11 models") was therefore close to unsatisfiable
  by design. Substantive pattern:
  * GBDT, QSVM-ZZ and QKRR-ZZ fit random labels in 8/8 panels (median train accuracy 1.00), and VQC-L4 in 7/8.
  * Soft-margin SVMs, whose C was reused from the true labels, reach 0.69-1.00.
  * Random-label test AUC is 0.49-0.53 everywhere.
* **H4b.** (i) sqrt(s_K/N) > 1, i.e. the bound is vacuous, in 69.3 % of kernel runs. (ii) For KRR the recorded T
  is N, so T/N is constant; for SVM T = n_support + 1, the quantity of the leave-one-out bound, not a parameter
  count of the model class. (iii) The pooled correlations mix very different N: within (dataset, d, N) cells,
  rho_T averages +0.21 over the 6 kernels and is about -0.28 for the SVMs alone, while rho_sK averages -0.30.
  Follow-up M2 (DECISIONS.md #37) replaces s_K with spectral measures.
* **H1.** The rule pools two embeddings with opposite behaviour (see H1 above). Ties around 0 make the
  "median >= 0 in 75 %" count fragile; follow-up M5 adds equivalence tests.
* **Tuning-grid edges.** On HM, MAGIC and TC the ZZ kernels select the smallest gamma in the grid (0.25) in
  88-100 % of runs at N >= 256. SVMs, quantum and classical alike, select the largest C (10) in 57-77 % of runs.
  The ZZ results off Ad-hoc are therefore conditional on the preregistered bandwidth range. Follow-up M1 reruns
  the kernel models on a widened grid.
* **VQC-L1 (H1, H2b).** Found after the confirmatory analysis (DECISIONS.md #38): with one layer the CNOT ring
  maps the readout Z_0 to Z_1 ... Z_{d-1}, so VQC-L1 cannot use feature x_0. On Two Curves at d = 4, tuned RBF
  models lose 0.10 AULC without x_0 (0.003 at d = 8), so part of the d = 4 depth gain in H2b may be access to x_0
  rather than depth; the d = 8 gain (0.135) is not affected. Details in `FOLLOWUP_RESULTS.md`.

## Deviations from the preregistration

1. **Amendment 1, compute budget** (2026-10-18; DECISIONS.md #35):
   * VQC-L1 and VQC-L4 at d = 8 were run to N = 512 only; 200 of the 22,000 planned runs were dropped.
   * The 24 VQC-L4, d = 8, N = 1024 runs finished before the amendment are kept but not analysed
     (`outside_budget_runs.csv`).
   * Capped AULCs run over N = 8 ... 512, and pairs with different N ranges are compared on their common range.
   * Decided from run times only, before any analysis. The pre-specified sensitivity analysis changes no verdict.
2. **First launch stalled** (DECISIONS.md #31): the PC went to sleep after 80 runs. The run was resumed; nothing
   was lost or redone.
3. **GPU backend for part of the VQC runs** (DECISIONS.md #32-33): 240 VQC runs were computed on the GPU. Same
   simulator, precision, initialisation and training loop; benchmark runs gave identical selected configurations
   and AUCs.
4. **Recorded commit marked "-dirty"** for 20,935 runs because of line endings in output files the runs never
   read (DECISIONS.md #36, corrected).

No run was excluded for its outcome. Runs flagged as failed (train AUC < 0.6; 538, mostly models that cannot fit
Ad-hoc) are kept in every analysis.

## Follow-ups

Exploratory follow-ups M1-M5 and O1 were registered in DECISIONS.md #37 before they were run. Their results are
reported separately in `FOLLOWUP_RESULTS.md`.
