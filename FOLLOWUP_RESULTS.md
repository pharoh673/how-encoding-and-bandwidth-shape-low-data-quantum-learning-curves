# Follow-up results (exploratory)

These analyses were registered in DECISIONS.md #37 (commit `cab97ec`) before any of them was run. They do not
change the preregistered verdicts in `RESULTS.md`. Execution notes and deviations: DECISIONS.md #38. Analyses
marked **[post hoc]** were not registered; they were added after seeing the registered results and are reported as
such.

Paper strategy: Route A (mechanistic spectral account) with Route C (diagnostic critique), see
`POSTRUN_REVIEW.md`. The outline fixed by these results is at the end of this file.

Unless stated otherwise: medians over 25 seeds, 95 % percentile-bootstrap CIs (10,000 resamples), AULC = trapezoid
of test AUC over log2 N, N = 8 ... 1024, divided by the log2 range. "Paired difference" = median over seeds of the
per-seed AULC difference.

## Summary

| step | question | outcome |
|---|---|---|
| M6 | clean confirmatory record | `RESULTS.md`; "-dirty" explained and corrected (DECISIONS.md #36) |
| M2 | why did s_K fail (H4b)? | identity s_K/N = R(lambda)/lambda: it measures unexplained label power, not capacity |
| M2 | MAGIC under-prediction (H2a) | not the eigen-sample (registered rule); [post hoc] half of it is a class-balance mismatch (R^2 0.56 -> 0.78) |
| M1 | is the ZZ deficit a bandwidth artefact? | **branch "mixed"** (4 of 12 contrasts within 0.01); widening recovers 0.02-0.11 AULC |
| M1 | what is ZZ at small gamma? | an anisotropic Gaussian, G = aI + b11^T, stiffest along the feature sum |
| M1 | [post hoc] what makes the branch mixed? | HM, MAGIC: grid edge + ~0.005 anisotropy cost; TC d = 4: a worse bias at every gamma |
| M3 | scaling with d | exponential concentration (ZZ) and gradient decay (VQC, ~x0.5 per qubit); Angle not at small gamma |
| M4 | double descent at the rank bound | P1 22/24, P2 36/36, P3 36/36 cells |
| O1 | can classical phase features reproduce the Ad-hoc win? | no: all classical models stay at chance (0.35 below ZZ at d = 4); rule outcome "in between" because of d = 8 |
| M5 | is Angle equivalent to RBF (and to VQC-L4)? | equivalent within 0.01 AULC in 14/16 (and 11/16) contrasts |
| [post hoc] | does the VQC-L1 light cone confound H2b? | at d = 4, partly (x_0 is worth 0.10 AULC on TC); not at d = 8 |

## M6: confirmatory record

* `RESULTS.md` states the preregistered rule, numbers and verdict of each hypothesis verbatim from
  `results/tier1/analysis/verdicts.json`, with Amendment 1 and construct-validity notes.
* DECISIONS.md #36 now gives the exact cause and extent of the "-dirty" flag: 20,935 of 21,800 runs, all written
  between 2026-10-18 01:35 and 03:40 (Tehran), caused by line-ending differences in tracked output files the runs
  never read. Code and data were unchanged.
* DECISIONS.md #37 registers M1-M5 and O1 with their decision rules, committed before any of them ran.

## M2: spectral diagnostics of the 9,600 kernel runs

Rebuilt training Grams reproduce the s_K and KTA values stored by the Tier 1 runs (computed on the Windows PC) to
3e-13 and 4e-16. Outputs: `results/followup/m2_spectral/`.

**Why s_K failed (H4b, opposite sign).** With eigenpairs (mu_i, u_i) of K and target power
p_i = (u_i^T y)^2 / N,

    s_K / N = sum_i p_i / (mu_i + lambda) = R(lambda) / lambda,   R(lambda) = sum_i p_i lambda / (mu_i + lambda),

an exact identity (max deviation 2e-13 in the data). R is the target power the model leaves unlearned at the
regulariser. So sqrt(s_K/N) is unexplained label variance divided by the regulariser: it is large for smooth
kernels on noisy labels at small lambda, and pinned near 1/sqrt(1 + lambda) for identity-like Grams (ZZ at d = 8)
whatever the labels. Median s_K/N: ZZ 0.7-1.2, Angle 1.9-8.6, RBF 2.2-6.8. A kernel that memorises (ZZ) looks
"simple" by this measure, which is why it ranked the gaps backwards.

Spearman correlation with the generalisation gap (train AUC - test AUC), all 6 kernel models:

| measure | rho pooled | rho within (dataset, d, N) cells |
|---|---|---|
| sqrt(s_K/N) (H4b) | -0.16 | -0.30 |
| sqrt(T/N) (H4b, SVM only) | +0.45 | +0.21 |
| **d_eff(lambda) / N** | **+0.61** | **+0.55** |
| residual power R(lambda) | -0.19 | -0.49 |
| k_90 / N | +0.60 | +0.08 |
| centred KTA | -0.09 | -0.19 |
| uncentred KTA | +0.12 | +0.31 |

d_eff(lambda)/N = (1/N) sum_i mu_i/(mu_i + lambda), the fraction of directions the regularised fit can use, is the
best single predictor of the gap, pooled and within cells (KRR only: +0.69 / +0.58). Centring reverses the sign of
KTA within cells. The training labels are balanced, so they are orthogonal to the constant mode; the off-diagonal
mean inflates ||K||_F without adding alignment, and the uncentred KTA tracks bandwidth as much as alignment.

**MAGIC H2a check (registered rule).** Median signed relative error of the eigenlearning prediction on MAGIC
(144 points: 2 d x 9 kernels x 8 N):

| eigen-sample | median signed rel. error | R^2 (log) |
|---|---|---|
| Tier 1 (M = 2,000) | -0.097 | 0.559 |
| new random M = 2,000 | -0.111 | 0.517 |
| M = 4,000 | -0.094 | 0.703 |
| M = 8,000 | -0.083 | 0.731 |
| test set (M = 5,000, diagnostic) | -0.094 | 0.692 |

Rule: attribute the bias to the eigen-sample if the error moves at least halfway to 0 (to -0.049) at M = 8,000 or
with the test-set sample. It moves to -0.083 and -0.094. **Outcome: the under-prediction is not an eigen-sample
artefact**; by the registered rule it is attributed to effects the theory does not model. A larger eigen-sample
does improve the fit of the curve shapes (R^2 0.56 -> 0.73). A label-noise floor (sigma^2 = E[1 - f*(x)^2] = 0.60
at d = 4 and 0.48 at d = 8, f* from a cross-fitted GBDT on the pool) over-corrects to +0.21.

**[post hoc] Class-balance mismatch** (`scripts/magic_balance_check.py`, `magic_balanced*.csv`). The H2 training
sets are class-balanced (N/2 per class), but the MAGIC pool, eigen-sample and test set keep the natural ratio
(65 % gamma); the synthetic pools are balanced. Eigenlearning assumes training and test points come from the
eigen-sample distribution, so on MAGIC the theory was asked to predict a shifted test distribution. Recomputing
with a balanced eigen-sample (2,000 per class) and scoring the same fixed-alpha fits on a balanced test subset
(all 1,758 hadron events + 1,758 random gamma events):

| prediction / measurement | median signed rel. error | R^2 (log) |
|---|---|---|
| Tier 1 (natural-ratio eigen-sample / full test set) | -0.097 | 0.559 |
| balanced eigen-sample / balanced test subset (like for like) | -0.049 | 0.782 |
| balanced eigen-sample / full test set | -0.016 | 0.830 |

The like-for-like comparison halves the bias and raises R^2 from 0.56 to 0.78; the remaining 5 % is still several
times the synthetic-data error (|median| <= 0.007 on HM, TC and Ad-hoc). The recomputed full-test MSEs equal the
Tier 1 values exactly (max difference 0), a cross-platform reproduction of the 3,600 MAGIC H2 fits. For the paper:
about half of the MAGIC shortfall of H2a comes from the mismatch between balanced training sets and an unbalanced
test distribution, which the theory does not model; with it removed, MAGIC is predicted with R^2 = 0.78 and a 5 %
bias.

## M1: bandwidth and regularisation robustness

Outputs: `results/robustness_bandwidth/` (9,600 runs, config hash `cd13d8158700ff07`),
`results/followup/m1_robustness/`, `results/followup/m1_dense/`.

**Registered branch rule.** 12 contrasts (QSVM-ZZ vs RBF-SVM and QKRR-ZZ vs RBF-KRR, widened grid, 6 non-Ad-hoc
panels); A if paired difference >= -0.01 in >= 10 of 12, B if < -0.01 in >= 10 of 12, otherwise mixed.

| panel | QSVM-ZZ - RBF-SVM | QKRR-ZZ - RBF-KRR |
|---|---|---|
| HM, d = 4 | -0.002 [-0.007, -0.001] | -0.005 [-0.016, -0.001] |
| HM, d = 8 | -0.026 [-0.033, -0.017] | -0.021 [-0.029, -0.015] |
| TC, d = 4 | -0.016 [-0.031, -0.004] | -0.020 [-0.031, -0.009] |
| TC, d = 8 | -0.005 [-0.011, 0.006] | -0.008 [-0.016, 0.006] |
| MAGIC, d = 4 | -0.016 [-0.022, -0.010] | -0.019 [-0.030, -0.011] |
| MAGIC, d = 8 | -0.029 [-0.038, -0.020] | -0.025 [-0.039, -0.016] |

4 of 12 within 0.01, 8 of 12 below. **Branch: mixed.**

What the widened grid changed:
* **ZZ gains a lot.** Widened vs preregistered ZZ: +0.09 to +0.11 AULC on HM, +0.07 to +0.10 on MAGIC, +0.07 on TC
  at d = 8, +0.02 to +0.03 on TC at d = 4; Ad-hoc unchanged (|diff| <= 0.001). Most of the Tier 1 ZZ deficit was
  the bandwidth grid.
* **RBF does not.** Widened vs preregistered RBF: within 0.01 everywhere.
* **The grid edge still binds for ZZ.** ZZ selects the smallest gamma (2^-5) in 66-93 % of runs on HM and MAGIC
  and in 74-78 % on TC at d = 8. In the dense fixed-bandwidth curves the best ZZ gamma is the smallest tested
  (2^-6) on HM and MAGIC at both d.
* **Angle stays with RBF** on the widened grid (|diff| <= 0.005 except TC at d = 4, -0.017).

**Small-gamma limit of the ZZ map.** With u = gamma x the pair phases are
(pi - u_i)(pi - u_j) = pi^2 - pi(u_i + u_j) + u_i u_j. To leading order the state moves along fixed generators
around Phi(0) and K(x, x') = 1 - gamma^2 Delta^T G Delta + O(gamma^3), G the Fubini-Study metric at u = 0.
Numerically G is exactly permutation symmetric, G = a I + b 11^T:

| d | a | b | length-scale ratio sqrt((a + d b)/a) |
|---|---|---|---|
| 4 | 16.44 | 20.85 | 2.5 |
| 8 | 36.31 | 120.27 | 5.2 |

So as gamma -> 0 the ZZ kernel becomes the stationary Gaussian exp(-gamma^2 [a |Delta|^2 + b (1^T Delta)^2]): a
classical smooth kernel whose length scale along the feature-sum direction 1 is 2.5x (d = 4) and 5.2x (d = 8)
shorter than across it. The anisotropy comes from the linear pair terms -pi(u_i + u_j) Z_i Z_j, which outweigh the
single-qubit terms u_i Z_i by pi(d - 1) to 1. The Gaussian reproduces the exact kernel to 3-8 % relative error at
gamma = 2^-8; the error grows through gamma ~ 2^-5 ... 2^-4, where higher orders matter. The best isotropic RBF
fits 2-10x worse than this anisotropic Gaussian at small gamma. Because b grows faster than a with d, the same gamma
gives a narrower kernel at larger d, which is why the smallest gamma still binds at d = 8.

**Reading of the mixed branch.** The entangling kernel does collapse to a classical smooth kernel at small gamma
(the "collapse" mechanism of branch A), but to an anisotropic one whose preferred direction has nothing to do with
the labels, and the collapse needs gammas below the widened grid at d = 8. Where the grid reached the right gamma
(HM at d = 4) or ZZ works at intermediate gamma (TC at d = 8), ZZ matches RBF; elsewhere it stays 0.016 to 0.029
below. The post-hoc check below separates these causes.

**[post hoc] Test of that reading** (`scripts/anisotropy_check.py`, `results/followup/m1_anisotropy/`). Same
protocol as the dense curves, adding ZZ at gamma = 2^-8 and 2^-7, RBF at c = 0.001 and 0.003, and a "metric RBF":
an RBF kernel on Z = X (I + (b/a) 11^T)^(1/2), i.e. a tuned Gaussian with exactly the anisotropy of the
small-gamma ZZ limit, at c = 0.001 ... 30. Best fixed bandwidth per family, median AULC (chosen on test AULC, so
descriptive and optimistic for every family alike):

| panel | ZZ | metric RBF | RBF | ZZ - RBF | metric RBF - RBF | ZZ - metric RBF | ZZ gain below 2^-6 |
|---|---|---|---|---|---|---|---|
| HM, d = 4 | 0.969 (2^-7) | 0.969 | 0.972 | -0.003 | -0.003 | 0.000 | 0.000 |
| HM, d = 8 | 0.979 (2^-8) | 0.981 | 0.983 | -0.004 | -0.002 | -0.002 | +0.010 |
| MAGIC, d = 4 | 0.777 (2^-8) | 0.775 | 0.782 | -0.006 | -0.007 | +0.001 | +0.009 |
| MAGIC, d = 8 | 0.797 (2^-8) | 0.793 | 0.800 | -0.004 | -0.007 | +0.004 | +0.003 |
| TC, d = 4 | 0.839 (2^-3) | 0.850 | 0.859 | -0.020 | -0.009 | -0.011 | 0.000 |
| TC, d = 8 | 0.927 (2^-4) | 0.916 | 0.928 | -0.001 | -0.013 | +0.012 | 0.000 |

* **HM and MAGIC: collapse plus a small anisotropy cost.** ZZ does best at the smallest gamma, where it equals the
  anisotropic Gaussian (ZZ - metric RBF within 0.004). The ZZ - RBF gap at the best bandwidth (-0.003 to -0.006)
  matches the cost of imposing the ZZ anisotropy on an RBF (-0.002 to -0.007). Most of the M1 deficit on these
  panels (-0.016 to -0.029) is the lower edge of the widened gamma grid: below 2^-6 ZZ gains up to 0.010, and its
  best gamma is still the smallest tested on three panels.
* **Two Curves: a different regime.** ZZ does best at intermediate gamma (2^-4, 2^-3), outside the Gaussian limit.
  At d = 4 it stays 0.020 below RBF (the one clear "misaligned" panel); at d = 8 it matches RBF and beats the
  metric RBF.
* So the mixed branch decomposes as: grid edge (most of the HM and MAGIC deficit), a small anisotropy cost (about
  0.005 AULC), and one panel (TC, d = 4) where the entangling kernel's bias is genuinely worse at every bandwidth.

## M3: scaling with d, without training

d = 2 ... 12, 500 points per dataset. Outputs: `results/followup/m3_dsweep/`.

* **ZZ concentrates exponentially.** Off-diagonal variance of the ZZ Gram falls by a factor 0.29-0.60 per qubit at
  gamma >= 0.5 (fit over d >= 4, all four datasets) and 0.37-0.58 at gamma = 2^-3. The off-diagonal mean on HM
  falls from 0.18 (d = 3) to 0.001 (d = 12) at gamma = 0.5, and on HM the effective rank of the 500-point Gram
  reaches 449-486 of 500 at d = 8: the Gram is close to the identity. At gamma = 2^-5 there is no exponential
  decay of the variance (factor 0.85-1.39), but the mean still falls (0.94 -> 0.18 on HM), as the growing metric
  predicts.
* **Angle does not concentrate at small gamma.** Factor 1.13-1.26 per qubit at gamma <= 2^-3 (variance grows),
  0.95-1.10 at gamma = 0.5; decay only at gamma >= 1 (0.38-0.94).
* **VQC gradients decay exponentially.** Variance of d<Z_0>/d theta over 128 random initialisations: factor 0.50
  (L = 4, gamma = 0.25) and 0.51 (L = 4, gamma = 1) per qubit, SE of the log2 slope <= 0.003; from 8.3e-2 at d = 2
  to about 1e-4 at d = 12 (L = 4). L = 1: factor 0.47 and 0.41.
* VQC-L1 gradients with respect to the qubit-0 parameters are exactly 0 (variance ~1e-33): see the light-cone
  caveat below.

## M4: double descent at the rank bound

Fixed alpha = 0.01, 25 seeds, d in {3, 4, 5}, N from 16 to 1024 (2048 at d = 5) including 27, 81, 243 and
64, 256, 1024. Outputs: `results/followup/m4_double_descent/`, figure F3.

| prediction | cells met |
|---|---|
| P1: QKRR-ZZ (gamma 1, 2) peaks at N = 4^d (Ad-hoc gamma = 2: no interior peak) | **22 / 24** |
| P2: QKRR-Angle peaks at N <= 3^d | **36 / 36** |
| P3: RBF-KRR does not peak at N = 4^d | **36 / 36** |

* The two P1 misses are HM at d = 3, gamma = 1 (peak at N = 32) and TC at d = 4, gamma = 1 (peak at N = 243, the
  grid point next to 256). At gamma = 0.5 (not part of P1) the ZZ peak moves below 4^d (HM d = 4: none; TC d = 4:
  N = 192), and the theory moves it the same way.
* The peak test MSE of ZZ (gamma 1 and 2, Ad-hoc oracle excluded) is 1.1-5.1, against a median of 0.75
  (range 0.21-2.3) for RBF at N = 4^d: an interpolation spike of the finite-rank kernel.
* **Where Angle has a clear interior peak, it sits exactly at 3^d:** on Ad-hoc at gamma = 2 the peak is at
  N = 27, 81, 243 for d = 3, 4, 5. In most other cells its curve decreases from the start, so P2 is met without an
  interior peak (P2 as registered is weak for those cells).
* Eigenlearning theory places the peak at the measured N in 32 of 36 ZZ cells and 85 of 108 cells overall.

The finite rank of the fidelity kernels (4^d for ZZ, 3^d for Angle) is therefore visible in the learning curves,
at the location the rank bound predicts, and the theory of H2 reproduces it.

## O1: classical models on explicit ZZ phase features (Ad-hoc)

The 5 classical models, tuned as in Tier 1, on (a) the ZZ phases u_i and (pi - u_i)(pi - u_j) at the generating
scale and (b) their cosines and sines (10 / 20 features at d = 4, 36 / 72 at d = 8). 4,000 runs. Outputs:
`results/followup/o1_phase_features/`. Reference: Tier 1 QSVM-ZZ and QKRR-ZZ (preregistered grid).

| d | ZZ kernel AULC | best classical on phase features | paired difference | classical on Tier 1 inputs |
|---|---|---|---|---|
| 4 | 0.871 (QSVM), 0.868 (QKRR) | 0.512 (RBF-KRR, trig phases) | -0.354 / -0.352 | 0.505-0.512 |
| 8 | 0.538 (QSVM), 0.539 (QKRR) | 0.502 (RBF-SVM / LogReg, trig phases) | -0.032 / -0.034 | 0.496-0.500 |

All 10 (model, phase-feature set) combinations are 0.35-0.37 below ZZ at d = 4 and 0.03-0.04 below at d = 8. The
phase features change nothing: every classical model stays at chance with or without them (test AUC 0.51-0.54 at
N = 1024, d = 4), although GBDT, MLP and RBF-KRR fit the training sets (median train AUC 0.98-1.00).

**Registered rule:** "within 0.01 at d = 4" is far from met, so the win is not reproducible by this feature
engineering. "At least 0.05 below at both d" is met at d = 4 but not at d = 8, where ZZ itself is only 0.04 above
chance. **Outcome: in between, by the letter of the rule;** in substance the d = 4 result is unambiguous. The Ad-hoc
labels depend on the phases only through the interference of the two (U_Phi H) layers, i.e. through products of
many phase exponentials; first-order phase features (and their cosines and sines) do not expose that structure to
these classical function classes. This supports reading H3 as "the kernel's inductive bias matches the generating
circuit", not "the data have a simple hidden feature".

## M5: equivalence tests and per-N tables

TOST, margin 0.01 AULC, two one-sided Wilcoxon tests, Holm within each family of 16; VQC at d = 8 over N <= 512.
Outputs: `results/followup/m5_equivalence/` (`tost.csv`, `per_N_auc.csv`, `per_N_contrasts.csv`).

| family | equivalent (Holm p_TOST < 0.05) | not shown equivalent |
|---|---|---|
| QSVM-Angle vs RBF-SVM | 7 / 8 | TC d = 4: -0.023 [90 % CI -0.025, -0.016] |
| QKRR-Angle vs RBF-KRR | 7 / 8 | TC d = 4: -0.015 [-0.021, -0.012] |
| QSVM-Angle vs VQC-L4 | 5 / 8 | MAGIC d = 8 (+0.008), TC d = 4 (-0.002, CI to -0.010), TC d = 8 (+0.009) |
| QKRR-Angle vs VQC-L4 | 6 / 8 | MAGIC d = 8 (-0.006, CI to -0.016), TC d = 4 (+0.003, CI to +0.014) |

* **Angle is statistically equivalent to RBF** within 0.01 AULC in 14 of 16 contrasts, with median differences of
  0.000-0.003. The exception is Two Curves at d = 4. There Angle selects the largest gamma (2, the top of both
  grids) in 62-86 % of the M1 runs, and the dense curves put its best gamma at the largest value tested: most
  likely a grid edge rather than a different bias.
* **Angle is equivalent to VQC-L4** in 11 of 16. The five others also have point estimates within 0.01
  (|diff| <= 0.009) but CIs that reach past the margin; in two of them (QSVM-Angle on MAGIC and Two Curves at
  d = 8) Angle is slightly better and the CI excludes 0.
* Per N, |median difference| <= 0.01 in 75-100 % of panels at every N for Angle vs RBF, and in 62-100 % for Angle
  vs VQC-L4; the misses are mostly at N = 8-16, at N = 1024 and on Two Curves.

So the product-state embedding behaves, at every N tested, like a tuned classical Gaussian kernel, and the
shallow VQC on the same encoding behaves like both.

## Light-cone caveat on VQC-L1 [post hoc]

With one layer, the CNOT ring maps the readout Z_0 to Z_1 ... Z_{d-1}, so VQC-L1 cannot use feature x_0
(DECISIONS.md #38; `tests/test_followup.py`; M3 gradients exactly 0). Part of the H2b depth gain L4 - L1 may then be
the value of x_0 rather than of depth. `scripts/light_cone_check.py` measures that value with RBF-SVM and RBF-KRR,
tuned as in Tier 1 (800 runs), with x_0 removed and, as a control, x_{d-1} removed. Outputs:
`results/followup/light_cone/`.

| panel | AULC lost without x_0 (SVM / KRR) | without x_{d-1} (SVM / KRR) | H2b depth gain L4 - L1 |
|---|---|---|---|
| TC, d = 4 | **0.103 / 0.103** | 0.003 / 0.002 | 0.204 |
| TC, d = 8 | 0.004 / 0.003 | -0.001 / -0.001 | 0.135 |
| HM, d = 4 | 0.000 / -0.004 | 0.019 / 0.016 | 0.009 |
| HM, d = 8 | 0.000 / 0.000 | 0.007 / 0.006 | 0.009 |
| MAGIC, d = 4 | -0.004 / 0.003 | 0.008 / 0.007 | 0.002 |
| MAGIC, d = 8 | 0.004 / 0.013 | 0.000 / 0.001 | -0.007 |
| Ad-hoc, d = 4 / 8 | <= 0.003 | <= 0.004 | <= 0.001 |

* On **Two Curves at d = 4** the first coordinate carries information no other coordinate does: classical models
  lose 0.10 AULC without it, against 0.002 without the last one. VQC-L1 is blind to exactly that coordinate, so a
  substantial part of the 0.204 depth gain there may be "seeing x_0", not depth.
* At **d = 8** x_0 is not special on Two Curves (0.003), so the 0.135 depth gain there is not explained by the light
  cone. H2b requires the Two Curves gain to be the largest at both d; at d = 8 that holds without this confound.
* **Consequence for the paper:** the H2b verdict stands as preregistered, but its d = 4 magnitude is confounded;
  the depth effect should be quoted from d = 8, and VQC-L1 should be described as a (d - 1)-feature model. The
  same caveat applies wherever VQC-L1 enters (H1 contrasts, F1, F6).

## Figures

`figures/paper/` (PDF + PNG), from `scripts/make_figures.py`:

* F1 learning curves (ZZ, Angle, VQC, RBF) per panel;
* F2 bandwidth: dense fixed-bandwidth AULC vs gamma with the best RBF and the metric Gaussian (post hoc), and the
  off-diagonal mean of the Gram vs gamma;
* F3 double descent at 4^d and 3^d with eigenlearning theory (M4);
* F4 scaling with d: kernel concentration and VQC gradient variance (M3);
* F5 diagnostic critique: KTA centring, s_K identity, d_eff/N, geometric difference vs realised advantage;
* F6 VQC depth (H2b) and Two Curves learning curves.

## Paper outline (locked by these results)

**M1 branch outcome: mixed** (4 of 12 contrasts within 0.01). The paper therefore does not claim that a tuned ZZ
kernel "is" an RBF kernel, nor that its bias is misaligned everywhere. It claims what M1 and its post-hoc check show:
(i) most of the Tier 1 ZZ deficit is the bandwidth grid; (ii) at small gamma the ZZ kernel is a classical
anisotropic Gaussian, G = aI + b11^T, and on HM and MAGIC that limit explains the remaining gap (about 0.005 AULC);
(iii) Two Curves at d = 4 is the one panel where the entangling kernel is worse at every bandwidth. Claim type is
unchanged: inductive bias and sample complexity on exact simulators, no quantum advantage.

Working title: *What fidelity kernels and shallow VQCs learn from little data: a spectral account, and a critique
of common diagnostics.*

1. **Introduction.** Low-data advantage claims for QSVM and VQC; our question (inductive bias, sample complexity);
   preregistration; contributions (spectral account; bandwidth limit of the ZZ kernel; rank-induced double
   descent; diagnostic critique).
2. **Setup.** HM, TC, MAGIC, Ad-hoc ZZ; d in {4, 8}; N = 8 ... 1024; 11 models; nested-CV protocol; exact
   statevector simulation; preregistration, Amendment 1, follow-ups registered before running.
3. **Confirmatory results** (RESULTS.md; F1). H1a/H1b not supported, H2a/H2b/H3 supported, H4a/H4b not supported.
4. **Spectral account I: curves follow the spectrum** (H2a, M2). Eigenlearning predicts fixed-alpha KRR curves
   (R^2 0.98-0.99 on synthetic data); MAGIC: half the shortfall is the class-balance mismatch; d_eff(lambda)/N
   predicts the generalisation gap.
5. **Spectral account II: finite rank and double descent** (M4, F3). Peaks at N = 4^d (ZZ) and 3^d (Angle), 22/24
   and 36/36 cells, placed by the theory; practical advice (regularise, avoid N near the rank).
6. **Spectral account III: bandwidth** (M1, F2). Widening recovers 0.02-0.11 AULC; the small-gamma ZZ kernel is an
   anisotropic Gaussian; decomposition of the mixed branch (grid edge, anisotropy cost, TC d = 4). Angle is a
   classical product kernel, equivalent to RBF within 0.01 AULC in 14/16 contrasts (M5).
7. **Scaling with d** (M3, F4). Exponential concentration of the ZZ Gram and of VQC gradients (about x0.5 per qubit);
   the bandwidth that avoids concentration is the one where ZZ is classical.
8. **Where the quantum structure helps** (H3, O1). Ad-hoc ZZ: a 0.35 AULC win at d = 4 that explicit phase features
   do not give to any of 5 classical models; it needs the interference of the two encoding layers.
9. **Diagnostic critique** (Route C; F5, F6). s_K/N = R(lambda)/lambda (why H4b failed); KTA centring reverses the
   sign; geometric difference vs realised advantage; random-label fitting (H4a); the VQC-L1 light cone and its
   effect on H2b at d = 4; a checklist for low-data QML benchmarks (bandwidth range, centred alignment, rank vs N,
   light cones, class balance in theory checks, equivalence tests rather than "no significant difference").
10. **Limitations.** Simulators only; d <= 8 for training; four datasets; one entangling map and one ansatz family;
    the post-hoc analyses (class balance, anisotropy, light cone) are labelled as such.
