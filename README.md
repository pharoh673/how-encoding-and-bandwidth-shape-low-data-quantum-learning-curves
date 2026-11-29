# Feature-map dependence of low-data learning curves in quantum classifiers

Reproduction package for article revision **main_7.8** and its supplement.

[Article](manuscript/main_7.pdf) · [Supplement](manuscript/main_7_supplement.pdf) · [Reproduce the results](reproduce/README.md) · [Preregistration records](preregistration/README.md)

## Abstract

How do quantum classifiers learn as labelled examples accumulate? In
preregistered noiseless simulations, we compared quantum kernels,
variational circuits and five tuned classical baselines on Hidden Manifold,
Two Curves, MAGIC telescope events and a circuit-labelled control. The
benchmark pairs runs across 25 seeds at four and eight qubits, with 8 to
1,024 labelled examples. Eight-qubit variational circuits ran through 512
examples.

On the ordinary tasks, quantum models showed no consistent low-data
advantage over the test-selected classical comparators. The registered
equivalence comparison between angle kernels and their named tuned RBF
counterparts passed in 10 of 12 ordinary-task comparisons at a 0.01 AULC
margin. Four-qubit Two Curves favoured RBF. Post hoc, both alternative
grids narrowed the absolute ZZ–Angle AULC difference in both kernel
families. All ten Holm-significant variational-circuit wins in the
preregistered small-sample comparison were against the ZZ kernel SVM.

On the four-qubit circuit-labelled control, the ZZ kernel SVM reached
median AULCs of 0.871 on the primary grid and 0.510 on the width-matched
grid, which omitted the generating bandwidth. The primary-grid score
was 0.538 at eight qubits. For the tested circuit order, the one-layer
single-qubit readout is exactly insensitive to the first input, which
complicates interpretation of the depth gain on four-qubit Two Curves.

## Figures

![The angle and ZZ feature maps, variational circuits and readout choices](manuscript/previews/architecture.png)

**Circuit layouts.** The benchmark varies the feature map, circuit depth and readout.

![Test AUC learning curves across training sizes for four- and eight-qubit panels](manuscript/previews/learning_curves_and_gaps.png)

**Learning curves.** Paired test AUCs as the labelled training sets grow on the three ordinary tasks and the circuit-labelled control.

![Kernel ridge AULC as a function of bandwidth, with cross-validated points](manuscript/previews/bandwidth.png)

**Bandwidth sensitivity.** The fixed-bandwidth sweeps and cross-validation selections show where the ZZ and angle kernels recover or lose AULC.

## Reproduce

Use Python 3.12 in an isolated environment. For a replay of the archived
fits, install the TeX tools and fonts listed in the reviewer instructions.

```console
python -m pip install -r requirements-replay.txt
python reproduce/run.py quick
```

The reviewer guide also covers a reduced smoke test and a resumable full
refit. Both write their outputs to a separate work directory.

[Preregistration](PREREGISTRATION.md) · [Decision log](DECISIONS.md) · [Data and results](results/) · [Compute environment](reproduce/ENVIRONMENT.md) · [Release checks](reproduce/VALIDATION.md) · [File inventory](RELEASE_MANIFEST.json)

## Contact

Repository maintainer and contact for code and reproduction questions

Farhad Amanolahi, [farhadamaniphysics@gmail.com](mailto:farhadamaniphysics@gmail.com)
