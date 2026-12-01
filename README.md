# How encoding and bandwidth shape low-data quantum learning curves

[Reproduce the results](https://github.com/pharoh673/how-encoding-and-bandwidth-shape-low-data-quantum-learning-curves/blob/a12680457beb60b4b4bbe2912e6ab2eb2ce3e9c6/reproduce/README.md) · [Preregistration records](preregistration/README.md)

## Manuscript 8.5

[QMI manuscript](manuscript/qmi/main_8.5_QMI.pdf) · [Online Resource 1](manuscript/qmi/ESM_1.pdf) · [LaTeX ZIP for QMI](manuscript/qmi/main_8.5_QMI_LaTeX.zip)

Run `python reproduce/build_manuscripts.py` to rebuild both manuscript layouts and their companions. The [QMI file map](manuscript/qmi/README.md) gives the upload roles, and the [local reproduction guide](reproduce/README.md) covers the data and code.

## Abstract

Can quantum classifiers learn from fewer labels than classical models? Fixed-size
benchmarks can miss early leads. Preregistered noiseless simulations paired quantum
support-vector machines (QSVMs), ridge regressors and variational quantum circuits (VQCs)
using angle or entangling Pauli-ZZ encodings with five tuned classical baselines. Across 25
seeds, four- and eight-qubit models received 8–1,024 labels (eight-qubit VQCs stopped at
512). Ordinary tasks comprised Hidden Manifold, Two Curves and simulated MAGIC (Major
Atmospheric Gamma Imaging Cherenkov) events. A ZZ-encoded circuit generated control
labels. In registered tests, angle kernels were equivalent to tuned radial-basis-function
(RBF) kernels within 0.01 in area under the learning curve (AULC) in 10 of 12 ordinary
comparisons. Four-qubit Two Curves favoured RBF. Eight-qubit ZZ kernels retained large
train–test gaps on MAGIC at 1,024 labels (preregistered). Post hoc, ZZ trailed angle
across ordinary panels on the preregistered grid, and both alternative grids narrowed the
gap. At 8–64 labels, QSVMs failed preregistered expectations to match or exceed VQC
performance. All ten Holm-significant VQC wins came against QSVM-ZZ, none against
QSVM-Angle. The one-layer readout excluded the first input (post hoc derivation),
complicating the Two Curves depth comparison. On the four-qubit control, paired median
AULC leads over test-selected boosted trees were +0.358 for QSVM-ZZ (preregistered) and
+0.261 for the four-layer ZZ VQC (registered). QSVM-ZZ median AULC reached 0.871 when
tuning included the label-generating scale. Registered width matching, chosen after the
main results, excluded that scale, yielding 0.510. Ordinary tasks showed no consistent
few-label advantage. A lead’s interpretation depends on training size, baseline and
searched bandwidths.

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

## Contributors

[Farhad Amanolahi](https://github.com/pharoh673) maintains the repository and handles code and reproduction questions. Contact [farhadamaniphysics@gmail.com](mailto:farhadamaniphysics@gmail.com)

## [Archived code, data and results](https://doi.org/10.5281/zenodo.24720129)

[Article in the frozen reproduction snapshot](https://github.com/pharoh673/how-encoding-and-bandwidth-shape-low-data-quantum-learning-curves/blob/a12680457beb60b4b4bbe2912e6ab2eb2ce3e9c6/manuscript/article.pdf) · [Supplement in the frozen reproduction snapshot](https://github.com/pharoh673/how-encoding-and-bandwidth-shape-low-data-quantum-learning-curves/blob/a12680457beb60b4b4bbe2912e6ab2eb2ce3e9c6/manuscript/supplement.pdf)
