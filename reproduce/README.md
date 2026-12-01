# Reproduce the paper

Run the commands below from the repository root. The numerical workflow targets the frozen [reference article](../manuscript/article.pdf) and its [companion](../manuscript/supplement.pdf). The final 8.5 manuscripts have a separate build command.

## Build the final 8.5 PDFs

With `pdflatex` and `bibtex` on `PATH`, run:

```console
python reproduce/build_manuscripts.py
```

This command uses the Python standard library and the TeX tools and fonts listed below. It rebuilds both article and supplement pairs, refreshing the cross-references between each pair. The PDFs go to `reproduction-output/manuscripts/`. The [QMI file map](../manuscript/qmi/README.md) explains the portal upload roles.

## Install

Use 64-bit Python 3.12. For the paper build, install TeX Live with `pdflatex`, `bibtex`, `kpsewhich`, the Latin Modern OpenType fonts, and the packages for the journal class and TikZ diagram. On Debian or Ubuntu, install `texlive-latex-extra`, `texlive-publishers`, `texlive-fonts-recommended`, `lmodern` and `cm-super`. The published layout was built with TeX Live 2026 on Windows.

| Platform | Create and activate the environment |
|---|---|
| Windows PowerShell | `python -m venv .venv`, then `.\.venv\Scripts\Activate.ps1` |
| Linux or macOS | `python3.12 -m venv .venv`, then `source .venv/bin/activate` |

Install the CPU environment and start a full run:

```console
python -m pip install -r requirements.txt
python reproduce/run.py full
```

With a PyTorch 2.10.0 CUDA wheel for a working NVIDIA environment, run `full --device cuda`. Install the chosen CUDA wheel after installing the requirements. The runner uses one GPU worker for VQCs and the selected number of CPU workers for other models.

## Modes

| Command | Behavior |
|---|---|
| `python reproduce/run.py quick` | Replay the archived fits, regenerate the number bank, tables and plots, check supplementary results, and compile the paper pair. The smaller `requirements-replay.txt` is sufficient. |
| `python reproduce/run.py full --dry-run --plan-file plan.csv` | Validate the reference inputs and list the exact grid keys and local checkpoint status. |
| `python reproduce/run.py smoke` | Fit one seed of a reduced grid for a quantum kernel, a variational circuit and a classical baseline, and build its learning-curve report. |
| `python reproduce/run.py full --jobs 4` | Refit the realised benchmark and follow-up designs, rerun the diagnostics, verify the outputs, and build the paper pair. |

Repeat the same full command to resume. The options `--work PATH` and `--jobs N` set the output directory and CPU worker count. Select a new output directory when changing the source, software environment or VQC device. One process can own an output directory at a time. Per-run files under that directory are used for resumption. The active stage writes its progress under `logs/`.

The analysed grid contains 75,775 runs across the main benchmark, widened grid and R2–R6, plus the fixed-hyperparameter and post hoc experiments. The main benchmark and R2–R6 historically consumed about 434 worker-hours. CPU-only execution can take several days. The run uses the reported R2 grid because the registered pilot did not trigger the fallback. The 24 original runs completed beyond the Tier 1 cap, reported worker timings and historical pilot projection remain archival records.

## Collection and verification

Outputs go under `reproduction-output/<mode>/` by default.

- `consolidated-runs.parquet` has one row per analysed grid key and identifies its experiment. It retains the original low-training-AUC flag. Missing keys, duplicate keys, and nonfinite test results fail validation.
- `run/results/` contains fresh per-run parts, the individual experiment Parquets and analysis tables in full mode. `fixed-hyperparameter-runs.parquet` combines the fresh H2 fits. `supplement/` contains the strict-preprocessing contrasts, MAGIC training-class-proportion diagnostic, and control and equivalence checks. The post hoc preprocessing fit grids use the key sets behind the published tables, including the observed subset of the compute-capped classical extension.
- `numeric-evidence/` holds the regenerated number bank and the figure and table data. `data-figures/` contains regenerated plots. `paper/` uses the included final artwork for typesetting the article and supplement. The outputs are `article.pdf` and `supplement.pdf`.
- `report.json` records per-experiment counts and output hashes. Full mode compares coverage, configurations, data fingerprints and test AUC against the archive. Dataset regeneration compares labels and split indices exactly and floating-point arrays with tolerance. Model fits use the checksummed arrays to hold the tasks fixed. The paper checks compare the printed primary results and the specified supplementary decisions. PDF byte agreement is reported separately because the TeX and font environment can affect the build.

The `reference/manifest.json` lists the frozen inputs. Listed text files are hashed with LF line endings, and benchmark data and binary artifacts are hashed as stored.

See [release checks](VALIDATION.md) for the tested environments, companion-document links, and numeric provenance checks. Fresh-fit validation on Windows CPU covered the smoke grid, the balanced and natural-proportion MAGIC fits, and representative training-subset preprocessing fits. The complete fresh benchmark run remains to be verified.
