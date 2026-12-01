# Reproduce the benchmark results

Run the commands below from the archive root in an isolated Python 3.12 environment.

## Saved-results replay

```console
python -m pip install -r requirements-replay.txt
python reproduce/run.py quick
```

The replay checks the frozen inputs, consolidates 75,775 fits, verifies supplementary statistics, and regenerates the number bank and analysis tables. The set of checked number-bank entries is recorded in [`reference/checked_number_ids.txt`](reference/checked_number_ids.txt).

## Fresh fits

Install the full dependencies before running the smoke or full workflows.

```console
python -m pip install -r requirements.txt
python reproduce/run.py smoke
python reproduce/run.py full --dry-run --plan-file plan.csv
python reproduce/run.py full --jobs 4
```

The smoke test fits a reduced grid for a quantum kernel, a variational circuit and a classical baseline. The dry run checks the inputs and lists the full grid. The full command fits the registered and follow-up designs, regenerates diagnostics and compares the numerical results with the archive. Add `--device cuda` after installing the supported PyTorch CUDA wheel for NVIDIA hardware. Full execution can take several days on a CPU.

Use `--work PATH` for a separate output directory. Repeat the same full command to resume. Use a new directory when the source, dependencies or device changes. A work directory supports one running workflow at a time.

## Outputs

Outputs are written to `reproduction-output/<mode>/` unless `--work` is given. `consolidated-runs.parquet` contains one row per analysed grid key. `numeric-evidence/` contains the regenerated number bank and table data. `supplement/` contains the rechecked diagnostics. `report.json` records per-experiment counts and output hashes. Fresh runs and checkpoints are stored under `run/` in full mode.

See the [recorded environment](ENVIRONMENT.md), [release checks](VALIDATION.md) and [input manifest](reference/manifest.json).
