# Numerical reproduction release v1.1.0

| Location | Contents |
|---|---|
| `PREREGISTRATION.md`, `DECISIONS.md`, `preregistration/` | Protocol, compute amendment, registered follow-ups and historical Git records. |
| `configs/`, `src/`, `scripts/`, `tests/` | Experiment settings, simulation and analysis code, launchers and regression tests. |
| `data/`, `vendor/` | Raw MAGIC data, fixed benchmark arrays and splits, and pinned upstream generators. |
| `results/`, `RESULTS.md`, `FOLLOWUP_RESULTS.md` | Archived fitted runs, result tables and analysis summaries. |
| `handoff/`, `audit/`, `reproduce/reference/` | Number-bank provenance, historical records and verification inputs. |
| `reproduce/`, `requirements*.txt` | Saved-results replay and refit tools, a notebook and dependencies. |

The [reference manifest](reproduce/reference/manifest.json) records the inputs verified by the numerical workflow. The [release manifest](RELEASE_MANIFEST.json) lists the SHA-256 and size of each distributed file other than the manifest itself. The [historical source map](reproduce/reference/historical-source-map.json) resolves legacy paths in the number bank.

Follow the [reproduction guide](reproduce/README.md) to replay the saved fits, verify the numerical results and plan a fresh refit.
