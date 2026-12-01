# Release contents and evidence

| Location | Contents |
|---|---|
| `PREREGISTRATION.md`, `DECISIONS.md`, `preregistration/` | Protocol, compute amendment, registered follow-ups, and exact historical blobs where the published file differs. |
| `configs/`, `src/`, `scripts/`, `tests/` | Experiment settings, simulation and analysis, historical launcher entry points, and regression checks. |
| `data/`, `vendor/` | The raw MAGIC data, archived benchmark arrays and splits, checksums, and the fixed upstream generators. |
| `results/`, `RESULTS.md`, `FOLLOWUP_RESULTS.md` | Archived experimental outputs and interpretive result summaries. |
| `handoff/`, `audit/`, `reproduce/reference/` | Numeric provenance, paper-facing tables, post hoc fit records, and historical execution evidence. |
| `manuscript/`, `reproduce/paper/` | The final 8.5 PDFs, editable sources and figure inputs, the frozen reference edition, and the data-figure generator. |
| `reproduce/`, `requirements*.txt` | Independent replay and refit entry points, a notebook, and dependencies. |

The final 8.5 sources and PDFs are under `manuscript/qmi/`, `manuscript/original-layout/` and `manuscript/supplement-source/`. Keep each PDF pair together to follow its cross-links. The older `manuscript/article.pdf`, `manuscript/supplement.pdf` and `reproduce/paper/` are the reference edition for saved-results replay. The [Zenodo data and code DOI](https://doi.org/10.5281/zenodo.24720129) identifies that frozen snapshot.

The numeric code reads the consolidated archived run files and the selected
post hoc records. It regenerates the primary number bank and figure data.
The data-figure generator takes the generated tables via its `--tables`
argument. The selected `handoff/tables/` files are archived evidence for
the original number bank.
The printed paper can be reviewed from the PDFs and the frozen number bank.
The `handoff/` and `audit/` paths are retained where they identify
scientific inputs or provenance. Historical source strings in the bank are
preserved. The [source map](reproduce/reference/historical-source-map.json)
resolves references that used an old path or identify generated output.

The individual historical transcripts were reduced to their start and end
times and checksums for the reported runtime. The same evidence directory
retains the Tier 1 aggregate time and Windows interpreter version. The
original transcript content remains outside this release.

The original Git history remains in the research repository. The
[preregistration index](preregistration/records.json) records original
commit IDs, Git dates, and exact blob checksums. The dates are Git metadata.
No separate time of registration is asserted by packaging this snapshot.

The [release manifest](RELEASE_MANIFEST.json) lists the raw SHA-256 for each distributed file other than the manifest itself. The 8.5 submission files in `manuscript/qmi/` carry the final declarations.

The supplement cites the [original frozen environment](preregistration/5deacd3/requirements.txt).
It is evidence of the recorded environment. The top-level requirements files
are the installable reviewer environment.
