"""Summarise complete seed-paired cells in the post hoc reduced extension."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
PHASE3 = OUT.parents[1]
ROOT = PHASE3.parents[1]
POOL = ROOT / "results/tier1/runs_all.parquet"
CORE = PHASE3 / "core_corrected/runs.csv"
COMPARATOR = "the best of RBF-SVM, GBDT, MLP and LogReg under each regime"
CLASSICAL = ["RBF-SVM", "GBDT", "MLP", "LogReg"]
MODELS = ["QSVM-ZZ", *CLASSICAL]
CELL = ["dataset", "d", "N"]
KEY = [*CELL, "seed", "model"]
PANELS = {"hidden_manifold": "HM", "two_curves": "TC", "magic": "MAGIC"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(*, output_directory=OUT, pool_path=POOL, core_path=CORE, runs_path=OUT / "runs.csv",
         status_path=OUT / "status.json"):
    status = json.loads(status_path.read_text())
    assert status["status"] == "finished" or status["status"].startswith("stopped")
    extension = pd.read_csv(runs_path)
    assert len(extension) == status["completed"] and not extension.duplicated(KEY).any()
    extension[KEY + ["worker_seconds", "post_hoc"]].to_csv(output_directory / "timing.csv", index=False)
    strict_core = pd.read_csv(core_path).query("model in ['QSVM-ZZ', 'RBF-SVM']")
    pool = pd.read_parquet(pool_path).query("label_mode == 'true' and model in @MODELS")
    strict = pd.concat([strict_core, extension], ignore_index=True)
    rng = np.random.default_rng(2026)
    summary, contrasts = [], []

    def interval(x, draws):
        x = np.asarray(x)
        assert x.shape == (25,) and np.isfinite(x).all()
        lo, hi = np.quantile(np.median(x[draws], axis=1), [.025, .975])
        return float(np.median(x)), float(lo), float(hi)

    for cell, rows in strict.groupby(CELL):
        ds, d, n = cell
        pool_rows = pool[pool.dataset.eq(ds) & pool.d.eq(d) & pool.N.eq(n)]
        s = rows.pivot(index="seed", columns="model", values="test_auc").reindex(index=range(25), columns=MODELS)
        p = pool_rows.pivot(index="seed", columns="model", values="test_auc").reindex(index=range(25), columns=MODELS)
        assert s.index.equals(p.index)
        complete = s.notna().all().all()
        out = dict(zip(CELL, cell), panel=f"{PANELS[ds]}-{d}", label="PH",
                   complete=bool(complete), strict_rows=int(s.notna().sum().sum()))
        if complete:
            rank = {"pool": p[CLASSICAL].median(), "strict": s[CLASSICAL].median()}
            winners = {k: v[v.eq(v.max())].index.tolist() for k, v in rank.items()}
            out.update(pool_best=" | ".join(winners["pool"]), strict_best=" | ".join(winners["strict"]),
                       changed=set(winners["pool"]) != set(winners["strict"]), comparator=COMPARATOR)
            for regime in ("pool", "strict"):
                for model, auc in rank[regime].items():
                    out[f"{regime}.{model}"] = auc
        summary.append(out)
        if s[["QSVM-ZZ", "RBF-SVM"]].isna().any().any():
            continue
        draws = rng.integers(0, 25, (10000, 25))
        comparators = [("RBF-SVM", "RBF-SVM", "RBF-SVM")]
        if complete:
            comparators += [(COMPARATOR, a, b) for a in winners["pool"] for b in winners["strict"]]
        for comparator, pool_best, strict_best in comparators:
            pool_diff = p["QSVM-ZZ"] - p[pool_best]
            strict_diff = s["QSVM-ZZ"] - s[strict_best]
            entry = dict(zip(CELL, cell), panel=out["panel"], label="PH",
                         comparator=comparator, pool_model=pool_best, strict_model=strict_best)
            for label, values in [("pool", pool_diff), ("strict", strict_diff),
                                  ("change", strict_diff - pool_diff)]:
                entry[label], entry[label + "_lo"], entry[label + "_hi"] = interval(values, draws)
            contrasts.append(entry)

    summary_path = output_directory / "classical_rankings.csv"
    contrasts_path = output_directory / "zz_contrasts.csv"
    pd.DataFrame(summary).to_csv(summary_path, index=False)
    pd.DataFrame(contrasts).to_csv(contrasts_path, index=False)
    (output_directory / "analysis_provenance.json").write_text(json.dumps({
        "post_hoc": True, "comparator": COMPARATOR, "n_resamples": 10000, "bootstrap_seed": 2026,
        "method": "For complete cells, select each regime's median test-AUC winner on the observed seeds; "
                  "hold winners fixed for descriptive paired bootstrap intervals; report all winner ties. "
                  "Contrast is QSVM-ZZ minus comparator. Change pairs strict minus pool on the same seed.",
        "sources": {role: sha(path) for role, path in {
            "pool": pool_path, "strict_core": core_path, "extension": runs_path, "observed_design": status_path
        }.items()},
    }, indent=2), encoding="utf-8")
