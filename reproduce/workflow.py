"""Fit the published experiment design and build the checked paper pair."""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from tools import check_numbers

ROOT = Path(__file__).resolve().parents[1]
DESIGN = ("configs/tier1.yaml", "configs/robustness_bandwidth.yaml", *(
    f"configs/r39/{name}.yaml" for name in
    ("r2", "r3_s100", "r3_s1000", "r3_s10000", "r4", "r5_k1", "r5_k2", "r6")
))
STRICT = "audit/phase3_preprocessing_sensitivity_2026-11-10"
PAPER = ("main_7", "main_7_supplement")
LIMITS = dict(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
              NUMEXPR_NUM_THREADS="1", SOURCE_DATE_EPOCH="1794700800", FORCE_SOURCE_DATE="1",
              MPLBACKEND="Agg")
FIT_KEYS = ["dataset", "d", "N", "seed", "model", "label_mode"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def reference_manifest():
    path = ROOT / "reproduce/reference/manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    normalized = set(manifest["lf_normalized"])
    for name, expected in manifest["files"].items():
        target = ROOT / name
        if not target.resolve().is_relative_to(ROOT) or not target.is_file():
            raise RuntimeError(f"Reference file is missing or changed: {name}")
        observed = (hashlib.sha256(target.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    if name in normalized else digest(target))
        if observed != expected:
            raise RuntimeError(f"Reference file is missing or changed: {name}")
    return manifest


def grid_specs():
    import yaml

    for config in DESIGN:
        cfg = yaml.safe_load((ROOT / config).read_text(encoding="utf-8"))
        base = Path(cfg["paths"]["results"])
        subdir = cfg.get("results_subdir", "tier1")
        saved = base / "runs_all.parquet" if config.startswith("configs/r39/") else base / subdir / "runs_all.parquet"
        yield config, cfg, base / subdir, saved


def expected_keys(cfg, config):
    import yaml

    grid = cfg["grid"]
    caps = list(grid.get("caps", ()))
    if config == DESIGN[0]:
        budget = yaml.safe_load((ROOT / "configs/compute_budget.yaml").read_text(encoding="utf-8"))
        caps.extend(budget["caps"])
    panels = grid.get("panels") or [(ds, d) for ds in grid["datasets"] for d in grid["d"]]
    for dataset, d in panels:
        for n in grid["N"]:
            for model in grid["models"]:
                if any(model in cap["models"] and d in cap["d"] and n > cap["max_N"] for cap in caps):
                    continue
                for seed in range(grid["seeds"]):
                    yield dataset, d, n, seed, model, "true"
                    if n in grid["random_label_N"]:
                        yield dataset, d, n, seed, model, "random"


def plan(work, plan_file=None):
    rows = []
    for config, cfg, directory, _ in grid_specs():
        keys = list(expected_keys(cfg, config))
        already = {p.stem for p in (work / "run" / directory / "runs.parquet").glob("*.parquet")}
        print(f"{config}: {len(keys):,} planned, {len(already):,} parts on disk")
        for dataset, d, n, seed, model, mode in keys:
            key = f"{dataset}__d{d}__{model}__N{n}__s{seed}__{mode}"
            rows.append((config, key, "present" if key in already else "pending"))
    print(f"{len(rows):,} grid runs. Additional tasks include H2, M2–M5, O1 and post hoc diagnostics.")
    if plan_file:
        with plan_file.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("config", "run_key", "part_status"))
            writer.writerows(rows)


class Workflow:
    def __init__(self, mode, work, jobs, device):
        self.mode, self.work, self.jobs, self.device = mode, work, jobs, device
        self.run = work / "run"
        self.logs = work / "logs"
        self.report = work / "report.json"
        self.manifest = reference_manifest()
        self.env = dict(os.environ, **LIMITS)
        self.env.update(PYTHONPATH=str(self.run / "src"), QLOWDATA_ROOT=str(self.run),
                        PYTHONNOUSERSITE="1", MPLCONFIGDIR=str(work / "matplotlib"))
        self.env.pop("QLOWDATA_ALLOW_JAX", None)
        self.env.pop("QLOWDATA_GPU_ROLE_DEVICE", None)
        self.env.pop("QLOWDATA_VQC_DEVICE", None)
        self.env.pop("QLOWDATA_VQC_MAX_AMPLITUDES", None)

    def initialize(self):
        self.work.mkdir(parents=True, exist_ok=True)
        state = self.work / "run-state.json"
        packages = {dist.metadata["Name"]: dist.version for dist in importlib.metadata.distributions()
                    if dist.metadata["Name"]}
        files = sorted(self.input_files())
        identity = {
            "mode": self.mode, "device": self.device, "python": sys.version, "packages": packages,
            "reference_manifest": digest(ROOT / "reproduce/reference/manifest.json"),
            "inputs": {p.relative_to(ROOT).as_posix(): digest(p) for p in files},
        }
        if state.exists():
            if json.loads(state.read_text(encoding="utf-8")) != identity:
                raise RuntimeError("This work directory belongs to a different mode, environment or source revision.")
        else:
            if any(path.name != ".run.lock" for path in self.work.iterdir()):
                raise RuntimeError(f"Use an empty work directory: {self.work}")
            save_json(state, identity)
        self.logs.mkdir(exist_ok=True)
        if self.mode in {"full", "smoke"}:
            for path in files:
                destination = self.run / path.relative_to(ROOT)
                if destination.exists():
                    if digest(destination) != digest(path):
                        raise RuntimeError(f"Workspace input changed: {destination}")
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, destination)

    def input_files(self):
        # These processed pools and test splits are the fixed benchmark instances.
        data = [ROOT / "data/raw", ROOT / "data/processed"]
        data.extend(ROOT.glob("data/r39/*/processed"))
        for directory in (*data, ROOT / "vendor", ROOT / "configs", ROOT / "src", ROOT / "scripts"):
            for path in directory.rglob("*"):
                if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                    yield path
        for name in (f"{STRICT}/run_extension.py", f"{STRICT}/bracketing_corrected.py",
                     f"{STRICT}/extension/reduced_classical/analyse.py",
                     "audit/phase7_2026-11-11/reconcile.py", "handoff/extract_numbers.py",
                     "results/r39/r2_fallback.json",
                     "results/tier1/analysis/outside_budget_runs.csv",
                     "reproduce/supplement.py", "reproduce/workflow.py", "reproduce/run.py",
                     "reproduce/tools/check_numbers.py", "reproduce/tools/verify_datasets.py",
                     "manuscript/tools/make_figures_v2.py", "manuscript/tools/figure_styles.json",
                     "manuscript/tools/figures.mplstyle",
                     "requirements.txt", "requirements-replay.txt"):
            yield ROOT / name

    def command(self, name, *args, cwd=None):
        print(f"[{name}] {subprocess.list2cmdline([str(p) for p in args])}", flush=True)
        log = self.logs / f"{name}.log"
        with log.open("ab", buffering=0) as stream:
            result = subprocess.run(args, cwd=cwd or self.run, env=self.env,
                                    stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            last = log.read_text(encoding="utf-8", errors="replace").splitlines()[-12:]
            raise RuntimeError(f"{name} exited {result.returncode}. See {log}\n" + "\n".join(last))

    def python(self, name, *args, cwd=None):
        self.command(name, sys.executable, "-B", *args, cwd=cwd)

    def checkpoint(self, name, output, *args):
        path = self.run / output
        state = self.logs / f"{name}.json"
        if path.is_file() and state.is_file() and json.loads(state.read_text(encoding="utf-8")) == digest(path):
            print(f"[{name}] using verified checkpoint", flush=True)
            return
        self.python(name, *args)
        save_json(state, digest(path))

    def fit_grid(self, config, cfg, directory, saved):
        import pandas as pd

        args = ("-m", "qlowdata.run", "--config", config)
        models = cfg["grid"]["models"]
        vqc = [model for model in models if model.startswith("VQC")]
        experiment = cfg["experiment"]
        # The R2 pilot did not trigger the fallback in the published design.
        # Reproduce that realised grid independently of machine speed.
        if self.device == "cuda" and vqc:
            other = [model for model in models if model not in vqc]
            if other:
                self.python(experiment + "-cpu", *args, "--models", ",".join(other),
                            "--n-jobs", str(self.jobs))
            self.python(experiment + "-cuda", *args, "--models", ",".join(vqc),
                        "--vqc-device", "cuda", "--n-jobs", "1")
        else:
            self.python(experiment, *args, "--n-jobs", str(self.jobs))

        parts = self.run / directory / "runs.parquet"
        expected = set(expected_keys(cfg, config))
        frame = pd.read_parquet(parts)
        check_grid(frame, expected, experiment)
        detail_keys = {path.stem for path in (parts.parent / "runs_json").glob("*.json")}
        missing_details = {path.stem for path in parts.glob("*.parquet")} - detail_keys
        if missing_details:
            raise RuntimeError(f"{experiment}: {len(missing_details)} completed parts lack per-run details")
        destination = self.run / saved
        write_parquet(destination, frame.sort_values(FIT_KEYS))
        return destination

    def refit(self):
        if self.device == "cuda":
            self.python("cuda", "-c", "import torch; assert torch.cuda.is_available(), 'CUDA backend unavailable'")
        self.checkpoint("regenerate-datasets", "dataset-regeneration.json",
                        "reproduce/tools/verify_datasets.py", "dataset-regeneration.json")
        self.python("verify-data", "-m", "qlowdata.r39", "verify-r4")
        self.checkpoint("geometric", "results/tier1/geometric_difference.csv", "-m", "qlowdata.run", "--geometric")
        self.python("h2", "-m", "qlowdata.run", "--h2", "--n-jobs", str(self.jobs))
        for config, cfg, directory, saved in grid_specs():
            self.fit_grid(config, cfg, directory, saved)
        self.python("tier1-analysis", "-m", "qlowdata.analysis", "--results", "results/tier1",
                    "--out", "figures/tier1")
        followups = {
            "spectral_diagnostics": "m2_spectral/magic_summary.csv",
            "bandwidth_curves": "m1_dense/curves.parquet",
            "double_descent": "m4_double_descent/summary.csv",
            "phase_features": "o1_phase_features/comparison.csv",
            "anisotropy_check": "m1_anisotropy/summary.csv",
            "light_cone_check": "light_cone/feature_drop.csv",
        }
        for script, output in followups.items():
            self.checkpoint(script, f"results/followup/{output}", f"scripts/{script}.py", "--n-jobs", str(self.jobs))
        self.checkpoint("dsweep", "results/followup/m3_dsweep/fits.csv", "scripts/dsweep.py")
        for script in ("robustness_analysis", "equivalence_tests", "magic_balance_check",
                       "magic_balance_subsamples", "r39_analysis", "audit_posthoc_checks", "make_figures"):
            self.python(script, f"scripts/{script}.py")
        self.python("supplement-fits", "reproduce/supplement.py", "full", "--reference", str(ROOT),
                    "--work", str(self.work / "supplement"), "--jobs", str(self.jobs))
        return self.run

    def consolidate_h2(self):
        import pandas as pd
        import yaml

        tier1 = self.run / "results/tier1"
        cfg = yaml.safe_load((ROOT / DESIGN[0]).read_text(encoding="utf-8"))
        grid, h2 = cfg["grid"], cfg["h2"]
        parts = [tier1 / f"h2_runs/{dataset}__d{d}__s{seed}.parquet"
                 for dataset in grid["datasets"] for d in grid["d"] for seed in range(h2["seeds"])]
        data = pd.concat((pd.read_parquet(part) for part in parts), ignore_index=True)
        keys = ["dataset", "d", "seed", "N", "kernel", "param", "alpha"]
        expected = len(parts) * len(grid["N"]) * (2 * len(h2["gamma"]) + len(h2["rbf_c"]))
        if len(data) != expected or data.duplicated(keys).any() or data.test_mse.isna().any():
            raise RuntimeError("Fixed-hyperparameter H2 fit coverage is incomplete")
        target = self.work / "fixed-hyperparameter-runs.parquet"
        write_parquet(target, data.sort_values(keys))
        return target

    def smoke(self):
        import pandas as pd

        args = ("-m", "qlowdata.run", "--config", DESIGN[0], "--smoke", "--models", "QSVM-Angle,LogReg,VQC-L1",
                "--seeds", "0")
        self.python("smoke-fit", *args, "--n-jobs", str(self.jobs), "--vqc-device", self.device)
        smoke = self.run / "results/smoke"
        frame = pd.read_parquet(smoke / "runs.parquet")
        expected = {(ds, 4, n, 0, model, arm) for ds in ("adhoc_zz", "hidden_manifold")
                    for n in (16, 64) for model in ("QSVM-Angle", "LogReg", "VQC-L1")
                    for arm in ("true", "random")}
        check_grid(frame, expected, "smoke")
        write_parquet(smoke / "runs_all.parquet", frame.sort_values(FIT_KEYS))
        self.python("smoke-analysis", "-m", "qlowdata.analysis", "--results", "results/smoke",
                    "--out", "figures/smoke", "--basic")
        save_json(self.report, {"status": "smoke passed", "runs": len(frame), "results": "run/results/smoke",
                                "scope": "reduced Tier 1 fit and analysis"})

    def number_bank(self, results):
        generated = self.work / "numeric-evidence"
        self.python("extract-paper-numbers", ROOT / "handoff/extract_numbers.py",
                    "--repo", str(results), "--out", str(generated),
                    "--commit", self.manifest["benchmark_source_commit"] if self.mode == "quick" else "fresh-refit",
                    cwd=results)
        with (ROOT / "handoff/number_bank.csv").open(encoding="utf-8", newline="") as stream:
            reference = {row["id"]: row for row in csv.DictReader(stream)}
        with (generated / "number_bank.csv").open(encoding="utf-8", newline="") as stream:
            replay = {row["id"]: row for row in csv.DictReader(stream)}
        used = set()
        for path in (ROOT / "reproduce/paper").rglob("*.tex"):
            for line in path.read_text(encoding="utf-8").splitlines():
                _, notes = check_numbers.split_comment(line)
                used.update(token for token in notes.split() if token in reference)
        historical = ("DES.compute.", "DES.wall.", "DES.runs.T1.outside_budget")
        differences = [
            key for key in sorted(used) if not key.startswith(historical)
            and (key not in replay or any(reference[key][field] != replay[key][field]
                                          for field in ("display", "display_ci")))
        ]
        if differences:
            raise RuntimeError(f"{len(differences)} printed primary bank entries differ: " + ", ".join(differences[:12]))
        return generated

    def figures(self, generated):
        output = self.work / "data-figures"
        self.python("data-figures", ROOT / "manuscript/tools/make_figures_v2.py",
                    "--tables", str(generated / "tables"), "--output-dir", str(output), cwd=ROOT)
        diagram = output / "architecture.tex"
        shutil.copy2(ROOT / "reproduce/paper/figures/architecture.tex", diagram)
        self.command("circuit-diagram", "pdflatex", "-halt-on-error", "-interaction=nonstopmode",
                     diagram.name, cwd=output)
        return output

    def paper(self):
        source = self.work / "paper"
        shutil.copytree(ROOT / "reproduce/paper", source, dirs_exist_ok=True)
        for tool in ("pdflatex", "bibtex"):
            if shutil.which(tool) is None:
                raise RuntimeError(f"{tool} is required to build the paper. See reproduce/README.md.")
        prior = None
        for pass_number in range(1, 9):
            for name in PAPER:
                self.command(f"{name}-tex-{pass_number}", "pdflatex", "-halt-on-error",
                             "-interaction=nonstopmode", f"{name}.tex", cwd=source)
                if pass_number == 1:
                    self.command(f"{name}-bibtex", "bibtex", name, cwd=source)
            state = [digest(source / f"{name}.{suffix}") for name in PAPER for suffix in ("aux", "out")]
            if pass_number >= 3 and state == prior:
                break
            prior = state
        else:
            raise RuntimeError("Cross-document references did not stabilize.")

        check_numbers.MS = str(source)
        check_numbers.BIB = str(source / "references.bib")
        check_numbers.GRAPHICS = [str(source / "figures")]
        start = Path.cwd()
        try:
            os.chdir(source)
            for name in PAPER:
                log = Path(f"{name}.log").read_text(encoding="utf-8", errors="replace")
                if re.search(r"(?i)(undefined references|(?:citation|reference) .* undefined)", log):
                    raise RuntimeError(f"Unresolved references in {name}.log")
                tex = Path(f"{name}.tex")
                parts = re.findall(r"\\input\{([^}]+)\}", tex.read_text(encoding="utf-8"))
                if check_numbers.main([tex.name, *(f"{p}.tex" for p in parts)]):
                    raise RuntimeError(f"Number provenance check failed for {name}.")
                for ext in ("csv", "md"):
                    shutil.copy2(Path(f"build/number_check.{ext}"), self.work / f"{name}-numbers.{ext}")
        finally:
            os.chdir(start)
        return {name: digest(source / f"{name}.pdf") for name in PAPER}

    def execute(self):
        self.initialize()
        save_json(self.report, {"status": "running", "mode": self.mode})
        try:
            self.build()
        except (OSError, RuntimeError, AssertionError, ValueError, KeyboardInterrupt) as error:
            save_json(self.report, {"status": "stopped", "mode": self.mode, "error": str(error)})
            raise

    def build(self):
        if self.mode == "smoke":
            self.smoke()
            return
        if self.mode == "full":
            paths.append(self.consolidate_h2())
            paths.append(self.run / "dataset-regeneration.json")
            results = self.refit()
        else:
            results = ROOT
            self.python("supplement-replay", ROOT / "reproduce/supplement.py", "quick",
                        "--reference", str(ROOT), "--work", str(self.work / "supplement"), cwd=ROOT)
        summary = collect_grids(results, self.work / "consolidated-runs.parquet", self.mode)
        self.python("paper-statistics", ROOT / "reproduce/supplement.py", "claims", "--reference", str(ROOT),
                    "--work", str(self.work / "supplement"), "--results", str(results), cwd=ROOT)
        generated = self.number_bank(results)
        figures = self.figures(generated)
        pdfs = self.paper()
        paths = [*self.work.glob("supplement/*.csv"), *self.work.glob("*numbers.*"),
                 self.work / "consolidated-runs.parquet", *(self.work / "paper" / f"{name}.pdf" for name in PAPER)]
        paths.extend(p for p in generated.rglob("*") if p.is_file())
        paths.extend(figures.glob("*.pdf"))
        if self.mode == "full":
            for output in ("results", "figures"):
                paths.extend(p for p in (self.run / output).rglob("*") if p.is_file()
                             and p.suffix in {".csv", ".pdf", ".parquet", ".json"})
        save_json(self.report, {"status": "passed", "mode": self.mode, "paper": self.manifest["paper"],
                               "pdfs": pdfs, "archived_pdf_byte_matches": {
                                   name: value == self.manifest["archived_paper_sha256"][name]
                                   for name, value in pdfs.items()
                               }, "grids": summary, "outputs": {
                                   p.relative_to(self.work).as_posix(): digest(p) for p in sorted(paths)
                               }})


def write_parquet(path, frame):
    temp = path.with_suffix(".tmp")
    frame.to_parquet(temp, index=False)
    temp.replace(path)


def check_grid(frame, expected, label):
    import numpy as np

    actual = set(map(tuple, frame[FIT_KEYS].itertuples(index=False, name=None)))
    if actual != expected or len(frame) != len(expected):
        raise RuntimeError(f"{label}: {len(expected - actual)} missing, {len(actual - expected)} unexpected, "
                           f"{len(frame) - len(actual)} duplicate keys")
    # failed_run in the archive flags a low training AUC. Such runs were kept.
    # An absent record or nonfinite score means the computation is incomplete.
    if frame.failed_run.isna().any() or not np.isfinite(frame.test_auc).all():
        raise RuntimeError(f"{label}: invalid runs")


def collect_grids(results, destination, mode):
    import numpy as np
    import pandas as pd

    combined, report = [], {}
    for config, cfg, _, saved in grid_specs():
        reference = pd.read_parquet(ROOT / saved)
        if config == DESIGN[0]:
            outside = reference.model.isin(["VQC-L1", "VQC-L4"]) & reference.d.eq(8) & reference.N.gt(512)
            reference = reference.loc[~outside]
        expected = set(expected_keys(cfg, config))
        check_grid(reference, expected, str(saved) + " reference")
        frame = pd.read_parquet(results / saved) if mode == "full" else reference
        name = cfg["experiment"]
        check_grid(frame, expected, name)
        ref = reference.set_index(FIT_KEYS).sort_index()
        actual = frame.set_index(FIT_KEYS).sort_index()
        if not actual.index.equals(ref.index) or not actual.data_fingerprint.equals(ref.data_fingerprint):
            raise RuntimeError(f"{name}: reference keys or data fingerprints disagree")
        if not actual.config_hash.equals(ref.config_hash):
            raise RuntimeError(f"{name}: run configuration hashes differ")
        difference = abs(actual.test_auc - ref.test_auc)
        # AUC ranking may shift by an edge on another numerical backend.
        # The release gate also checks the printed control and equivalence outcomes.
        if not np.allclose(actual.test_auc, ref.test_auc, atol=5e-5, rtol=0):
            raise RuntimeError(f"{name}: maximum test-AUC difference {difference.max():.8g} exceeds 5e-5")
        combined.append(frame.assign(experiment=name))
        report[name] = {"runs": len(frame), "low_training_auc_flags": int(frame.failed_run.sum()),
                        "max_test_auc_difference": float(difference.max())}
    write_parquet(destination, pd.concat(combined, ignore_index=True).sort_values(["experiment", *FIT_KEYS]))
    return report
