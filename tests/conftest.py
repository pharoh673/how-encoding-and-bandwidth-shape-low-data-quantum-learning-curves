import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from qlowdata.utils import load_config, limit_threads  # noqa: E402

limit_threads(1)


@pytest.fixture(scope="session")
def cfg():
    return load_config("configs/tier1.yaml")


@pytest.fixture(scope="session")
def prepared(cfg):
    """Make sure the d=4 and d=8 pools exist (built deterministically from the config if missing)."""
    from qlowdata.data import processed_dir
    from qlowdata.run import prepare
    missing = [(ds, d) for ds in cfg["grid"]["datasets"] for d in (4, 8)
               if not (processed_dir(cfg, ds, d) / "meta.json").exists()]
    if missing:
        prepare(cfg, sorted({m[0] for m in missing}), sorted({m[1] for m in missing}), log=lambda *a: None)
    return True


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


_REPORTS = []


def pytest_runtest_logreport(report):
    if report.when == "call" or report.outcome != "passed":
        _REPORTS.append(report)


def pytest_sessionfinish(session, exitstatus):
    """Write results/logs/pytest_summary.txt (UTF-8) so the run can be checked without copying the console."""
    import datetime
    passed = [r for r in _REPORTS if r.when == "call" and r.outcome == "passed"]
    failed = [r for r in _REPORTS if r.outcome == "failed"]
    skipped = [r for r in _REPORTS if r.outcome == "skipped"]
    lines = [f"pytest finished {datetime.datetime.now().isoformat(timespec='seconds')} exit={int(exitstatus)}",
             f"passed={len(passed)} failed={len(failed)} skipped={len(skipped)}", ""]
    for r in failed:
        lines += [f"FAILED {r.nodeid} ({r.when})", str(r.longrepr)[-3000:], ""]
    for r in _REPORTS:
        out = "".join(s for name, s in r.sections if "stdout" in name).strip()
        if out:
            lines.append(f"[stdout] {r.nodeid}: {out}")
    logdir = ROOT / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "pytest_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
