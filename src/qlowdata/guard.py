"""Operational stop rules for unattended runs (DECISIONS.md #39). They look only at run failures and run times,
never at results.

Rule 1 (failures): stop if more than 5 % of the units finished in this process failed, counted once at least
        20 units have finished. A unit fails if it raised an exception or returned a non-finite test AUC.
Rule 2 (run time): stop if a unit has been running longer than max(3 x reference, 10 min). The reference of an
        R2 unit is the pilot's run time for the same (d, N, device); otherwise the Tier 1 median run time of the
        same (or base) model at (d, N), or twice that at N/2 if larger (VQC at d = 8, N = 512 ran on the GPU in
        Tier 1). Units without any reference only stop at the hard limit (12 h).
Rule 3 (requested): a STOP file (results/r39/STOP) stops every process within about 15 s.

A stop kills this process's workers and exits with code 4 (failures), 5 (run time) or 6 (STOP file). Rules 1
and 2 stop one experiment: they also write <results root>/STOP, which stops the other process of the same
experiment (R2 runs on the CPU and the GPU) and makes the launcher skip it; the other experiments go on. Finished
runs are complete part files and are kept; the units that were running are redone on the next start (the
launcher removes the STOP files when it starts).
"""
from __future__ import annotations

import datetime as _dt
import json
import math
import os
import re
import threading
import time
from pathlib import Path

EXIT_FAILURES, EXIT_OVERTIME, EXIT_STOP_FILE = 4, 5, 6
BASE_MODEL = {"VQC-ZZ-L4": "VQC-L4", "VQC-L1-AllZ": "VQC-L1"}
HARD_LIMIT_S = 12 * 3600.0
_UNIT_RE = re.compile(r"^(?P<dataset>.+)__d(?P<d>\d+)__(?P<model>.+)__N(?P<N>\d+)__s(?P<seed>\d+)$")


def parse_unit_key(ukey: str):
    m = _UNIT_RE.match(ukey)
    if not m:
        return None
    return m["dataset"], int(m["d"]), int(m["seed"]), m["model"], int(m["N"])


class TimeReference:
    """Reference run times (seconds) from results/r39/timing_reference.json:
    {"pilot": {"MODEL|d|N|device": s}, "tier1": {"MODEL|d|N": s}}."""

    def __init__(self, path: str | os.PathLike | None):
        self.pilot, self.tier1 = {}, {}
        if path and Path(path).exists():
            with open(path, "r", encoding="utf-8") as fh:
                j = json.load(fh)
            self.pilot = {k: float(v) for k, v in (j.get("pilot") or {}).items()}
            self.tier1 = {k: float(v) for k, v in (j.get("tier1") or {}).items()}

    def ref(self, model: str, d: int, N: int, device: str) -> float | None:
        k = f"{model}|{d}|{N}|{device}"
        if k in self.pilot:
            return self.pilot[k]
        base = BASE_MODEL.get(model, model)
        cands = [self.tier1.get(f"{base}|{d}|{N}")]
        if N >= 16:
            half = self.tier1.get(f"{base}|{d}|{N // 2}")
            cands.append(2.0 * half if half is not None else None)
        cands = [c for c in cands if c is not None and math.isfinite(c)]
        return max(cands) if cands else None


class StopRules:
    def __init__(self, root: Path, role: str, log, ref_path=None, stop_file=None, max_fail_frac: float = 0.05,
                 min_units: int = 20, factor: float = 3.0, floor_s: float = 600.0, enabled: bool = True):
        self.root, self.role, self.log = Path(root), role, log
        self.device = "gpu" if role == "gpu" else "cpu"
        self.times = TimeReference(ref_path)
        self.stop_file = Path(stop_file) if stop_file else None
        self.max_fail_frac, self.min_units, self.factor, self.floor_s = max_fail_frac, min_units, factor, floor_s
        self.enabled = enabled
        self.n_ok = self.n_fail = 0
        self._stop = threading.Event()
        self._start: dict = {}     # own-role claim stem -> start time (claims of other roles are skipped)
        self._done: set = set()    # claim stems known to be finished, failed or of another role

    # ---------------------------------------------------------------- thresholds
    def threshold(self, model: str, d: int, N: int) -> float:
        r = self.times.ref(model, d, N, self.device)
        if r is None:
            return HARD_LIMIT_S
        return max(self.factor * r, self.floor_s)

    # ---------------------------------------------------------------- rule 1
    def record(self, res: dict) -> None:
        if "skipped" in res:
            return
        if res.get("unit"):
            try:
                dataset, d, seed, model, N = res["unit"]
                self._done.add(f"{dataset}__d{d}__{model}__N{N}__s{seed}")
            except (TypeError, ValueError):
                pass
        auc = res.get("test_auc")
        bad = ("error" in res) or (auc is None) or (not math.isfinite(float(auc)))
        if bad:
            self.n_fail += 1
        else:
            self.n_ok += 1
        n = self.n_ok + self.n_fail
        if self.enabled and n >= self.min_units and self.n_fail / n > self.max_fail_frac:
            self.stop(EXIT_FAILURES, f"operational stop rule 1: {self.n_fail} of {n} finished units failed "
                                     f"(> {100 * self.max_fail_frac:.0f} %)")

    # ---------------------------------------------------------------- rules 2 and 3
    def _claim_start(self, path: Path):
        """Start time of an own-role claim that is still marked running, else None."""
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            return None
        if not text.startswith(self.role + " "):
            return None
        try:
            return _dt.datetime.fromisoformat(text.split()[-1])
        except ValueError:
            return None

    def _claims_overtime(self):
        """Units of this role that have run past their limit. Each claim file is read once and each finished unit
        is checked once, so a scan costs one directory listing however many units are done (thousands of
        claims accumulate in a session)."""
        now = _dt.datetime.now()
        cdir = self.root / "claims"
        try:
            names = [e.name for e in os.scandir(cdir) if e.name.endswith(".claim")]
        except OSError:
            return
        for name in names:
            stem = name[:-6]
            if stem in self._done:
                continue
            if stem not in self._start:
                started = self._claim_start(cdir / name)
                u = parse_unit_key(stem)
                if started is None or u is None:
                    self._done.add(stem)
                    continue
                self._start[stem] = started
            dataset, d, seed, model, N = parse_unit_key(stem)
            if (self.root / "runs.parquet" / f"{stem}__true.parquet").exists():
                self._done.add(stem)
                continue
            age = (now - self._start[stem]).total_seconds()
            lim = self.threshold(model, d, N)
            if age > lim:
                if self._claim_start(cdir / name) is None:      # marked failed since it was first read
                    self._done.add(stem)
                    continue
                yield stem, age, lim

    def check(self, claims: bool = True) -> None:
        """claims=False: only the STOP files (cheap; called after every finished unit). The run-time rule scans
        the claims and runs in the watchdog thread."""
        if self.stop_file is not None and self.stop_file.exists():
            self.stop(EXIT_STOP_FILE, f"stop requested ({self.stop_file} exists)")
        if (self.root / "STOP").exists():
            self.stop(EXIT_STOP_FILE, f"this experiment was stopped ({self.root / 'STOP'} exists)")
        if not self.enabled or not claims:
            return
        for ukey, age, lim in self._claims_overtime():
            self.stop(EXIT_OVERTIME, f"operational stop rule 2: {ukey} has run {age / 60:.0f} min, over the limit "
                                     f"of {lim / 60:.0f} min (3 x reference, at least 10 min)")

    def start_watchdog(self, every_s: float = 15.0) -> None:
        def loop():
            while not self._stop.is_set():
                try:
                    self.check()
                except SystemExit:
                    raise
                except Exception as exc:  # noqa: BLE001  the watchdog must never die silently
                    self.log(f"[guard] watchdog error (ignored): {exc}")
                time.sleep(every_s)
        threading.Thread(target=loop, name="qlowdata-guard", daemon=True).start()

    def stop(self, code: int, reason: str) -> None:
        self._stop.set()
        self.log(f"[guard] STOP ({self.role}): {reason}")
        try:
            note = (self.stop_file.parent if self.stop_file else self.root) / "LAST_STOP_REASON.txt"
            note.parent.mkdir(parents=True, exist_ok=True)
            with open(note, "a", encoding="utf-8") as fh:
                fh.write(f"{_dt.datetime.now().isoformat(timespec='seconds')} exit {code} [{self.root}] "
                         f"({self.role}): {reason}\n")
        except OSError:
            pass
        if code in (EXIT_FAILURES, EXIT_OVERTIME):
            try:
                (self.root / "STOP").write_text(reason + "\n", encoding="utf-8")
            except OSError:
                pass
        kill_children()
        os._exit(code)


def kill_children() -> None:
    """Terminate this process's worker processes (joblib/loky) before exiting."""
    try:
        import psutil
        procs = psutil.Process().children(recursive=True)
        for c in procs:
            try:
                c.kill()
            except psutil.Error:
                pass
        psutil.wait_procs(procs, timeout=10)
        return
    except ImportError:
        pass
    try:
        from joblib.externals.loky import get_reusable_executor
        get_reusable_executor().shutdown(wait=False, kill_workers=True)
    except Exception:  # noqa: BLE001
        pass
