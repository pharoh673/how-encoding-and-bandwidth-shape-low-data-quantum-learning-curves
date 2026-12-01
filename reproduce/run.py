"""Run or replay the benchmark and verify the numerical results."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys

from workflow import ROOT, Workflow, plan, reference_manifest


@contextmanager
def active_run(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".run.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another process is using {work}") from error
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quick", "full", "smoke"))
    parser.add_argument("--work", type=Path, help="separate output directory, reused to resume")
    parser.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="parallel CPU workers")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="VQC training backend")
    parser.add_argument("--dry-run", action="store_true", help="list the full grid without fitting")
    parser.add_argument("--plan-file", type=Path, help="write full-grid keys to a new CSV")
    parser.add_argument("--resume", action="store_true", help="use the existing work directory and checkpoints")
    args = parser.parse_args()

    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12.")
    if args.jobs < 1:
        parser.error("--jobs must be at least 1.")
    if (args.dry_run or args.resume) and args.mode != "full":
        parser.error("--dry-run and --resume apply to full.")
    if args.plan_file and not args.dry_run:
        parser.error("--plan-file requires --dry-run.")

    default = ROOT / "reproduction-output" / args.mode
    work = (args.work or default).resolve()
    if work.is_relative_to(ROOT) and not work.is_relative_to(ROOT / "reproduction-output"):
        parser.error("Use reproduction-output/ or a work directory outside this checkout.")
    try:
        if args.dry_run:
            reference_manifest()
            plan(work, args.plan_file)
        else:
            with active_run(work):
                Workflow(args.mode, work, args.jobs, args.device).execute()
            print(f"Report written to {work / 'report.json'}")
    except (OSError, RuntimeError, AssertionError, ValueError) as error:
        raise SystemExit(f"Reproduction stopped: {error}") from error


if __name__ == "__main__":
    main()
