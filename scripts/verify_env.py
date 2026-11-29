"""Stage 0 check: Python/package versions, imports, data + vendor checksums. Needs no internet access.

    python scripts/verify_env.py
Writes the same report to results/logs/verify_env.txt.
"""
from __future__ import annotations

import hashlib
import platform
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "data/raw/magic/magic04.data": "e9314b7ebd4b4b59a3b3d65f7316663963777b16a46786877651dbbaa640b36a",
    "data/raw/magic/magic04.names": "6b74a329008ea6d062d0c0acf34f0a4aa0e7ce7d1aaeebce4ae5995c06a7abc2",
    "vendor/qml_benchmarks_data/hidden_manifold.py": "b269787d47d0f2a04bb397c8e4649ff576eef354882361cecb5a3e2faef3ca4b",
    "vendor/qml_benchmarks_data/two_curves.py": "4290f5359030bc10388044e2ecb3010343c6a75ac7879d0a021ac0f68b45bff0",
    "vendor/qml_benchmarks_data/LICENSE": "1eb85fc97224598dad1852b5d6483bbcf0aa8608790dcc657a5a2a761ae9c8c6",
}
PACKAGES = ["numpy", "scipy", "scikit-learn", "pandas", "pyarrow", "joblib", "torch", "pennylane",
            "pennylane_lightning", "matplotlib", "pyyaml", "pytest", "threadpoolctl"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    lines, ok = [], True

    def out(s=""):
        print(s, flush=True)
        lines.append(s)

    out(f"python      {sys.version.split()[0]}  ({sys.executable})")
    out(f"platform    {platform.platform()}")
    if sys.version_info[:2] != (3, 12):
        out("FAIL: Python 3.12 required")
        ok = False
    for name in PACKAGES:
        try:
            out(f"{name:<20}{metadata.version(name)}")
        except metadata.PackageNotFoundError:
            out(f"{name:<20}MISSING")
            ok = False

    try:
        out(f"{'jax (not used)':<20}{metadata.version('jax')}")
    except metadata.PackageNotFoundError:
        pass

    out("")
    try:
        sys.path.insert(0, str(ROOT / "src"))
        import qlowdata  # hides JAX from PennyLane before PennyLane is imported (see src/qlowdata/__init__.py)
        out(f"qlowdata {qlowdata.__version__}: JAX hidden from PennyLane = {qlowdata.JAX_BLOCKED}")
        import numpy as np
        import pennylane as qml
        import sklearn
        import torch
        dev = qml.device("default.qubit", wires=2)

        @qml.qnode(dev, interface="torch", diff_method="backprop")
        def c(x):
            qml.RY(x[..., 0], wires=0)
            qml.CNOT(wires=[0, 1])
            return qml.expval(qml.PauliZ(1))

        x = torch.tensor([[0.3], [1.2]], dtype=torch.float64, requires_grad=True)
        val = c(x)
        val.sum().backward()
        assert np.allclose(val.detach().numpy(), np.cos([0.3, 1.2]))
        lq = qml.device("lightning.qubit", wires=2)
        out(f"imports OK: pennylane {qml.__version__}, torch {torch.__version__}, sklearn {sklearn.__version__}; "
            f"default.qubit broadcasting+backprop OK; lightning.qubit OK ({type(lq).__name__})")
        out(f"torch threads {torch.get_num_threads()}, CUDA available: {torch.cuda.is_available()}"
            + (f" ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else ""))
    except Exception as exc:  # noqa: BLE001
        out(f"FAIL: imports/smoke circuit: {type(exc).__name__}: {exc}")
        ok = False

    out("")
    out("checksums (raw data + vendored generator code):")
    for rel, exp in EXPECTED.items():
        p = ROOT / rel
        if not p.exists():
            out(f"  MISSING  {rel}")
            ok = False
            continue
        got = sha256(p)
        flag = "OK  " if got == exp else "FAIL"
        ok &= got == exp
        out(f"  {flag}  {got}  {rel}")
    sums = ROOT / "data" / "CHECKSUMS.sha256"
    if sums.exists():
        bad = n = 0
        for line in sums.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            h, rel = line.split("  ", 1)
            n += 1
            p = ROOT / rel
            if not p.exists() or sha256(p) != h:
                bad += 1
                out(f"  CHANGED/MISSING  {rel}")
        out(f"data/CHECKSUMS.sha256: {n - bad}/{n} files match")
        ok &= bad == 0
    else:
        out("data/CHECKSUMS.sha256 not written yet (created by `python -m qlowdata.run --prepare-only`)")

    out("")
    out("RESULT: OK" if ok else "RESULT: PROBLEMS FOUND")
    logdir = ROOT / "results" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    (logdir / "verify_env.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
