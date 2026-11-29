"""qlowdata: QML in the low-data regime (QSVM vs VQC), Tier 1 experiment."""
import os as _os
import sys as _sys

__version__ = "0.1.0"

# PennyLane 0.43.2 imports JAX whenever it is installed, and its optional program-capture module fails with
# JAX >= 0.8 (AttributeError: jax.interpreters.partial_eval has no DynamicJaxprTrace). The author's venv
# has JAX 0.11.2 for other projects. qlowdata never uses JAX, so PennyLane is imported once with JAX hidden
# (it then records JAX as unavailable). The block is removed right afterwards: leaving `sys.modules["jax"] =
# None` in place would break SciPy's array-API helpers (scipy.stats). Set QLOWDATA_ALLOW_JAX=1 to disable.
JAX_BLOCKED = False
if _os.environ.get("QLOWDATA_ALLOW_JAX") != "1" and "jax" not in _sys.modules and "pennylane" not in _sys.modules:
    _sys.modules["jax"] = None  # `import jax` -> ImportError, so PennyLane treats JAX as absent
    try:
        import pennylane as _qml  # noqa: F401
        JAX_BLOCKED = True
    finally:
        if _sys.modules.get("jax", 0) is None:
            del _sys.modules["jax"]
