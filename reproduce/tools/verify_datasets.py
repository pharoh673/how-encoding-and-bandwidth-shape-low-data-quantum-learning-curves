"""Regenerate the fixed benchmark data in memory and compare it with the archive."""

import json
from pathlib import Path
import sys

import numpy as np

from qlowdata.data import build_dataset, load_dataset
from qlowdata.utils import load_config


def main(output):
    checks = []
    for config in ("configs/tier1.yaml", "configs/r39/r5_k1.yaml", "configs/r39/r5_k2.yaml"):
        cfg = load_config(config)
        for dataset in cfg["grid"]["datasets"]:
            for d in cfg["grid"]["d"]:
                archived = load_dataset(cfg, dataset, d)
                regenerated = build_dataset(cfg, dataset, d)["arrays"]
                if set(regenerated) != set(archived) - {"meta"}:
                    raise RuntimeError(f"{config}, {dataset}, d={d}: regenerated arrays differ in scope")
                for name, array in regenerated.items():
                    context = f"{config}, {dataset}, d={d}, {name}"
                    if array.dtype.kind in "biu":
                        np.testing.assert_array_equal(array, archived[name], err_msg=context)
                        error = 0.0
                    else:
                        np.testing.assert_allclose(array, archived[name], atol=2e-10, rtol=0, err_msg=context)
                        error = float(np.max(np.abs(array - archived[name])))
                    checks.append({"config": config, "dataset": dataset, "d": d, "array": name,
                                   "max_absolute_error": error})
                print(f"{config}: {dataset} at d={d} matches", flush=True)
    output.write_text(json.dumps(checks, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
