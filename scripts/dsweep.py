"""Follow-up M3 (DECISIONS.md #37): scaling with the number of qubits d, without training.

    python scripts/dsweep.py [--part kernels|vqc|all]

kernels : d = 2 ... 12, 500 preprocessed pool points per dataset (HM d >= 3, MAGIC d <= 10; Ad-hoc: uniform inputs on
          [0, pi]^d without the label-margin acceptance step), gamma in {2^-5, 2^-3, 2^-1, 1, 2}: off-diagonal mean and
          variance and effective rank (participation ratio) of the ZZ and Angle Grams; Haar reference 1/2^d.
          -> results/followup/m3_dsweep/kernels.csv
vqc     : the Tier 1 VQC circuit (data re-uploading, Rot, CNOT ring, <Z_0>) with theta ~ U[0, 2 pi) as in training,
          simulated by followup.fast_vqc (same circuit as models.vqc_qnode, checked to 1e-12 before use).
          For 128 random initialisations x 8 inputs per dataset: d<Z_0>/d theta_k by backprop; variance over the
          initialisations, averaged over parameters k and inputs. L in {1, 4}, gamma in {0.25, 1}.
          -> results/followup/m3_dsweep/vqc_gradients.csv, fits.csv
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qlowdata.followup import generator_seed, load_followup, out_dir, write_provenance  # noqa: E402

DATASETS = ["hidden_manifold", "two_curves", "adhoc_zz", "magic"]


def points(cfg: dict, m3: dict, dataset: str, d: int) -> np.ndarray | None:
    """500 preprocessed points for (dataset, d), or None when the dataset does not exist at this d."""
    from qlowdata.data import generate_hidden_manifold, generate_two_curves, load_magic_raw
    from qlowdata.preprocess import Preprocessor
    from qlowdata.utils import path_of
    n = int(m3["n_points"])
    pp = dict(percentiles=tuple(cfg["preprocess"]["percentiles"]), target_range=tuple(cfg["preprocess"]["target_range"]))
    if dataset == "hidden_manifold":
        if d < int(m3["hm_min_d"]):
            return None
        X, _ = generate_hidden_manifold(d, cfg["datasets"][dataset]["manifold_dim"], n, generator_seed(cfg, dataset, d))
    elif dataset == "two_curves":
        dc = cfg["datasets"][dataset]
        X, _ = generate_two_curves(d, dc["degree"], dc["offset"], dc["noise"], n, generator_seed(cfg, dataset, d))
    elif dataset == "adhoc_zz":
        rng = np.random.default_rng(np.random.SeedSequence([generator_seed(cfg, dataset, d), 7]))
        X = rng.uniform(0.0, 2 * np.pi, size=(n, d))
    else:
        if d > int(m3["magic_max_d"]):
            return None
        Xr, _ = load_magic_raw(path_of(cfg, "raw") / cfg["datasets"]["magic"]["file"])
        pre = Preprocessor("magic", d, **pp).fit(Xr)
        rng = np.random.default_rng(np.random.SeedSequence([cfg["base_seed"], 3, d, 7]))
        return pre.transform(Xr[rng.choice(len(Xr), n, replace=False)])
    return Preprocessor(dataset, d, **pp).fit(X).transform(X)


def part_kernels(fcfg, cfg, log):
    import pandas as pd
    from qlowdata.embeddings import statevectors
    from qlowdata.kernels import fidelity_gram
    m3 = fcfg["m3_dsweep"]
    od = out_dir(fcfg, "m3_dsweep")
    rows = []
    for d in m3["d"]:
        for ds in DATASETS:
            X = points(cfg, m3, ds, d)
            if X is None:
                continue
            t = time.perf_counter()
            iu = np.triu_indices(len(X), 1)
            for kind in ("zz", "angle"):
                for g in m3["gamma"]:
                    K = fidelity_gram(statevectors(kind, X, gamma=float(g), reps=int(cfg["embeddings"]["zz_reps"])))
                    off = K[iu]
                    w = np.clip(np.linalg.eigvalsh(K / len(X)), 0.0, None)
                    rows.append({"d": d, "dataset": ds, "embedding": kind, "gamma": float(g),
                                 "offdiag_mean": float(off.mean()), "offdiag_var": float(off.var()),
                                 "eff_rank": float(w.sum() ** 2 / np.sum(w ** 2)), "haar_mean": 2.0 ** -d,
                                 "n_points": len(X)})
            log(f"[m3-kernels] d={d} {ds} ({time.perf_counter() - t:.1f}s)")
    pd.DataFrame(rows).to_csv(od / "kernels.csv", index=False)
    write_provenance(od / "kernels_provenance.json", fcfg)


def part_vqc(fcfg, cfg, log):
    import pandas as pd
    import torch
    from qlowdata.followup import check_fast_vqc, fast_vqc
    from qlowdata.models import DTYPE
    from qlowdata.utils import limit_threads
    limit_threads(2)
    log(f"[m3-vqc] fast simulator vs vqc_qnode: max |diff| = {check_fast_vqc():.1e}")
    m3 = fcfg["m3_dsweep"]
    v = m3["vqc"]
    od = out_dir(fcfg, "m3_dsweep")
    rows = []
    for d in m3["d"]:
        Xs = []
        for ds in DATASETS:
            X = points(cfg, m3, ds, d)
            if X is None:
                continue
            rng = np.random.default_rng(np.random.SeedSequence([int(v["seed"]), d, DATASETS.index(ds)]))
            Xs.append(X[rng.choice(len(X), int(v["inputs_per_dataset"]), replace=False)])
        X = np.concatenate(Xs)                                       # (n_in, d)
        n_in, n_init, B = len(X), int(v["n_inits"]), int(v["batch"])
        for L in v["L"]:
            circ = fast_vqc(d, int(L))
            g_init = torch.Generator().manual_seed(int(v["seed"]) + 1000 * d + L)
            thetas = torch.rand((n_init, int(L), d, 3), generator=g_init, dtype=DTYPE) * (2 * np.pi)
            for gamma in v["gamma"]:
                t = time.perf_counter()
                pairs = [(i, j) for i in range(n_init) for j in range(n_in)]
                G = np.empty((n_init, n_in, int(L) * d * 3))
                for s in range(0, len(pairs), B):
                    chunk = pairs[s:s + B]
                    th = thetas[[p[0] for p in chunk]].clone().requires_grad_(True)
                    xb = torch.as_tensor(X[[p[1] for p in chunk]], dtype=DTYPE)
                    f = circ(xb, th, float(gamma))
                    f.sum().backward()
                    gr = th.grad.reshape(len(chunk), -1).numpy()
                    for (i, j), gvec in zip(chunk, gr):
                        G[i, j] = gvec
                var_k = G.var(axis=0)                                # variance over initialisations, (n_in, P)
                rows.append({"d": d, "L": int(L), "gamma": float(gamma), "n_inits": n_init, "n_inputs": n_in,
                             "grad_var_mean": float(var_k.mean()),
                             "grad_var_first_param": float(var_k[:, 0].mean()),
                             "grad_var_last_layer": float(var_k[:, -3 * d:].mean()),
                             "grad_mean_abs": float(np.abs(G.mean(axis=0)).mean()),
                             "seconds": time.perf_counter() - t})
                log(f"[m3-vqc] d={d} L={L} gamma={gamma}: Var = {var_k.mean():.3e} ({time.perf_counter() - t:.1f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(od / "vqc_gradients.csv", index=False)
    write_provenance(od / "vqc_provenance.json", fcfg)
    fits(fcfg, od, log)


def fits(fcfg, od, log):
    """OLS of log2(variance) on d for d >= fit_min_d: slope = log2 decay factor per added qubit."""
    import pandas as pd
    m3 = fcfg["m3_dsweep"]
    dmin = int(m3["fit_min_d"])
    rows = []

    def ols(x, y):
        X = np.vstack([np.ones_like(x), x]).T
        beta, res, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        s2 = resid @ resid / max(len(x) - 2, 1)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        return beta[1], se

    if (od / "vqc_gradients.csv").exists():
        v = pd.read_csv(od / "vqc_gradients.csv")
        for (L, g), sub in v[v.d >= dmin].groupby(["L", "gamma"]):
            b, se = ols(sub.d.values.astype(float), np.log2(sub.grad_var_mean.values))
            rows.append({"quantity": "vqc_grad_var", "L": L, "gamma": g, "embedding": "", "dataset": "",
                         "slope_log2_per_qubit": b, "slope_se": se, "factor_per_qubit": 2.0 ** b})
    if (od / "kernels.csv").exists():
        k = pd.read_csv(od / "kernels.csv")
        for (emb, g, ds), sub in k[k.d >= dmin].groupby(["embedding", "gamma", "dataset"]):
            if len(sub) < 3:
                continue
            b, se = ols(sub.d.values.astype(float), np.log2(np.clip(sub.offdiag_var.values, 1e-300, None)))
            rows.append({"quantity": "kernel_offdiag_var", "L": "", "gamma": g, "embedding": emb, "dataset": ds,
                         "slope_log2_per_qubit": b, "slope_se": se, "factor_per_qubit": 2.0 ** b})
    pd.DataFrame(rows).to_csv(od / "fits.csv", index=False)
    log(f"[m3] wrote {od / 'fits.csv'}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/followup.yaml")
    ap.add_argument("--part", default="all", choices=["kernels", "vqc", "all"])
    a = ap.parse_args(argv)
    fcfg, cfg = load_followup(a.config)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)
    if a.part in ("kernels", "all"):
        part_kernels(fcfg, cfg, log)
    if a.part in ("vqc", "all"):
        part_vqc(fcfg, cfg, log)
    fits(fcfg, out_dir(fcfg, "m3_dsweep"), log)


if __name__ == "__main__":
    main()
