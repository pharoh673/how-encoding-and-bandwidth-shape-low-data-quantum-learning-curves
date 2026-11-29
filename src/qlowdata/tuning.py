"""Fair-comparison layer: equal-budget CV tuning, OOF-AUC selection, refit, threshold rule, run record."""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.model_selection import StratifiedKFold

from .kernels import kernel_diagnostics
from .metrics import auc, best_ba_threshold, performance
from .models import KernelFamily, family, model_configs, vqc_layers
from .utils import KERNEL_MODELS, MODEL_ID, TAG_FOLDS, run_seedseq, seed_int


@dataclass
class RunContext:
    cfg: dict
    dataset: str
    d: int
    seed: int
    N: int
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    train_idx: np.ndarray
    state_getter: object = None          # callable(kind, gamma, split) -> pool/test statevectors (full arrays)
    config_ids: list = field(default_factory=list)

    def states(self, kind: str, gamma: float, split: str) -> np.ndarray:
        if split == "train":
            return np.asarray(self.state_getter(kind, gamma, "pool")[self.train_idx])
        return np.asarray(self.state_getter(kind, gamma, "test"))


def n_folds(N: int, cfg: dict) -> int:
    """k = min(5, N/2) for N <= 16, k = 3 for N >= 32."""
    t = cfg["tuning"]
    return int(min(t["k_small"], N // 2)) if N <= 16 else int(t["k_large"])


def make_folds(ctx: RunContext, model: str, config_ids: list[int]) -> list[list[tuple[np.ndarray, np.ndarray]]]:
    """Stratified k-fold splits of the training set, one list per config.

    fold_seed_scope = shared     : SeedSequence([base, dataset_id, d, seed, N, TAG_FOLDS]) -> identical folds for
                                   every model and config of this (dataset, d, seed, N) [paired tuning]
    fold_seed_scope = per_config : SeedSequence([base, dataset_id, d, seed, N, model_id, config_id])
    """
    k = n_folds(ctx.N, ctx.cfg)
    scope = ctx.cfg["tuning"].get("fold_seed_scope", "shared")
    out = []
    for cid in config_ids:
        if scope == "shared":
            ss = run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, TAG_FOLDS)
        elif scope == "per_config":
            ss = run_seedseq(ctx.cfg, ctx.dataset, ctx.d, ctx.seed, ctx.N, MODEL_ID[model], cid)
        else:
            raise ValueError(scope)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed_int(ss))
        out.append([(tr, va) for tr, va in skf.split(np.zeros(ctx.N), ctx.y_train)])
    return out


def tune_and_fit(ctx: RunContext, model: str, fixed_config_id: int | None = None) -> dict:
    """Full protocol for one run.

    fixed_config_id=None : tune over the 12 configs by pooled-OOF AUC, refit the best.
    fixed_config_id=c    : (random-label test) reuse config c; OOF predictions are still computed (k fits) so the
                           threshold rule is identical.
    """
    cfg = ctx.cfg
    configs = model_configs(cfg, model, ctx.dataset, ctx.d)
    assert len(configs) == cfg["tuning"]["n_configs"] == 12, "equal-budget assertion failed"
    fam = family(model)
    ids = list(range(len(configs))) if fixed_config_id is None else [int(fixed_config_id)]
    cand = [configs[i] for i in ids]
    ctx.config_ids = ids
    folds = make_folds(ctx, model, ids)

    t0 = time.perf_counter()
    oof, cost_tune = fam.oof_scores(ctx, cand, folds)
    cv_aucs = np.array([auc(ctx.y_train, oof[i]) for i in range(len(cand))])
    finite = np.where(np.isfinite(cv_aucs), cv_aucs, -np.inf)
    best_local = int(np.argmax(finite))            # ties -> first config in grid order
    t_tune = time.perf_counter() - t0

    sel_id = ids[best_local]
    sel = configs[sel_id]
    threshold = best_ba_threshold(ctx.y_train, oof[best_local])

    t1 = time.perf_counter()
    fit = fam.refit(ctx, sel, sel_id)
    t_fit = time.perf_counter() - t1

    perf = performance(ctx.y_train, fit.train_scores, ctx.y_test, fit.test_scores, threshold,
                       fit.prob_train, fit.prob_test, fit.reg_train, fit.reg_test)
    row = {
        "selected_config_id": sel_id,
        "cv_auc_selected": float(cv_aucs[best_local]),
        "n_configs_evaluated": len(cand),
        "k_folds": n_folds(ctx.N, cfg),
        "n_params": fit.n_params,
        **perf,
        "failed_run": bool(perf["train_auc"] < cfg["diagnostics"]["failed_auc"]) if np.isfinite(perf["train_auc"]) else True,
        "wall_time_tuning_s": t_tune,
        "wall_time_fit_s": t_fit,
        "sim_circuits_tuning": int(cost_tune["sim_circuits"]),
        "sim_circuits_final": int(fit.sim_circuits),
        "hw_circuits_tuning": int(cost_tune["hw_circuits"]),
        "hw_circuits_final": int(fit.hw_circuits),
    }
    for k_, v in sel.items():
        row[f"hp_{k_}"] = v
    # model-specific scalar extras
    for key in ("final_train_loss", "vqc_grad_var_init", "vqc_grad_theta0_init", "vqc_grad_norm_init",
                "n_support", "gamma_rbf", "mlp_width", "n_iter", "a_final", "b_final"):
        if key in fit.extras:
            row[key] = fit.extras[key]
    # kernel diagnostics at the selected kernel parameter
    if model in KERNEL_MODELS:
        t2 = time.perf_counter()
        assert isinstance(fam, KernelFamily)
        row.update(kernel_diagnostics(fit.K_train, ctx.y_train, fam.sK_alpha(sel),
                                      cfg["diagnostics"]["s_K_alpha_ref"], cfg["diagnostics"]["n_eigs"]))
        row["wall_time_diag_s"] = time.perf_counter() - t2
    details = {
        "configs": configs,
        "evaluated_config_ids": ids,
        "cv_auc_per_config": cv_aucs,
        "folds": [[va.tolist() for _, va in fl] for fl in folds[:1]],
        "fold_seed_scope": cfg["tuning"].get("fold_seed_scope", "shared"),
        "selected_config": sel,
        "loss_curve_final_fit": fit.extras.get("loss_curve"),
        "theta_final": fit.extras.get("theta_final"),
        "train_scores": fit.train_scores, "oof_scores_selected": oof[best_local],
    }
    return {"row": row, "details": details}


def model_L(model: str):
    return vqc_layers(model) if model.startswith("VQC") else None
