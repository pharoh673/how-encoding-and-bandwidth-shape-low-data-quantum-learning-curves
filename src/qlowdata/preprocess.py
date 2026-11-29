"""Preprocessing: identical for every model, unsupervised, fitted on the training pool only.

hidden_manifold, two_curves : standardize -> robust MinMax (pool 1st-99th pct -> [0, pi], clip)
magic                       : standardize -> PCA(d) -> robust MinMax
adhoc_zz                    : x / 2 (x ~ U[0, 2pi]^d, range known)
Every quantum embedding then multiplies these features by the bandwidth gamma.
"""
from __future__ import annotations

import numpy as np


class Preprocessor:
    def __init__(self, dataset: str, d: int, percentiles=(1, 99), target_range=(0.0, np.pi)):
        self.dataset = dataset
        self.d = d
        self.percentiles = tuple(float(p) for p in percentiles)
        self.target_range = tuple(float(t) for t in target_range)
        self.fitted = False

    # -- fit on the training pool only
    def fit(self, X_pool: np.ndarray) -> "Preprocessor":
        X = np.asarray(X_pool, dtype=np.float64)
        if self.dataset == "adhoc_zz":
            self.fitted = True
            return self
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0, ddof=0)
        self.scale_[self.scale_ == 0] = 1.0
        Z = (X - self.mean_) / self.scale_
        if self.dataset == "magic":
            from sklearn.decomposition import PCA
            self.pca_ = PCA(n_components=self.d, svd_solver="full").fit(Z)
            Z = self.pca_.transform(Z)
        elif Z.shape[1] != self.d:
            raise ValueError(f"{self.dataset}: expected {self.d} features, got {Z.shape[1]}")
        self.lo_ = np.percentile(Z, self.percentiles[0], axis=0)
        self.hi_ = np.percentile(Z, self.percentiles[1], axis=0)
        span = self.hi_ - self.lo_
        span[span == 0] = 1.0
        self.span_ = span
        self.fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted:
            raise RuntimeError("Preprocessor not fitted")
        X = np.asarray(X, dtype=np.float64)
        if self.dataset == "adhoc_zz":
            return X / 2.0
        Z = (X - self.mean_) / self.scale_
        if self.dataset == "magic":
            Z = self.pca_.transform(Z)
        a, b = self.target_range
        U = a + (Z - self.lo_) / self.span_ * (b - a)
        return np.clip(U, a, b)

    def state(self) -> dict:
        if self.dataset == "adhoc_zz":
            return {"rule": "x/2"}
        st = {"rule": "standardize" + ("->pca" if self.dataset == "magic" else "") + "->robust_minmax",
              "mean": self.mean_.tolist(), "scale": self.scale_.tolist(),
              "lo": self.lo_.tolist(), "hi": self.hi_.tolist(), "percentiles": list(self.percentiles),
              "target_range": list(self.target_range)}
        if self.dataset == "magic":
            st["pca_components"] = self.pca_.components_.tolist()
            st["pca_mean"] = self.pca_.mean_.tolist()
            st["pca_explained_variance_ratio"] = self.pca_.explained_variance_ratio_.tolist()
        return st
