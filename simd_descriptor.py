"""Family-cross-fitted SIMD-inspired regression descriptors.

System regression coefficients and temperature-bin ZT statistics are estimated
only from the dictionary rows. Group cross-fitting prevents a training family's
labels from being used in its own descriptor. This is intentionally stricter
than the official implementation's in-sample family target statistics.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from reproduce import anchor_vector, atomic_attributes


class FamilyDescriptor:
    def __init__(self, k: int = 1):
        if k < 1:
            raise ValueError("k must be positive")
        self.k = k
        self.attributes = atomic_attributes()

    @lru_cache(maxsize=50000)
    def anchor(self, system: str) -> np.ndarray:
        return anchor_vector(system, self.attributes)

    def fit(self, x: np.ndarray, y: np.ndarray, groups: np.ndarray) -> FamilyDescriptor:
        self.ids, inv = np.unique(groups.astype(str), return_inverse=True)
        order = np.argsort(inv, kind="stable")
        boundaries = np.r_[0, np.cumsum(np.bincount(inv))]
        vectors = np.zeros((len(self.ids), x.shape[1]), dtype=float)
        stats = np.zeros((len(self.ids), 16), dtype=float)
        for n in range(len(self.ids)):
            indices = order[boundaries[n]:boundaries[n + 1]]
            matrix, target = x[indices], y[indices]
            active = np.any(matrix != 0, axis=0)
            if active.any():
                vectors[n, active] = np.linalg.lstsq(matrix[:, active], target, rcond=None)[0]
            for b, mask in enumerate((matrix[:, -1] < 300,
                                      (matrix[:, -1] >= 300) & (matrix[:, -1] < 600),
                                      (matrix[:, -1] >= 600) & (matrix[:, -1] < 800),
                                      matrix[:, -1] >= 800)):
                vals = target[mask]
                if len(vals):
                    stats[n, 4*b:4*b+4] = vals.mean(), vals.std(), vals.min(), vals.max()
        self.descriptors = np.hstack((StandardScaler().fit_transform(vectors), stats)).astype(np.float32)
        self.anchors = np.stack([self.anchor(group) for group in self.ids])
        self.lookup = {group: i for i, group in enumerate(self.ids)}
        return self

    def transform(self, x: np.ndarray, groups: np.ndarray, use_known: bool = True) -> np.ndarray:
        unique, inv = np.unique(groups.astype(str), return_inverse=True)
        result = np.empty((len(unique), self.descriptors.shape[1]), dtype=np.float32)
        for i, group in enumerate(unique):
            if use_known and group in self.lookup:
                result[i] = self.descriptors[self.lookup[group]]
                continue
            dist = ((self.anchors - self.anchor(group)) ** 2).sum(axis=1) + 1e-6
            n = min(self.k, len(dist))
            nearest = np.argpartition(dist, n - 1)[:n]
            weights = 1 / dist[nearest]
            result[i] = np.average(self.descriptors[nearest], axis=0, weights=weights)
        return np.hstack((x, result[inv]))


def cross_fit(x: np.ndarray, y: np.ndarray, groups: np.ndarray, k: int, seed: int, folds: int = 3) -> np.ndarray:
    """Produce descriptors for every row using dictionaries excluding its family."""
    ids = np.unique(groups.astype(str))
    if len(ids) < folds:
        raise ValueError("Not enough distinct families for cross-fitting")
    shuffled = np.random.default_rng(seed).permutation(ids)
    assignment = {g: i % folds for i, g in enumerate(shuffled)}
    fold_ids = pd.Series(groups).map(assignment).to_numpy()
    features = np.empty((len(x), x.shape[1] * 2 + 16), dtype=np.float32)
    for i in range(folds):
        mask = fold_ids == i
        descriptor = FamilyDescriptor(k).fit(x[~mask], y[~mask], groups[~mask])
        features[mask] = descriptor.transform(x[mask], groups[mask], use_known=False)
        print(f"    SIMD crossfit {i+1}/{folds}: {int(mask.sum())} rows", flush=True)
    return features
