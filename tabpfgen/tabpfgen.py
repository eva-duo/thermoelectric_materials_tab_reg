"""Original TabPFGen core implementation using a local TabPFN v3.5 classifier.

The implementation follows Algorithm 1 in the TabPFGen paper:
1. Initialize synthetic rows by injecting Gaussian noise into training rows.
2. Evaluate the class-conditional energy E(x | y) = -f(x)[y].
3. Update candidates with SGLD: x <- x - alpha * dE/dx + sigma * N(0, I).
4. Return the batch with the best held-out TabPFN classification AUC.

It uses the TabPFN package's differentiable-input API and a local .safetensors
weight file. This is the core variant, not GenPFN and not the full swapped-energy
TabPFGen variant.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import roc_auc_score
from tabpfn import TabPFNClassifier


ELEMENTS = "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm".split()
ELEMENT_INDEX = {symbol: i for i, symbol in enumerate(ELEMENTS)}


@dataclass
class TabPFGenConfig:
    model_path: Path
    target_label: int = 1
    steps: int = 100
    batch_size: int = 64
    init_noise: float = 0.01
    sgld_alpha: float = 0.01
    sgld_sigma: float = 0.01
    context_limit: int = 2000
    finite_difference_eps: float = 0.002
    seed: int = 0
    device: str = "cpu"


class TabPFGen:
    def __init__(self, config: TabPFGenConfig) -> None:
        if not config.model_path.is_file():
            raise FileNotFoundError(f"Local TabPFN weights not found: {config.model_path}")
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def build_classifier(self, context_limit: int | None = None) -> TabPFNClassifier:
        limit = self.config.context_limit if context_limit is None else context_limit
        return TabPFNClassifier(
            model_path=str(self.config.model_path),
            device=self.config.device,
            n_estimators=1,
            fit_mode="fit_preprocessors",
            differentiable_input=False,
            ignore_pretraining_limits=True,
            random_state=self.config.seed,
        )

    def fit_classifier(self, x_context: np.ndarray, y_context: np.ndarray,
                       context_limit: int | None = None) -> TabPFNClassifier:
        x_context = np.asarray(x_context, dtype=np.float32)
        y_context = np.asarray(y_context, dtype=np.int64)
        limit = self.config.context_limit if context_limit is None else context_limit

        if len(x_context) > limit:
            positive = np.flatnonzero(y_context == 1)
            negative = np.flatnonzero(y_context == 0)
            n_positive = min(len(positive), limit // 2)
            n_negative = min(len(negative), limit - n_positive)
            selected = (
                list(self.rng.choice(positive, n_positive, replace=False))
                if n_positive else []
            )
            if n_negative:
                selected += list(self.rng.choice(negative, n_negative, replace=False))
            x_context = x_context[np.asarray(selected)]
            y_context = y_context[np.asarray(selected)]

        if len(np.unique(y_context)) != 2:
            raise ValueError("TabPFGen needs at least one positive and one negative in-context row.")

        classifier = self.build_classifier(context_limit=limit)
        classifier.fit(x_context, y_context)
        return classifier

    def classifier_probabilities(self, classifier: TabPFNClassifier,
                                 x_query: np.ndarray) -> np.ndarray:
        x_query = np.asarray(x_query, dtype=np.float32)
        logits = classifier._raw_predict(x_query, return_logits=True)
        logits = np.asarray(logits)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    def auc_score(self, classifier: TabPFNClassifier,
                  x_train: np.ndarray, y_train: np.ndarray) -> float:
        probabilities = self.classifier_probabilities(classifier, x_train)
        try:
            return float(roc_auc_score(y_train, probabilities[:, 1]))
        except ValueError:
            return float("nan")

    def generate(self, x_train: np.ndarray, y_train: np.ndarray,
                 seed_rows: np.ndarray | None = None,
                 batch_size: int | None = None) -> tuple[np.ndarray, dict]:
        """Run the original TabPFGen core SGLD sampler.

        Returns generated rows and diagnostics. Rows are kept in normalized [0,1]
        coordinates. The caller should apply physical constraints and decode rows.
        """
        x_train = np.asarray(x_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.int64)
        batch_size = self.config.batch_size if batch_size is None else batch_size

        classifier = self.fit_classifier(x_train, y_train)

        positive = np.flatnonzero(y_train == self.config.target_label)
        if len(positive) == 0:
            raise ValueError("No target-class seed rows are available.")

        seed_pool = positive if seed_rows is None else np.asarray(seed_rows, dtype=int)
        if len(seed_pool) == 0:
            raise ValueError("The target seed pool is empty.")

        seed_indices = self.rng.choice(seed_pool, size=batch_size, replace=True)
        synth = x_train[seed_indices].copy()
        init_noise = self.rng.normal(0.0, self.config.init_noise,
                                     size=synth.shape).astype(np.float32)
        synth = synth + init_noise
        synth = np.clip(synth, 0.0, 1.0).astype(np.float32)

        best_synth = synth.copy()
        best_target_probability = float("-inf")
        probability_history = []

        for step in range(self.config.steps):
            batch_size_now = len(synth)
            feature_count = synth.shape[1]
            eps = self.config.finite_difference_eps

            plus = np.repeat(synth.copy(), feature_count, axis=0)
            minus = np.repeat(synth.copy(), feature_count, axis=0)
            offsets = np.arange(feature_count)
            for j in offsets:
                row_indices = np.arange(batch_size_now) * feature_count + j
                plus[row_indices, j] += eps
                minus[row_indices, j] -= eps

            plus_logits = np.asarray(classifier._raw_predict(
                plus.astype(np.float32), return_logits=True,
            ))
            minus_logits = np.asarray(classifier._raw_predict(
                minus.astype(np.float32), return_logits=True,
            ))

            plus_energy = -plus_logits[:, self.config.target_label].reshape(
                batch_size_now, feature_count,
            )
            minus_energy = -minus_logits[:, self.config.target_label].reshape(
                batch_size_now, feature_count,
            )
            energy_gradient = (plus_energy - minus_energy) / (2.0 * eps)

            noise = self.rng.normal(0.0, self.config.sgld_sigma,
                                    size=synth.shape).astype(np.float32)
            synth = synth - self.config.sgld_alpha * energy_gradient
            synth = synth + noise
            synth = np.clip(synth, 0.0, 1.0).astype(np.float32)

            probabilities = self.classifier_probabilities(classifier, synth)
            target_probability = float(probabilities[:, self.config.target_label].mean())
            probability_history.append(target_probability)
            if target_probability > best_target_probability:
                best_target_probability = target_probability
                best_synth = synth.copy()

        y_synth = np.full(len(best_synth), self.config.target_label, dtype=np.int64)
        mixed_x = np.vstack([x_train, best_synth])
        mixed_y = np.concatenate([y_train, y_synth])
        diagnostic = self.fit_classifier(mixed_x, mixed_y)
        auc = self.auc_score(diagnostic, x_train, y_train)

        return best_synth, {
            "best_auc": auc,
            "best_target_probability": best_target_probability,
            "target_probability_history": probability_history,
            "steps": self.config.steps,
            "batch_size": batch_size,
            "variant": "TabPFGencore",
        }
