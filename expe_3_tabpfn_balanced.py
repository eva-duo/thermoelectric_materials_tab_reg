#!/usr/bin/env python3
"""Strict 10-slot TabPFN class-balance ablation for high-ZT screening.

The paper labels are positive when ZT crosses the task threshold. The desired
high-ZT class is therefore the minority positive class, and ordinary
below-threshold rows are the majority negative class. Balanced contexts retain
every available positive row and randomly sample the same number of negative
rows. Natural contexts are retained as controls. This is an exploratory model
ablation, separate from primary Experiment 3 OOF screening.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from tabpfn import TabPFNClassifier, TabPFNRegressor

from expe_2 import family_split
from expe_2_tabpfn_context import source_for_fold
from reproduce import ROOT, load_estm, tabpfn_slot_features

DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
CLASSIFIER_WEIGHTS = ROOT / "models" / "tabpfn-v3-classifier-v3_default.ckpt"
OUTPUT = ROOT / "results" / "expe_3_tabpfn_balanced"
TASKS = [
    ("ZT >= 1.5", 1.5, None, None),
    ("290 <= T <= 310, ZT >= 0.5", 0.5, 290.0, 310.0),
    ("300 <= T <= 600, ZT >= 0.8", 0.8, 300.0, 600.0),
    ("T >= 600, ZT >= 1.5", 1.5, 600.0, None),
]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--weights", type=Path, default=WEIGHTS,
                        help="Regressor checkpoint")
    result.add_argument("--classifier-weights", type=Path, default=CLASSIFIER_WEIGHTS,
                        help="Classifier checkpoint; for v3 use the dedicated classifier ckpt")
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--estm-limit", type=int, default=3564)
    result.add_argument("--source-limit", type=int, default=4000)
    result.add_argument("--max-zt", type=float, default=5.0)
    result.add_argument("--ensemble-size", type=int, default=4)
    result.add_argument("--quick", action="store_true")
    return result


def task_mask(frame: pd.DataFrame, temp_min: float | None, temp_max: float | None) -> np.ndarray:
    mask = np.ones(len(frame), dtype=bool)
    temperature = pd.to_numeric(frame["temperature"], errors="coerce").to_numpy(float)
    if temp_min is not None:
        mask &= temperature >= temp_min
    if temp_max is not None:
        mask &= temperature <= temp_max
    return mask


def choose_indices(labels: np.ndarray, limit: int, balanced: bool, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=int)
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if balanced:
        if len(positive) and len(negative):
            count = min(len(positive), len(negative), max(1, limit // 2))
            selected_positive = positive if len(positive) <= count else rng.choice(positive, count, replace=False)
            selected_negative = rng.choice(negative, count, replace=False)
            return np.sort(np.r_[selected_positive, selected_negative])
        count = min(limit, len(labels))
        return np.arange(len(labels)) if len(labels) <= limit else rng.choice(len(labels), count, replace=False)
    if len(labels) <= limit:
        return np.arange(len(labels))
    return np.sort(rng.choice(len(labels), limit, replace=False))


def build_context(estm_raw: pd.DataFrame, estm_zt: np.ndarray,
                  source_raw: pd.DataFrame | None, source_zt: np.ndarray | None,
                  threshold: float, balanced: bool, estm_limit: int, source_limit: int,
                  seed: int) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    estm_labels = (estm_zt >= threshold).astype(int)
    estm_indices = choose_indices(estm_labels, estm_limit, balanced, seed)
    raw_parts = [estm_raw.iloc[estm_indices].reset_index(drop=True)]
    label_parts = [estm_labels[estm_indices]]
    zt_parts = [estm_zt[estm_indices]]
    if source_raw is not None and source_zt is not None:
        source_labels = (source_zt >= threshold).astype(int)
        source_indices = choose_indices(source_labels, source_limit, balanced, seed + 10000)
        raw_parts.append(source_raw.iloc[source_indices].reset_index(drop=True))
        label_parts.append(source_labels[source_indices])
        zt_parts.append(source_zt[source_indices])
    return (
        pd.concat(raw_parts, ignore_index=True),
        np.concatenate(label_parts),
        np.concatenate(zt_parts),
    )


def metric(actual: np.ndarray, predicted: np.ndarray, score: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    score = np.asarray(score, dtype=float)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    has_both = 0 < actual.sum() < len(actual)
    return {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "pr_auc": average_precision_score(actual, score) if actual.any() else np.nan,
        "roc_auc": roc_auc_score(actual, score) if has_both else np.nan,
        "TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn),
    }


def fit_variants(args: argparse.Namespace, context_x: pd.DataFrame, labels: np.ndarray,
                 zt: np.ndarray, test_x: pd.DataFrame, threshold: float,
                 seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    classifier = TabPFNClassifier(
        model_path=str(args.classifier_weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
        ignore_pretraining_limits=True, random_state=seed,
        balance_probabilities=False, show_progress_bar=False,
    )
    classifier.fit(context_x, labels)
    classifier_label = np.asarray(classifier.predict(test_x), dtype=int)
    class_probabilities = np.asarray(classifier.predict_proba(test_x))
    if len(classifier.classes_) == 1:
        probability = np.full(len(test_x), float(classifier.classes_[0] == 1))
    else:
        positive_column = int(np.flatnonzero(classifier.classes_ == 1)[0])
        probability = class_probabilities[:, positive_column]

    regressor = TabPFNRegressor(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
        ignore_pretraining_limits=True, random_state=seed + 1,
        show_progress_bar=False,
    )
    regressor.fit(context_x, zt)
    regressor_score = np.asarray(regressor.predict(test_x), dtype=float).reshape(-1)
    regressor_label = (regressor_score >= threshold).astype(int)

    del classifier, regressor
    gc.collect()
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "classifier": (classifier_label, probability),
        "regressor-threshold": (regressor_label, regressor_score),
    }


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_estm(args.data)
    source = pd.read_csv(args.source, low_memory=False).fillna({"doi": ""})
    source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    estm_raw = tabpfn_slot_features(estm)
    source_raw = tabpfn_slot_features(source)
    estm_zt = estm["ZT"].to_numpy(float)
    source_zt = source["ZT"].to_numpy(float)
    splits = list(family_split(estm, args.folds, args.seed))
    fold_rows, pooled_source, context_audit = [], [], []

    for fold, (train, test) in enumerate(splits):
        keep_source = source_for_fold(source, estm, test, True)
        fold_source = source.iloc[np.flatnonzero(keep_source)]
        fold_source_raw = source_raw.iloc[np.flatnonzero(keep_source)].reset_index(drop=True)
        fold_source_zt = source_zt[keep_source]
        for task_index, (task_name, threshold, temp_min, temp_max) in enumerate(TASKS):
            train_task = train[task_mask(estm.iloc[train], temp_min, temp_max)]
            source_task_mask = task_mask(fold_source, temp_min, temp_max)
            test_task = test[task_mask(estm.iloc[test], temp_min, temp_max)]
            if not len(test_task):
                continue
            truth = (estm_zt[test_task] >= threshold).astype(int)
            for use_source, source_name in ((False, "ESTM only"), (True, "ESTM+Starry")):
                for balanced, balance_name in ((False, "natural"), (True, "balanced-1:1")):
                    context_x, context_label, context_zt = build_context(
                        estm_raw.iloc[train_task].reset_index(drop=True), estm_zt[train_task],
                        fold_source_raw.iloc[np.flatnonzero(source_task_mask)].reset_index(drop=True) if use_source else None,
                        fold_source_zt[source_task_mask] if use_source else None,
                        threshold, balanced, args.estm_limit, args.source_limit,
                        args.seed + fold * 100 + task_index * 10 + use_source * 2 + balanced,
                    )
                    context_audit.append({
                        "task": task_name, "fold": fold, "source_setting": source_name,
                        "balance_setting": balance_name, "negative_rows": int((context_label == 0).sum()),
                        "positive_rows": int((context_label == 1).sum()), "total_rows": len(context_label),
                    })
                    variants = fit_variants(
                        args, context_x, context_label, context_zt,
                        estm_raw.iloc[test_task].reset_index(drop=True), threshold,
                        args.seed + fold * 1000 + task_index * 100 + use_source * 10 + balanced * 2,
                    )
                    for model_type, (predicted, score) in variants.items():
                        result = metric(truth, predicted, score)
                        method = f"TabPFN 10-slot {model_type} | {source_name} | {balance_name}"
                        fold_rows.append({
                            "task": task_name, "method": method, "fold": fold,
                            "n_test": len(test_task), "positive_test": int(truth.sum()), **result,
                        })
                        pooled_source.extend({
                            "task": task_name, "method": method, "fold": fold,
                            "row_id": int(row_id), "actual_ZT": float(estm_zt[row_id]),
                            "actual_label": int(actual), "predicted_label": int(pred), "score": float(sc),
                        } for row_id, actual, pred, sc in zip(test_task, truth, predicted, score))
                    print(f"Fold {fold} | {task_name} | {source_name} | {balance_name} complete", flush=True)

    fold_frame = pd.DataFrame(fold_rows)
    oof = pd.DataFrame(pooled_source)
    fold_frame.to_csv(args.output / "fold_metrics.csv", index=False)
    oof.to_csv(args.output / "oof_predictions.csv", index=False)
    pd.DataFrame(context_audit).to_csv(args.output / "context_balance_audit.csv", index=False)

    pooled = []
    for (task, method), subset in oof.groupby(["task", "method"], sort=False):
        pooled.append({
            "task": task, "method": method,
            **metric(subset["actual_label"].to_numpy(), subset["predicted_label"].to_numpy(), subset["score"].to_numpy()),
        })
    pooled_frame = pd.DataFrame(pooled)
    pooled_frame.to_csv(args.output / "pooled_metrics.csv", index=False)
    summary = fold_frame.groupby(["task", "method"], sort=False).agg(
        folds=("fold", "size"), precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        f1_mean=("f1", "mean"), f1_std=("f1", lambda values: values.std(ddof=0)),
        pr_auc_mean=("pr_auc", "mean"), roc_auc_mean=("roc_auc", "mean"),
    ).reset_index()
    summary.to_csv(args.output / "fold_summary.csv", index=False)
    (args.output / "config.json").write_text(json.dumps({
        "experiment": "Expe_3 raw TabPFN class-balance ablation",
        "scope": "exploratory; primary Experiment 3 remains regression OOF thresholding",
        "protocol": "strict material-system holdout and strict Starry overlap exclusion",
        "class_definition": "positive=1 when ZT meets the task threshold; negative=0 otherwise",
        "balanced_rule": "retain all available positive high-ZT rows and randomly sample equal negative rows, capped by context limits",
        "natural_rule": "random sample preserving natural observed proportions",
        "models": ["TabPFNClassifier", "TabPFNRegressor thresholded at task ZT"],
        "regressor_checkpoint": str(args.weights.resolve()),
        "classifier_checkpoint": str(args.classifier_weights.resolve()),
        "estm_limit": args.estm_limit, "source_limit": args.source_limit,
        "tabpfn_input_schema": {"representation": "10-slot", "element": "string", "amount": "float", "temperature": "float"},
        "seed": args.seed,
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
