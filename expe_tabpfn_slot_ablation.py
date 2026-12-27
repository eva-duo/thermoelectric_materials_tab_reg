#!/usr/bin/env python3
"""Focused TabPFN representation ablation: 10-slot vs 6-slot vs fractions.

All variants use v3, identical folds, raw categorical element slots, and
explicit categorical feature indices. Experiment 2 uses strict source
exclusion and random source contexts to isolate representation quality from
retrieval quality.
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
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from tabpfn import TabPFNRegressor

from expe_2 import family_split
from expe_2_tabpfn_context import random_indices, source_for_fold
from reproduce import ROOT, load_estm, tabpfn_categorical_indices, tabpfn_slot_features

DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
OUTPUT = ROOT / "results" / "tabpfn_slot_ablation"

REPRESENTATIONS = {
    "10-slot": (10, False),
    "6-slot": (6, False),
    "6-slot-fraction": (6, True),
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--weights", type=Path, default=WEIGHTS)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--ensemble-size", type=int, default=4)
    result.add_argument("--source-limit", type=int, default=4000)
    result.add_argument("--estm-limit", type=int, default=3564)
    result.add_argument("--max-zt", type=float, default=5.0)
    result.add_argument("--quick", action="store_true")
    return result


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    high = actual >= 1.5
    return {
        "R2": r2_score(actual, predicted),
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "prediction_std": float(np.std(predicted)),
        "prediction_bias": float(np.mean(predicted - actual)),
        "high_ZT_MAE": mean_absolute_error(actual[high], predicted[high]) if high.any() else np.nan,
    }


def fit_predict(args: argparse.Namespace, train_x: pd.DataFrame, train_y: np.ndarray,
                test_x: pd.DataFrame, seed: int) -> np.ndarray:
    model = TabPFNRegressor(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
        ignore_pretraining_limits=True, random_state=seed,
        categorical_features_indices=tabpfn_categorical_indices(train_x),
        show_progress_bar=False,
    )
    model.fit(train_x, train_y)
    predicted = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
    del model
    gc.collect()
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return predicted


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_estm(args.data)
    y = estm["ZT"].to_numpy(float)
    source = pd.read_csv(args.source, low_memory=False).fillna({"doi": ""})
    if args.max_zt > 0:
        source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    source_y = source["ZT"].to_numpy(float)

    rows, predictions = [], []
    for representation, (slots, include_fraction) in REPRESENTATIONS.items():
        # Starry 7-10 element rows cannot enter the 6-slot representation.
        eligible_source = source["formula"].map(lambda value: len(__import__("reproduce").formula_ratios(str(value))) <= slots).to_numpy()
        filtered_source = source.iloc[np.flatnonzero(eligible_source)].reset_index(drop=True)
        filtered_source_y = source_y[eligible_source]
        estm_x = tabpfn_slot_features(estm, include_fraction=include_fraction, max_elements=slots)
        source_x = tabpfn_slot_features(filtered_source, include_fraction=include_fraction, max_elements=slots)

        interpolation_folds = list(KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(estm_x))
        extrapolation_folds = list(family_split(estm, args.folds, args.seed))
        for experiment, folds in (("interpolation", interpolation_folds), ("strict-extrapolation", extrapolation_folds)):
            for fold, (train, test) in enumerate(folds):
                train_x = estm_x.iloc[train].reset_index(drop=True)
                train_y = y[train]
                if experiment == "strict-extrapolation":
                    keep = source_for_fold(filtered_source, estm, test, True)
                    source_pool = source_x.iloc[np.flatnonzero(keep)].reset_index(drop=True)
                    source_pool_y = filtered_source_y[keep]
                    source_limit = 100 if args.quick else min(args.source_limit, len(source_pool))
                    selected = random_indices(len(source_pool), source_limit, args.seed + fold + slots)
                    train_x = pd.concat((train_x, source_pool.iloc[selected]), ignore_index=True)
                    train_y = np.r_[train_y, source_pool_y[selected]]
                test_x = estm_x.iloc[test].reset_index(drop=True)
                start = time.perf_counter()
                predicted = fit_predict(args, train_x, train_y, test_x, args.seed + fold + slots + (experiment == "strict-extrapolation"))
                result = metrics(y[test], predicted)
                rows.append({
                    "representation": representation, "experiment": experiment, "fold": fold,
                    "categorical_indices": json.dumps(tabpfn_categorical_indices(train_x)),
                    "n_features": train_x.shape[1], "n_context": len(train_x), "seconds": time.perf_counter() - start,
                    **result,
                })
                predictions.extend({
                    "representation": representation, "experiment": experiment, "fold": fold,
                    "row_id": int(row_id), "actual_ZT": float(y[row_id]), "predicted_ZT": float(value),
                } for row_id, value in zip(test, predicted))
                print(f"{representation} | {experiment} | fold {fold}: R2={result['R2']:.5f}, MAE={result['MAE']:.5f}", flush=True)
                pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
                pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)

    scores = pd.DataFrame(rows)
    summary = scores.groupby(["representation", "experiment"], sort=False, as_index=False).agg(
        folds=("fold", "size"), n_features=("n_features", "first"),
        R2_mean=("R2", "mean"), R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", lambda values: values.std(ddof=0)),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda values: values.std(ddof=0)),
        prediction_std_mean=("prediction_std", "mean"), prediction_bias_mean=("prediction_bias", "mean"),
        high_ZT_MAE_mean=("high_ZT_MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    (args.output / "config.json").write_text(json.dumps({
        "checkpoint": str(args.weights.resolve()),
        "representations": REPRESENTATIONS,
        "categorical_handling": "explicit categorical_features_indices for every element_i column",
        "strict_extrapolation_source": "random selection from strict overlap-filtered Starry pool",
        "source_limit": args.source_limit,
        "quick": args.quick,
        "seed": args.seed,
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
