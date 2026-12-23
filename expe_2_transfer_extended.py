#!/usr/bin/env python3
"""Experiment 2 extended conventional transfer-learning baselines.

Runs missing FCNNf, FCNNd, Random Forest, LightGBM, and CatBoost variants on
the same original-compatible and strict material-system folds as existing
Experiment 2 outputs.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from expe_2 import family_split
from expe_2_starry_paper import paper_folds
from expe_2_tabpfn_context import source_for_fold
from reproduce import ROOT, load_estm, sparse_features

DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
OUTPUT = ROOT / "results" / "expe_2_transfer_extended"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--protocol", choices=("all", "strict", "original-compatible"), default="all")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--trees", type=int, default=700)
    result.add_argument("--threads", type=int, default=8)
    result.add_argument("--max-zt", type=float, default=5.0)
    result.add_argument("--quick", action="store_true")
    return result


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    high = actual >= 1.5
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
        "high_ZT_n": int(high.sum()),
        "high_ZT_MAE": mean_absolute_error(actual[high], predicted[high]) if high.any() else np.nan,
        "high_ZT_RMSE": mean_squared_error(actual[high], predicted[high]) ** 0.5 if high.any() else np.nan,
    }


def fit_without_transfer(name: str, args: argparse.Namespace, train_x: np.ndarray, train_y: np.ndarray,
                         test_x: np.ndarray, seed: int) -> np.ndarray:
    estimators = 50 if args.quick else args.trees
    if name == "Random Forest":
        model = RandomForestRegressor(n_estimators=100 if args.quick else 400, n_jobs=-1, random_state=seed)
    elif name == "LightGBM":
        model = LGBMRegressor(n_estimators=estimators, learning_rate=0.1, random_state=seed,
                              n_jobs=-1, verbosity=-1)
    elif name == "CatBoost":
        model = CatBoostRegressor(iterations=estimators, depth=7, learning_rate=0.1,
                                  random_seed=seed, verbose=False, thread_count=args.threads)
    else:
        raise ValueError(name)
    model.fit(train_x, train_y)
    prediction = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
    del model
    gc.collect()
    return prediction


def fit_fcnn_pretrain_finetune(source_x: np.ndarray, source_y: np.ndarray,
                                train_x: np.ndarray, train_y: np.ndarray,
                                test_x: np.ndarray, seed: int, quick: bool) -> np.ndarray:
    scaler = StandardScaler().fit(np.vstack((source_x, train_x)))
    model = MLPRegressor(
        hidden_layer_sizes=(32, 16) if quick else (128, 64),
        max_iter=25 if quick else 300,
        early_stopping=True,
        warm_start=True,
        random_state=seed,
    )
    model.fit(scaler.transform(source_x), source_y)
    model.fit(scaler.transform(train_x), train_y)
    prediction = np.asarray(model.predict(scaler.transform(test_x)), dtype=float).reshape(-1)
    del model
    gc.collect()
    return prediction


def fit_fcnn_merged(source_x: np.ndarray, source_y: np.ndarray,
                    train_x: np.ndarray, train_y: np.ndarray,
                    test_x: np.ndarray, seed: int, quick: bool) -> np.ndarray:
    merged_x = np.vstack((train_x, source_x))
    merged_y = np.r_[train_y, source_y]
    scaler = StandardScaler().fit(merged_x)
    model = MLPRegressor(
        hidden_layer_sizes=(32, 16) if quick else (128, 64),
        max_iter=25 if quick else 300,
        early_stopping=True,
        random_state=seed,
    )
    model.fit(scaler.transform(merged_x), merged_y)
    prediction = np.asarray(model.predict(scaler.transform(test_x)), dtype=float).reshape(-1)
    del model
    gc.collect()
    return prediction


def run_protocol(args: argparse.Namespace, protocol: str, frame: pd.DataFrame,
                 source: pd.DataFrame) -> None:
    output = args.output / protocol
    output.mkdir(parents=True, exist_ok=True)
    x = sparse_features(frame).astype(np.float32)
    y = frame["ZT"].to_numpy(float)
    groups = frame["system"].astype(str).to_numpy()
    sx = sparse_features(source).astype(np.float32)
    sy = source["ZT"].to_numpy(float)
    splits = list(paper_folds(frame, args.folds, args.seed) if protocol == "original-compatible"
                  else family_split(frame, args.folds, args.seed))
    rows, predictions, audits = [], [], []

    for fold, (train, test) in enumerate(splits):
        keep = source_for_fold(source, frame, test, protocol == "strict")
        fold_sx, fold_sy = sx[keep], sy[keep]
        audits.append({
            "protocol": protocol, "fold": fold, "source_total": len(source),
            "source_used": int(keep.sum()), "estm_train": len(train), "estm_test": len(test),
        })
        for method in ("Random Forest", "LightGBM", "CatBoost"):
            start = time.perf_counter()
            predicted = fit_without_transfer(method, args, x[train], y[train], x[test], args.seed + fold)
            elapsed = time.perf_counter() - start
            metric = metrics(y[test], predicted)
            rows.append({"protocol": protocol, "method": method, "fold": fold, "setting": "without transfer",
                         "n_source": 0, "seconds": elapsed, **metric})
            predictions.extend({
                "protocol": protocol, "method": method, "fold": fold, "row_id": int(row_id),
                "family": groups[row_id], "actual_ZT": float(y[row_id]), "predicted_ZT": float(value),
            } for row_id, value in zip(test, predicted))
            print(f"{protocol} | fold {fold} | {method}: R2={metric['R2']:.5f}, {elapsed:.1f}s", flush=True)

        for method, predictor in (
            ("FCNNf Starry pretrain + ESTM finetune", fit_fcnn_pretrain_finetune),
            ("FCNNd Starry + ESTM merged", fit_fcnn_merged),
        ):
            start = time.perf_counter()
            predicted = predictor(fold_sx, fold_sy, x[train], y[train], x[test], args.seed + fold, args.quick)
            elapsed = time.perf_counter() - start
            metric = metrics(y[test], predicted)
            rows.append({"protocol": protocol, "method": method, "fold": fold, "setting": "with transfer",
                         "n_source": len(fold_sx), "seconds": elapsed, **metric})
            predictions.extend({
                "protocol": protocol, "method": method, "fold": fold, "row_id": int(row_id),
                "family": groups[row_id], "actual_ZT": float(y[row_id]), "predicted_ZT": float(value),
            } for row_id, value in zip(test, predicted))
            print(f"{protocol} | fold {fold} | {method}: R2={metric['R2']:.5f}, {elapsed:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(output / "fold_metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(output / "oof_predictions.csv", index=False)

    scores = pd.DataFrame(rows)
    summary = scores.groupby(["method", "setting"], sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"), R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", lambda values: values.std(ddof=0)),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda values: values.std(ddof=0)),
        high_ZT_MAE_mean=("high_ZT_MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(audits).to_csv(output / "source_overlap.csv", index=False)
    (output / "config.json").write_text(json.dumps({
        "experiment": "Expe_2 extended transfer baselines", "protocol": protocol,
        "source_rows": len(source), "max_zt": args.max_zt,
        "models": sorted(scores["method"].unique().tolist()),
        "folds": args.folds, "seed": args.seed, "quick": args.quick,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def run(args: argparse.Namespace) -> None:
    frame = load_estm(args.data)
    source = pd.read_csv(args.source, low_memory=False).fillna({"doi": ""})
    if args.max_zt > 0:
        source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    if args.quick:
        source = source.sample(n=min(len(source), 5000), random_state=args.seed).reset_index(drop=True)
    protocols = ["strict", "original-compatible"] if args.protocol == "all" else [args.protocol]
    for protocol in protocols:
        run_protocol(args, protocol, frame, source)


if __name__ == "__main__":
    run(parser().parse_args())
