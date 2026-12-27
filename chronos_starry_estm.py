#!/usr/bin/env python3
"""Chronos-3 covariate forecasting adaptation for ESTM material-family holdout."""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chronos import Chronos3Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from compare_tabpfn_xgboost_101d import family_splits, load_frame
from reproduce import ELEMENT_INDEX, sparse_features, tabpfn_slot_features

ROOT = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path,
                        default=ROOT / "dataset/pre_encoding/estm_pre_encoding.csv")
    result.add_argument("--source", type=Path,
                        default=ROOT / "dataset/pre_encoding/starry_pre_encoding.csv")
    result.add_argument("--model", type=Path, default=ROOT / "models/chronos-3-base")
    result.add_argument("--output", type=Path, default=ROOT / "results/chronos_starry_estm")
    result.add_argument("--source-limit", type=int, default=4000)
    result.add_argument("--max-test-chunk", type=int, default=512)
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda")
    return result


def numeric_slots(frame: pd.DataFrame) -> pd.DataFrame:
    slots = tabpfn_slot_features(frame)
    result = pd.DataFrame({"n_elements": slots["n_elements"].astype(float)})
    for number in range(1, 11):
        result[f"element_{number}"] = slots[f"element_{number}"].map(
            lambda value: ELEMENT_INDEX.get(str(value), 0)
        ).astype(float)
        result[f"amount_{number}"] = slots[f"amount_{number}"].astype(float)
    result["temperature"] = slots["temperature"].astype(float)
    return result


def nearest_source_indices(train_x: np.ndarray, source_x: np.ndarray,
                          test_x: np.ndarray, limit: int) -> np.ndarray:
    scaler = StandardScaler().fit(train_x)
    neighbors = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean", n_jobs=-1)
    neighbors.fit(scaler.transform(test_x))
    distances = neighbors.kneighbors(scaler.transform(source_x), return_distance=True)[0].reshape(-1)
    return np.argpartition(distances, min(limit, len(source_x)) - 1)[:limit]


def chunks(indices: np.ndarray, size: int):
    for start in range(0, len(indices), size):
        yield indices[start:start + size]


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse,
            "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_frame(args.estm)
    source = load_frame(args.source)
    estm_x = sparse_features(estm)
    source_x = sparse_features(source)
    estm_covariates = numeric_slots(estm)
    source_covariates = numeric_slots(source)
    estm_y = estm["ZT"].to_numpy(float)
    source_y = source["ZT"].to_numpy(float)

    pipeline = Chronos3Pipeline.from_pretrained(str(args.model.resolve()), device_map=args.device)
    splits = list(family_splits(estm, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]
    metadata = {
        "task": "Chronos-3 covariate-forecasting adaptation for material-family holdout",
        "estm": str(args.estm.resolve()),
        "source": str(args.source.resolve()),
        "model": str(args.model.resolve()),
        "source_filter": "none",
        "source_rows": len(source),
        "source_limit": args.source_limit,
        "source_selection": "nearest Starry rows to ESTM test inputs in standardized 101-D space; no test target used",
        "context": "selected Starry ZT rows plus ESTM training-fold ZT rows",
        "covariates": [*estm_covariates.columns],
        "target": "ZT",
        "adaptation_warning": "Chronos is forecasting-oriented; training rows are represented as a synthetic ordered history and test rows as future covariates",
        "max_test_chunk": args.max_test_chunk,
        "folds": args.folds,
        "seed": args.seed,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows: list[dict] = []
    predictions: list[dict] = []
    for fold, (train, test) in enumerate(splits):
        limit = min(args.source_limit, len(source))
        selected = nearest_source_indices(estm_x[train], source_x, estm_x[test], limit)
        history_cov = pd.concat((source_covariates.iloc[selected], estm_covariates.iloc[train]),
                                ignore_index=True)
        history_y = np.concatenate((source_y[selected], estm_y[train]))
        order = np.arange(len(history_cov))
        fold_predictions = np.empty(len(test), dtype=float)
        start_time = time.perf_counter()
        for chunk_number, test_chunk in enumerate(chunks(test, args.max_test_chunk)):
            item_id = f"fold_{fold}_chunk_{chunk_number}"
            history = history_cov.copy()
            history.insert(0, "item_id", item_id)
            history.insert(1, "timestamp", pd.date_range("2000-01-01", periods=len(history), freq="h"))
            history["target"] = history_y
            future = estm_covariates.iloc[test_chunk].reset_index(drop=True).copy()
            future.insert(0, "item_id", item_id)
            future.insert(1, "timestamp", pd.date_range(
                history["timestamp"].iloc[-1] + pd.Timedelta(hours=1), periods=len(future), freq="h"
            ))
            forecast = pipeline.predict_df(
                history, future_df=future, prediction_length=len(future),
                id_column="item_id", timestamp_column="timestamp", target="target",
                quantile_levels=[0.5], batch_size=1, context_length=min(len(history), 32768),
                cross_learning=False,
            )
            values = forecast["0.5"].to_numpy(float)
            positions = np.searchsorted(test, test_chunk)
            fold_predictions[positions] = values
        elapsed = time.perf_counter() - start_time
        scores = metrics(estm_y[test], fold_predictions)
        rows.append({"fold": fold, "n_source": limit, "n_estm_context": len(train),
                     "n_context": len(history_cov), "n_test": len(test),
                     "seconds": elapsed, **scores})
        predictions.extend({"fold": fold, "row_id": int(index),
                            "formula": estm.iloc[index]["formula"],
                            "actual_ZT": float(actual), "predicted_ZT": float(predicted)}
                           for index, actual, predicted in zip(test, estm_y[test], fold_predictions))
        pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"fold={fold} R2={scores['R2']:.6f} RMSE={scores['RMSE']:.6f} "
              f"MAE={scores['MAE']:.6f} seconds={elapsed:.1f}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()

    summary = pd.DataFrame(rows).agg({metric: ["mean", lambda values: values.std(ddof=0)]
                                      for metric in ("R2", "MSE", "RMSE", "MAE")})
    summary.to_csv(args.output / "comparison.csv")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
