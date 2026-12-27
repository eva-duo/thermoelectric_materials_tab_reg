#!/usr/bin/env python3
"""Paper-compatible TabICLv2 Starry 70/30 fine-tuning with ESTM ICL."""
from __future__ import annotations

import argparse
import gc
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from tabicl import FinetunedTabICLRegressor

from reproduce import load_estm, tabpfn_slot_features
from expe_2_starry_paper import paper_folds

ROOT = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=ROOT / "dataset/estm.xlsx")
    result.add_argument("--starry", type=Path,
                        default=ROOT / "results/expe_2_starry_prepared/starry_zt_clean.csv")
    result.add_argument("--weights", type=Path,
                        default=ROOT / "models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt")
    result.add_argument("--output", type=Path,
                        default=ROOT / "results/tabicl_strict_finetune_extrapolation")
    result.add_argument("--validation-ratio", type=float, default=0.3)
    result.add_argument("--source-limit", type=int, default=0,
                        help="0 uses every Starry row retained after strict fold filtering")
    result.add_argument("--epochs", type=int, default=30)
    result.add_argument("--patience", type=int, default=8)
    result.add_argument("--learning-rate", type=float, default=1e-5)
    result.add_argument("--max-data-size", type=int, default=10000)
    result.add_argument("--n-estimators", type=int, default=1,
                        help="Members used during fine-tuning and validation")
    result.add_argument("--inference-estimators", type=int, default=8)
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda")
    return result


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse,
            "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}


def tabicl_slot_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = tabpfn_slot_features(frame)
    for column in result.filter(regex="^element_").columns:
        values = result[column]
        result[column] = values.astype("string").astype(object).where(values.notna(), np.nan)
    return result


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_estm(args.estm)
    source = pd.read_csv(args.starry, low_memory=False)
    estm_x = tabicl_slot_frame(estm)
    source_x = tabicl_slot_frame(source)
    estm_y = estm["ZT"].to_numpy(float)
    source_y = source["ZT"].to_numpy(float)
    splits = list(paper_folds(estm, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]

    metadata = {
        "task": "Paper-compatible Starry 70/30 TabICL fine-tuning followed by ESTM ICL extrapolation",
        "representation": "10-slot: element/amount pairs, n_elements, temperature; NaN missing elements",
        "starry_filter": "none; family/composition/DOI overlap intentionally allowed",
        "source_rows": len(source),
        "validation_ratio": args.validation_ratio,
        "epochs_max": args.epochs,
        "early_stopping": True,
        "patience": args.patience,
        "eval_metric": "mse",
        "learning_rate": args.learning_rate,
        "n_estimators": args.n_estimators,
        "inference_estimators": args.inference_estimators,
        "max_data_size": args.max_data_size,
        "folds": args.folds,
        "seed": args.seed,
        "inference_context": "ESTM training fold only; fine-tuned Starry rows are not in ICL context",
        "source_overlap": "Allowed to match paper-compatible XGBd protocol",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    source_indices = np.arange(len(source))
    if args.source_limit > 0:
        source_indices = np.random.default_rng(args.seed).choice(
            len(source), min(args.source_limit, len(source)), replace=False
        )
    source_train_indices, source_eval_indices = train_test_split(
        source_indices, test_size=args.validation_ratio,
        random_state=args.seed, shuffle=True,
    )
    pd.DataFrame([{
        "source_total": len(source), "source_used": len(source_indices),
        "source_train": len(source_train_indices), "source_eval": len(source_eval_indices),
        "overlap_filter": "none",
    }]).to_csv(args.output / "source_audit.csv", index=False)

    model = FinetunedTabICLRegressor(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_split_ratio=None,
        early_stopping=True,
        patience=args.patience,
        eval_metric="mse",
        max_data_size=args.max_data_size,
        n_estimators_finetune=args.n_estimators,
        n_estimators_validation=args.n_estimators,
        n_estimators_inference=args.inference_estimators,
        model_path=str(args.weights.resolve()), allow_auto_download=False,
        device=args.device, random_state=args.seed,
        verbose=True, save_interval=1,
    )
    print(f"Fine-tuning on {len(source_train_indices)} Starry train / "
          f"{len(source_eval_indices)} eval rows with overlap allowed", flush=True)
    start = time.perf_counter()
    model.fit(
        source_x.iloc[source_train_indices].reset_index(drop=True), source_y[source_train_indices],
        X_val=source_x.iloc[source_eval_indices].reset_index(drop=True), y_val=source_y[source_eval_indices],
        output_dir=args.output / "checkpoints",
    )
    finetune_seconds = time.perf_counter() - start
    encoded_estm = np.asarray(model._X_encoder_.transform(estm_x), dtype=np.float64)

    fold_rows, prediction_rows = [], []
    for fold, (train, test) in enumerate(splits):
        inference = deepcopy(model._final_estimator_)
        inference.fit(encoded_estm[train], estm_y[train])
        predicted = np.asarray(inference.predict(encoded_estm[test]), dtype=float).reshape(-1)
        values = score(estm_y[test], predicted)
        fold_rows.append({
            "fold": fold, "starry_train": len(source_train_indices),
            "starry_eval": len(source_eval_indices), "n_context": len(train),
            "n_test": len(test), "finetune_seconds": finetune_seconds, **values,
        })
        prediction_rows.extend({
            "fold": fold, "row_id": int(index), "formula": estm.iloc[index]["formula"],
            "system": estm.iloc[index]["system"], "actual_ZT": float(actual),
            "predicted_ZT": float(value),
        } for index, actual, value in zip(test, estm_y[test], predicted))
        pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"Fold {fold}: R2={values['R2']:.6f} RMSE={values['RMSE']:.6f} "
              f"MAE={values['MAE']:.6f} finetune={finetune_seconds:.1f}s", flush=True)
        del inference
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(fold_rows).agg({
        metric: ["mean", lambda values: values.std(ddof=0)]
        for metric in ("R2", "MSE", "RMSE", "MAE")
    })
    summary.to_csv(args.output / "comparison.csv")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
