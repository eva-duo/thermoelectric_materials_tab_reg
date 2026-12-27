#!/usr/bin/env python3
"""Fine-tune TabPFN on Starry and evaluate with ESTM fold contexts."""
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
from tabpfn.constants import ModelVersion
from tabpfn.finetuning import FinetunedTabPFNRegressor

from compare_tabpfn_xgboost_101d import family_splits, load_frame
from reproduce import tabpfn_categorical_indices, tabpfn_slot_features

ROOT = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path,
                        default=ROOT / "dataset/pre_encoding/estm_pre_encoding.csv")
    result.add_argument("--source", type=Path,
                        default=ROOT / "dataset/pre_encoding/starry_pre_encoding.csv")
    result.add_argument("--weights", type=Path,
                        default=ROOT / "models/tabpfn-v3-regressor-v3_default.ckpt")
    result.add_argument("--output", type=Path,
                        default=ROOT / "results/tabpfn_starry_finetuned")
    result.add_argument("--source-limit", type=int, default=6000)
    result.add_argument("--validation-ratio", type=float, default=0.2)
    result.add_argument("--source-max-zt", type=float, default=2.0)
    result.add_argument("--epochs", type=int, default=10)
    result.add_argument("--estm-finetune-epochs", type=int, default=0)
    result.add_argument("--context-size", type=int, default=4000)
    result.add_argument("--learning-rate", type=float, default=1e-5)
    result.add_argument("--estm-learning-rate", type=float, default=1e-6)
    result.add_argument("--n-estimators", type=int, default=1)
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda")
    return result


def metric_row(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {
        "R2": r2_score(actual, predicted),
        "MSE": mse,
        "RMSE": mse**0.5,
        "MAE": mean_absolute_error(actual, predicted),
    }


def main() -> None:
    args = parser().parse_args()
    if args.source_limit < 100 or not 0 < args.validation_ratio < 1:
        raise ValueError("source-limit must be >=100 and validation-ratio must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)

    estm = load_frame(args.estm)
    source = load_frame(args.source)
    source = source.loc[source["ZT"] <= args.source_max_zt].reset_index(drop=True)
    estm_x = tabpfn_slot_features(estm)
    source_x = tabpfn_slot_features(source)
    estm_y = estm["ZT"].to_numpy(float)
    source_y = source["ZT"].to_numpy(float)
    source_limit = min(args.source_limit, len(source))
    selected = np.random.default_rng(args.seed).choice(len(source), source_limit, replace=False)
    selected_x = source_x.iloc[selected].reset_index(drop=True)
    selected_y = source_y[selected]
    split = int(source_limit * (1.0 - args.validation_ratio))
    train_x, val_x = selected_x.iloc[:split], selected_x.iloc[split:]
    train_y, val_y = selected_y[:split], selected_y[split:]

    categorical = tabpfn_categorical_indices(estm_x)
    finetuner = FinetunedTabPFNRegressor(
        device=args.device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_split_ratio=None,
        n_finetune_ctx_plus_query_samples=args.context_size,
        n_estimators_finetune=args.n_estimators,
        n_estimators_validation=args.n_estimators,
        n_estimators_final_inference=args.n_estimators,
        random_state=args.seed,
        use_fixed_preprocessing_seed=True,
        use_activation_checkpointing=True,
        save_checkpoint_interval=1,
        model_version=ModelVersion.V3,
        extra_regressor_kwargs={
            "model_path": str(args.weights.resolve()),
            "categorical_features_indices": categorical,
            "ignore_pretraining_limits": True,
        },
    )

    metadata = {
        "data": str(args.estm.resolve()),
        "source": str(args.source.resolve()),
        "weights": str(args.weights.resolve()),
        "representation": "10-slot",
        "pretraining_source": "Starry random sample used for weight fine-tuning",
        "inference_context": "ESTM training fold only",
        "source_rows_after_max_zt": len(source),
        "source_max_zt": args.source_max_zt,
        "source_limit": source_limit,
        "source_finetune_train": len(train_x),
        "source_finetune_validation": len(val_x),
        "validation_ratio": args.validation_ratio,
        "epochs": args.epochs,
        "context_size": args.context_size,
        "learning_rate": args.learning_rate,
        "estm_finetune_epochs": args.estm_finetune_epochs,
        "estm_learning_rate": args.estm_learning_rate,
        "n_estimators": args.n_estimators,
        "folds": args.folds,
        "seed": args.seed,
        "leakage_control": "No ESTM test rows are used for fine-tuning or inference context",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Fine-tuning on {len(train_x)} Starry rows, validating on {len(val_x)} rows", flush=True)
    start = time.perf_counter()
    finetuner.fit(train_x, train_y, X_val=val_x, y_val=val_y,
                  output_dir=args.output / "checkpoints")
    print(f"Fine-tuning finished in {time.perf_counter() - start:.1f}s", flush=True)

    rows: list[dict] = []
    predictions: list[dict] = []
    splits = list(family_splits(estm, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]
    checkpoints = list((args.output / "checkpoints").glob("*.pth"))
    best_checkpoint = None
    if checkpoints:
        loaded = [(float(torch.load(path, map_location="cpu", weights_only=False)["mse"]), path)
                  for path in checkpoints]
        best_checkpoint = min(loaded, key=lambda item: item[0])[1]
    for fold, (train, test) in enumerate(splits):
        if args.estm_finetune_epochs > 0:
            if best_checkpoint is None:
                raise RuntimeError("No Starry checkpoint available for ESTM fine-tuning")
            estm_finetuner = FinetunedTabPFNRegressor(
                device=args.device,
                epochs=args.estm_finetune_epochs,
                learning_rate=args.estm_learning_rate,
                validation_split_ratio=0.1,
                n_finetune_ctx_plus_query_samples=min(args.context_size, len(train)),
                n_estimators_finetune=args.n_estimators,
                n_estimators_validation=args.n_estimators,
                n_estimators_final_inference=args.n_estimators,
                random_state=args.seed + fold,
                use_fixed_preprocessing_seed=True,
                use_activation_checkpointing=True,
                save_checkpoint_interval=1,
                model_version=ModelVersion.V3,
                extra_regressor_kwargs={
                    "model_path": str(best_checkpoint.resolve()),
                    "categorical_features_indices": categorical,
                    "ignore_pretraining_limits": True,
                },
            )
            estm_finetuner.fit(
                estm_x.iloc[train].reset_index(drop=True), estm_y[train],
                output_dir=args.output / f"estm_fold_{fold}_checkpoints",
            )
            predicted = np.asarray(estm_finetuner.predict(
                estm_x.iloc[test].reset_index(drop=True)
            ), dtype=float).reshape(-1)
            del estm_finetuner
        else:
            inference_model = deepcopy(finetuner.finetuned_inference_regressor_)
            inference_model.fit(estm_x.iloc[train].reset_index(drop=True), estm_y[train])
            predicted = np.asarray(inference_model.predict(
                estm_x.iloc[test].reset_index(drop=True)
            ), dtype=float).reshape(-1)
            del inference_model
        scores = metric_row(estm_y[test], predicted)
        rows.append({"fold": fold, "n_context": len(train), "n_test": len(test), **scores})
        predictions.extend({
            "fold": fold,
            "row_id": int(index),
            "formula": estm.iloc[index]["formula"],
            "actual_ZT": float(actual),
            "predicted_ZT": float(value),
        } for index, actual, value in zip(test, estm_y[test], predicted))
        pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"fold={fold} R2={scores['R2']:.6f} RMSE={scores['RMSE']:.6f} "
              f"MAE={scores['MAE']:.6f}", flush=True)
        gc.collect()
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary = pd.DataFrame(rows).agg({
        "R2": ["mean", lambda values: values.std(ddof=0)],
        "MSE": ["mean", lambda values: values.std(ddof=0)],
        "RMSE": ["mean", lambda values: values.std(ddof=0)],
        "MAE": ["mean", lambda values: values.std(ddof=0)],
    })
    summary.to_csv(args.output / "comparison.csv")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
