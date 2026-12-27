#!/usr/bin/env python3
"""Compare Starry-finetuned TabPFN and TabICLv2 with ESTM ICL contexts."""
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
from tabpfn.constants import ModelVersion
from tabpfn.finetuning import FinetunedTabPFNRegressor

from compare_tabpfn_xgboost_101d import family_splits, load_frame
from reproduce import tabpfn_categorical_indices, tabpfn_slot_features

ROOT = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=ROOT / "dataset/pre_encoding/estm_pre_encoding.csv")
    result.add_argument("--starry", type=Path, default=ROOT / "dataset/pre_encoding/starry_pre_encoding.csv")
    result.add_argument("--tabpfn-weights", type=Path,
                        default=ROOT / "models/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors")
    result.add_argument("--tabicl-weights", type=Path, default=ROOT / "models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt")
    result.add_argument("--output", type=Path, default=ROOT / "results/tabpfn_tabicl_finetune")
    result.add_argument("--validation-ratio", type=float, default=0.3)
    result.add_argument("--source-limit", type=int, default=0, help="0 uses the full Starry table")
    result.add_argument("--epochs", type=int, default=1)
    result.add_argument("--tabpfn-context-size", type=int, default=4000)
    result.add_argument("--tabicl-max-data-size", type=int, default=10000)
    result.add_argument("--n-estimators", type=int, default=2)
    result.add_argument("--learning-rate", type=float, default=1e-5)
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda")
    return result


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse,
            "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}


def fit_tabpfn(args, train_x, train_y, val_x, val_y, categorical, output):
    model = FinetunedTabPFNRegressor(
        device=args.device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_split_ratio=None,
        n_finetune_ctx_plus_query_samples=args.tabpfn_context_size,
        n_estimators_finetune=args.n_estimators,
        n_estimators_validation=args.n_estimators,
        n_estimators_final_inference=args.n_estimators,
        random_state=args.seed,
        use_activation_checkpointing=True,
        use_fixed_preprocessing_seed=True,
        save_checkpoint_interval=1,
        model_version=ModelVersion.V3_5,
        extra_regressor_kwargs={
            "model_path": str(args.tabpfn_weights.resolve()),
            "categorical_features_indices": categorical,
            "ignore_pretraining_limits": True,
        },
    )
    model.fit(train_x, train_y, X_val=val_x, y_val=val_y, output_dir=output)
    return model


def tabicl_nullable_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.filter(regex="^element_").columns:
        result[column] = result[column].astype("string").astype(object).where(result[column].notna(), np.nan)
    return result


def fit_tabicl(args, train_x, train_y, val_x, val_y, output):
    model = FinetunedTabICLRegressor(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        validation_split_ratio=None,
        max_data_size=args.tabicl_max_data_size,
        n_estimators_finetune=args.n_estimators,
        n_estimators_validation=args.n_estimators,
        n_estimators_inference=args.n_estimators,
        model_path=str(args.tabicl_weights.resolve()),
        allow_auto_download=False,
        device=args.device,
        random_state=args.seed,
        eval_metric="mse",
        verbose=True,
        save_interval=1,
    )
    model.fit(train_x, train_y, X_val=val_x, y_val=val_y, output_dir=output)
    return model


def evaluate_fold(model_name, finetuned, estm_x, estm_y, train, test):
    if model_name == "TabPFN":
        context = estm_x.iloc[train].reset_index(drop=True)
        query = estm_x.iloc[test].reset_index(drop=True)
        estimator = deepcopy(finetuned.finetuned_inference_regressor_)
        estimator.fit(context, estm_y[train])
        predicted = np.asarray(estimator.predict(query), dtype=float).reshape(-1)
    else:
        encoded = np.asarray(
            finetuned._X_encoder_.transform(tabicl_nullable_frame(estm_x)), dtype=np.float64
        )
        estimator = deepcopy(finetuned._final_estimator_)
        estimator.fit(encoded[train], estm_y[train])
        predicted = np.asarray(estimator.predict(encoded[test]), dtype=float).reshape(-1)
    del estimator
    return predicted


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_frame(args.estm)
    starry = load_frame(args.starry)
    if args.source_limit > 0:
        selected = np.random.default_rng(args.seed).choice(
            len(starry), min(args.source_limit, len(starry)), replace=False
        )
        starry = starry.iloc[selected].reset_index(drop=True)

    estm_x = tabpfn_slot_features(estm)
    starry_x = tabpfn_slot_features(starry)
    estm_y = estm["ZT"].to_numpy(float)
    starry_y = starry["ZT"].to_numpy(float)
    train_index, validation_index = train_test_split(
        np.arange(len(starry)), test_size=args.validation_ratio,
        random_state=args.seed, shuffle=True,
    )
    starry_train_x = starry_x.iloc[train_index].reset_index(drop=True)
    starry_val_x = starry_x.iloc[validation_index].reset_index(drop=True)
    starry_train_y, starry_val_y = starry_y[train_index], starry_y[validation_index]
    categorical = tabpfn_categorical_indices(estm_x)

    metadata = {
        "task": "Starry 70/30 fine-tuning followed by ESTM in-context family-holdout evaluation",
        "representation": "10-slot with NaN missing elements",
        "tabpfn_version": "3.5",
        "tabicl_version": "2",
        "tabpfn_weights": str(args.tabpfn_weights.resolve()),
        "tabicl_weights": str(args.tabicl_weights.resolve()),
        "starry_filter": "none",
        "starry_rows": len(starry),
        "starry_train_rows": len(starry_train_x),
        "starry_validation_rows": len(starry_val_x),
        "validation_ratio": args.validation_ratio,
        "epochs": args.epochs,
        "n_estimators": args.n_estimators,
        "learning_rate": args.learning_rate,
        "estm_inference": "fresh ESTM training-fold context per fold; Starry rows removed from inference context",
        "seed": args.seed,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    models = {}
    for name, fitter in (("TabPFN", fit_tabpfn), ("TabICLv2", fit_tabicl)):
        print(f"Fine-tuning {name} on {len(starry_train_x)} Starry train rows", flush=True)
        start = time.perf_counter()
        if name == "TabPFN":
            models[name] = fitter(args, starry_train_x, starry_train_y,
                                  starry_val_x, starry_val_y, categorical,
                                  args.output / "tabpfn_checkpoints")
        else:
            models[name] = fitter(
                args, tabicl_nullable_frame(starry_train_x), starry_train_y,
                tabicl_nullable_frame(starry_val_x), starry_val_y,
                args.output / "tabicl_checkpoints",
            )
        print(f"{name} fine-tuning seconds={time.perf_counter() - start:.1f}", flush=True)

    splits = list(family_splits(estm, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]
    fold_rows: list[dict] = []
    prediction_rows: list[dict] = []
    for name, model in models.items():
        for fold, (train, test) in enumerate(splits):
            start = time.perf_counter()
            predicted = evaluate_fold(name, model, estm_x, estm_y, train, test)
            elapsed = time.perf_counter() - start
            metrics = score(estm_y[test], predicted)
            fold_rows.append({"model": name, "fold": fold, "n_context": len(train),
                              "n_test": len(test), "seconds": elapsed, **metrics})
            prediction_rows.extend({
                "model": name, "fold": fold, "row_id": int(index),
                "formula": estm.iloc[index]["formula"],
                "actual_ZT": float(actual), "predicted_ZT": float(value),
            } for index, actual, value in zip(test, estm_y[test], predicted))
            pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
            print(f"{name} fold={fold} R2={metrics['R2']:.6f} "
                  f"RMSE={metrics['RMSE']:.6f} MAE={metrics['MAE']:.6f}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()

    scores = pd.DataFrame(fold_rows)
    summary = scores.groupby("model", sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"),
        R2_std=("R2", lambda values: values.std(ddof=0)),
        MSE_mean=("MSE", "mean"), RMSE_mean=("RMSE", "mean"),
        MAE_mean=("MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
