#!/usr/bin/env python3
"""Compare zero-weight-update TabPFN and TabICL on full Starry+ESTM contexts."""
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
from tabicl import TabICLRegressor
from tabpfn import TabPFNRegressor

from compare_tabpfn_xgboost_101d import family_splits, load_frame
from expe_2_tabpfn_context import nearest_source_indices, tabpfn_numeric_retrieval
from reproduce import tabpfn_categorical_indices, tabpfn_slot_features

ROOT = Path(__file__).resolve().parent


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=ROOT / "dataset/pre_encoding/estm_pre_encoding.csv")
    result.add_argument("--starry", type=Path, default=ROOT / "dataset/pre_encoding/starry_pre_encoding.csv")
    result.add_argument("--tabpfn-weights", type=Path,
                        default=ROOT / "models/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors")
    result.add_argument("--tabicl-weights", type=Path,
                        default=ROOT / "models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt")
    result.add_argument("--output", type=Path, default=ROOT / "results/tabpfn_tabicl_full_context")
    result.add_argument("--n-estimators", type=int, default=8)
    result.add_argument("--selection", choices=["all", "knn"], default="knn")
    result.add_argument("--source-limit", type=int, default=4000,
                        help="KNN source rows per fold; 0 with all uses all Starry rows")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda")
    return result


def tabicl_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.filter(regex="^element_").columns:
        values = result[column]
        result[column] = values.astype("string").astype(object).where(values.notna(), np.nan)
    return result


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse,
            "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_frame(args.estm)
    starry = load_frame(args.starry)
    if args.source_limit > 0:
        chosen = np.random.default_rng(args.seed).choice(
            len(starry), min(args.source_limit, len(starry)), replace=False
        )
        starry = starry.iloc[chosen].reset_index(drop=True)
    estm_x = tabpfn_slot_features(estm)
    starry_x = tabpfn_slot_features(starry)
    estm_retrieval = tabpfn_numeric_retrieval(estm_x)
    starry_retrieval = tabpfn_numeric_retrieval(starry_x)
    estm_y = estm["ZT"].to_numpy(float)
    starry_y = starry["ZT"].to_numpy(float)
    categorical = tabpfn_categorical_indices(estm_x)
    splits = list(family_splits(estm, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]

    metadata = {
        "task": "Zero-weight-update TabPFN vs TabICLv2 full Starry+ESTM in-context learning",
        "representation": "10-slot, categorical element columns, NaN missing elements",
        "starry_rows": len(starry),
        "starry_filter": "none",
        "selection": args.selection,
        "source_limit": args.source_limit,
        "n_estimators": args.n_estimators,
        "tabpfn_weight_updates": 0,
        "tabicl_weight_updates": 0,
        "tabpfn_weights": str(args.tabpfn_weights.resolve()),
        "tabicl_weights": str(args.tabicl_weights.resolve()),
        "folds": args.folds,
        "seed": args.seed,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fold_rows, prediction_rows = [], []
    for name in ("TabPFN 3.5", "TabICLv2"):
        for fold, (train, test) in enumerate(splits):
            selected = (nearest_source_indices(
                estm_retrieval[train], starry_retrieval, estm_retrieval[test],
                min(args.source_limit, len(starry)),
            ) if args.selection == "knn" else np.arange(len(starry)))
            source_x = starry_x.iloc[selected].reset_index(drop=True)
            source_y = starry_y[selected]
            if name.startswith("TabPFN"):
                context_x = pd.concat((source_x, estm_x.iloc[train]), ignore_index=True)
                query_x = estm_x.iloc[test].reset_index(drop=True)
                model = TabPFNRegressor(
                    model_path=str(args.tabpfn_weights.resolve()), device=args.device,
                    n_estimators=args.n_estimators, fit_mode="low_memory",
                    categorical_features_indices=categorical,
                    ignore_pretraining_limits=True, random_state=args.seed + fold,
                    show_progress_bar=False,
                )
            else:
                context_x = pd.concat((tabicl_frame(source_x), tabicl_frame(estm_x.iloc[train])),
                                      ignore_index=True)
                query_x = tabicl_frame(estm_x.iloc[test]).reset_index(drop=True)
                model = TabICLRegressor(
                    n_estimators=args.n_estimators, model_path=str(args.tabicl_weights.resolve()),
                    allow_auto_download=False, device=args.device, offload_mode="auto",
                    disk_offload_dir=str(args.output / f"offload_fold_{fold}"),
                    random_state=args.seed + fold, verbose=True,
                )
            context_y = np.concatenate((source_y, estm_y[train]))
            start = time.perf_counter()
            model.fit(context_x, context_y)
            predicted = np.asarray(model.predict(query_x), dtype=float).reshape(-1)
            elapsed = time.perf_counter() - start
            values = metrics(estm_y[test], predicted)
            fold_rows.append({"model": name, "fold": fold, "n_context": len(context_x),
                              "n_source": len(selected), "n_test": len(test),
                              "seconds": elapsed, **values})
            prediction_rows.extend({
                "model": name, "fold": fold, "row_id": int(index),
                "formula": estm.iloc[index]["formula"],
                "actual_ZT": float(actual), "predicted_ZT": float(value),
            } for index, actual, value in zip(test, estm_y[test], predicted))
            pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
            print(f"{name} fold={fold} context={len(context_x)} "
                  f"R2={values['R2']:.6f} RMSE={values['RMSE']:.6f} "
                  f"MAE={values['MAE']:.6f} seconds={elapsed:.1f}", flush=True)
            del model, context_x, query_x
            gc.collect()
            torch.cuda.empty_cache()

    summary = pd.DataFrame(fold_rows).groupby("model", sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"),
        R2_std=("R2", lambda values: values.std(ddof=0)),
        MSE_mean=("MSE", "mean"), RMSE_mean=("RMSE", "mean"),
        MAE_mean=("MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
