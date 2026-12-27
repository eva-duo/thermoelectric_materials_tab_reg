"""Experiment 1: four-target interpolation with identical complete folds.

All methods use the same 100 elemental amounts plus temperature, the same
three shuffled folds, and the same train rows. Electrical and thermal
conductivity are modeled in log space and additionally scored after inverse
transformation. No synthetic data or TabPFGen augmentation is used.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import resource
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduce import (  # noqa: E402
    DEFAULT_DATA,
    DISPLAY_TARGETS,
    RunConfig,
    TARGETS,
    load_estm,
    models,
    sparse_features,
    tabpfn_slot_features,
    transformed_target,
)

WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
NAMES = {"RidgeReg": "Ridge Regression", "KNNR": "KNN", "SVR": "SVR",
         "GPR": "GPR", "FCNN": "FCNN", "RF": "Random Forest",
         "XGB": "XGBoost", "LGBM": "LightGBM", "CatBoost": "CatBoost"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "zt_fair_interpolation")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ensemble-size", type=int, default=4)
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=TARGETS,
                        help="Targets to run; defaults to all four")
    parser.add_argument("--models", nargs="+", choices=[*NAMES, "TabPFN"], default=None,
                        help="Model keys to run; defaults to every baseline and TabPFN")
    parser.add_argument("--resume", action="store_true", help="Reuse completed target/method/fold metric rows")
    parser.add_argument("--quick", action="store_true", help="Reduce added tree ensemble sizes for a smoke test")
    return parser.parse_args()


def make_model_set(config: RunConfig, quick: bool) -> dict[str, object]:
    estimators = 50 if quick else 700
    result = models(config)
    result["GPR"] = make_pipeline(
        StandardScaler(),
        result["GPR"].set_params(alpha=1e-6, normalize_y=True),
    )
    result.update({
        "RF": RandomForestRegressor(n_estimators=50 if quick else 400, n_jobs=-1,
                                    random_state=config.seed),
        "LGBM": LGBMRegressor(n_estimators=estimators, learning_rate=0.1, random_state=config.seed,
                              n_jobs=-1, verbosity=-1),
        "CatBoost": CatBoostRegressor(iterations=estimators, depth=7, learning_rate=0.1,
                                      random_seed=config.seed, verbose=False, thread_count=-1),
    })
    return result


def metric_row(actual: np.ndarray, predicted: np.ndarray) -> dict:
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
    }


def save_figures(predictions: pd.DataFrame, output: Path) -> None:
    plot_dir = output / "plots"
    plot_dir.mkdir(exist_ok=True)
    for target, target_display in zip(TARGETS, DISPLAY_TARGETS):
        subset = predictions[predictions["target"] == target]
        for method, method_rows in subset.groupby("method", sort=False):
            actual = method_rows["actual_original"].to_numpy(float)
            predicted = method_rows["predicted_original"].to_numpy(float)
            figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
            axes[0].scatter(actual, predicted, s=8, alpha=0.35, color="#4477AA")
            low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
            axes[0].plot([low, high], [low, high], "k--", lw=1)
            axes[0].set(xlabel=f"Observed {target_display}", ylabel=f"Predicted {target_display}")
            residual = predicted - actual
            axes[1].hist(residual, bins=60, color="#CC6677")
            axes[1].axvline(0, color="black", linestyle="--", lw=1)
            axes[1].set(xlabel="Residual (predicted - observed)", ylabel="Observations")
            figure.suptitle(f"{method}: {target_display}")
            figure.tight_layout()
            slug = method.lower().replace(" ", "_").replace(".", "").replace("(", "").replace(")", "")
            stem = plot_dir / f"{target_display.lower().replace(' ', '_')}_{slug}"
            figure.savefig(stem.with_suffix(".png"), dpi=180)
            figure.savefig(stem.with_suffix(".pdf"))
            plt.close(figure)


def run(args: argparse.Namespace) -> None:
    if args.ensemble_size <= 0 or args.cpu_threads <= 0:
        raise ValueError("ensemble-size and cpu-threads must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(args.data)
    x = sparse_features(frame).astype(np.float32)
    tabpfn_x = tabpfn_slot_features(frame)
    splits = list(KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(x))
    config = RunConfig(data=args.data, source=None, output=args.output, folds=args.folds,
                       seed=args.seed, quick=args.quick)
    conventional = make_model_set(config, args.quick)
    checkpoint_hash = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    metadata = {
        "experiment": "Expe_1",
        "task": "Four-target shuffled-row interpolation",
        "data": str(args.data.resolve()),
        "weights": str(args.weights.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "rows": len(frame),
        "targets": args.targets,
        "log_transformed_targets": [
            "electrical_conductivity(S/m)", "thermal_conductivity(W/mK)"
        ],
        "features": "Traditional models: 100 elemental stoichiometric amounts plus temperature; TabPFN: ten element/amount categorical-numeric slots plus n_elements and temperature",
        "tabpfn_input_schema": {"representation": "10-slot", "element": "string", "amount": "float", "temperature": "float"},
        "n_features": x.shape[1],
        "folds": args.folds,
        "seed": args.seed,
        "quick": args.quick,
        "training": "all available training rows per fold for every method",
        "metric_aggregation": "mean and population standard deviation of per-fold scores",
        "conventional_models": {NAMES[name]: str(model) for name, model in conventional.items()},
        "tabpfn_n_estimators": args.ensemble_size,
        "device": args.device,
        "cpu_threads": args.cpu_threads,
        "versions": {
            name: version(name)
            for name in ("tabpfn", "torch", "scikit-learn", "xgboost", "lightgbm", "catboost", "numpy", "pandas")
        },
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    membership = [{"fold": fold, "row_id": int(row), "split": label}
                  for fold, (train, test) in enumerate(splits)
                  for label, rows in (("train", train), ("test", test)) for row in rows]
    pd.DataFrame(membership).to_csv(args.output / "fold_membership.csv", index=False)

    fold_path, prediction_path = args.output / "fold_metrics.csv", args.output / "oof_predictions.csv"
    if args.resume and fold_path.exists() and prediction_path.exists():
        fold_rows = pd.read_csv(fold_path).to_dict("records")
        predictions = pd.read_csv(prediction_path).to_dict("records")
        completed = {(row["target"], row["method"], int(row["fold"])) for row in fold_rows}
        print(f"Resuming with {len(completed)} completed target/method/fold runs", flush=True)
    else:
        fold_rows, predictions, completed = [], [], set()
    warning_path = args.output / "warnings.json"
    warning_rows = json.loads(warning_path.read_text()) if args.resume and warning_path.exists() else []

    checkpoint_name = args.weights.name
    tabpfn_version = "v3" if "v3-default" in checkpoint_name or "v3-regressor" in checkpoint_name else "v3.5"
    tabpfn_name = f"TabPFN 10-slot {tabpfn_version} Regression ({args.ensemble_size}-member ensemble)"
    method_keys = args.models or [*conventional, "TabPFN"]
    for target_index, target in enumerate(args.targets):
        original_y = frame[target].to_numpy(dtype=float)
        model_y = transformed_target(original_y, target)
        for key in method_keys:
            name = tabpfn_name if key == "TabPFN" else NAMES[key]
            for fold, (train, test) in enumerate(splits):
                if (target, name, fold) in completed:
                    continue
                if key == "TabPFN":
                    model = TabPFNRegressor(
                        model_path=str(args.weights.resolve()), device=args.device,
                        n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
                        ignore_pretraining_limits=True, random_state=args.seed + fold + 10 * target_index,
                        show_progress_bar=False,
                    )
                else:
                    model = clone(conventional[key])
                if args.device.startswith("cuda") and hasattr(torch.cuda, "reset_peak_memory_stats"):
                    torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                with threadpool_limits(limits=args.cpu_threads), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fit_x = tabpfn_x.iloc[train] if key == "TabPFN" else x[train]
                    predict_x = tabpfn_x.iloc[test] if key == "TabPFN" else x[test]
                    model.fit(fit_x, model_y[train])
                    model_prediction = np.asarray(model.predict(predict_x), dtype=float).reshape(-1)
                elapsed = time.perf_counter() - start
                predicted_original = transformed_target(model_prediction, target, inverse=True)
                if not np.isfinite(model_prediction).all() or not np.isfinite(predicted_original).all():
                    raise ValueError(f"Non-finite predictions for {target}, {name}, fold {fold}")
                for warning in caught:
                    warning_rows.append({
                        "target": target, "method": name, "fold": fold,
                        "category": warning.category.__name__, "message": str(warning.message),
                    })
                transformed = metric_row(model_y[test], model_prediction)
                original = metric_row(original_y[test], predicted_original)
                fold_rows.append({
                    "target": target, "method": name, "fold": fold,
                    "n_train": len(train), "n_test": len(test), "seconds": elapsed,
                    "peak_gpu_memory_mib": torch.cuda.max_memory_allocated() / 1024**2
                    if args.device.startswith("cuda") and torch.cuda.is_available() else 0.0,
                    "peak_cpu_memory_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                    **{f"{metric}_transformed": value for metric, value in transformed.items()},
                    **{f"{metric}_original": value for metric, value in original.items()},
                })
                predictions.extend({
                    "target": target, "method": name, "fold": fold, "row_id": int(index),
                    "actual_transformed": float(actual_t), "predicted_transformed": float(predicted_t),
                    "actual_original": float(actual_o), "predicted_original": float(predicted_o),
                } for index, actual_t, predicted_t, actual_o, predicted_o in zip(
                    test, model_y[test], model_prediction, original_y[test], predicted_original
                ))
                pd.DataFrame(fold_rows).to_csv(fold_path, index=False)
                pd.DataFrame(predictions).to_csv(prediction_path, index=False)
                warning_path.write_text(json.dumps(warning_rows, indent=2), encoding="utf-8")
                print(f"{target} | {name} | fold={fold} R2={original['R2']:.6f} "
                      f"MAE={original['MAE']:.6f} seconds={elapsed:.1f}", flush=True)
                del model
                gc.collect()
                if args.device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    scores = pd.DataFrame(fold_rows)
    aggregations = {f"{metric}_{scale}_{stat}": (f"{metric}_{scale}", operation)
                    for metric in ("MAE", "RMSE", "R2") for scale in ("transformed", "original")
                    for stat, operation in (("mean", "mean"), ("std", lambda values: values.std(ddof=0)))}
    summary = scores.groupby(["target", "method"], sort=False, as_index=False).agg(
        folds=("fold", "size"), n_train=("n_train", "first"), n_test=("n_test", "first"),
        seconds_mean=("seconds", "mean"), peak_gpu_memory_mib_max=("peak_gpu_memory_mib", "max"),
        peak_cpu_memory_mib_max=("peak_cpu_memory_mib", "max"), **aggregations,
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    save_figures(pd.DataFrame(predictions), args.output)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run(parse_args())
