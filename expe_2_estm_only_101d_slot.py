#!/usr/bin/env python3
"""ESTM-only paper-style extrapolation across XGBoost, TabPFN, and TabICL."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tabicl import TabICLRegressor
from tabpfn import TabPFNRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / ".external" / "SIMD"
sys.path.insert(0, str(OFFICIAL))

from simd.chem import get_form_vec_sparse  # noqa: E402
from simd.data import Dataset, MatData  # noqa: E402
from reproduce import tabpfn_categorical_indices, tabpfn_slot_features  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=OFFICIAL / "dataset/estm.xlsx")
    result.add_argument("--tabpfn-weights", type=Path,
                        default=ROOT / "models/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors")
    result.add_argument("--tabicl-weights", type=Path,
                        default=ROOT / "models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt")
    result.add_argument("--output", type=Path, default=ROOT / "results/expe_2_estm_only_101d_slot")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--n-estimators", type=int, default=8)
    result.add_argument("--augmentation-points", type=int, default=0,
                        help="Number of linearly interpolated temperature points per adjacent pair")
    result.add_argument("--device", default="cuda")
    return result


def read_estm(path: Path) -> Dataset:
    frame = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(path, low_memory=False)
    if "Formula" in frame:
        formula = frame["Formula"].astype(str)
        temperature = frame["temperature(K)"].astype(float)
        target = frame["ZT"].astype(float)
    else:
        formula = frame["formula"].astype(str)
        temperature = frame["temperature"].astype(float)
        target = frame["ZT"].astype(float)
    dataset = Dataset()
    for form, temp, value in zip(formula, temperature, target, strict=True):
        dataset.add(MatData(np.hstack((get_form_vec_sparse(form), temp)), value, temp, form))
    return dataset


def paper_folds(dataset: Dataset, folds: int, seed: int):
    systems: dict[str, list[MatData]] = {}
    for row in dataset.data:
        systems.setdefault(row.sys_id, []).append(row)
    groups = list(systems.values())
    parts = np.array_split(np.random.RandomState(seed).permutation(len(groups)), folds)
    for part in parts:
        test = [row for index in part for row in groups[index]]
        test_ids = {id(row) for row in test}
        train = [row for row in dataset.data if id(row) not in test_ids]
        yield Dataset(train), Dataset(test)


def slot_frame(dataset: Dataset, for_tabicl: bool) -> pd.DataFrame:
    frame = pd.DataFrame({"formula": [row.form for row in dataset.data],
                          "temperature": [row.temp for row in dataset.data]})
    result = tabpfn_slot_features(frame)
    if for_tabicl:
        for column in result.filter(regex="^element_").columns:
            values = result[column]
            result[column] = values.astype("string").astype(object).where(values.notna(), np.nan)
    return result


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse,
            "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}


def augment_temperature_curves(dataset: Dataset, points_per_interval: int):
    if points_per_interval <= 0:
        return dataset, 0
    generated: list[MatData] = []
    grouped: dict[str, list[MatData]] = {}
    for row in dataset.data:
        grouped.setdefault(row.form, []).append(row)
    for rows in grouped.values():
        rows = sorted(rows, key=lambda row: row.temp)
        for left, right in zip(rows, rows[1:]):
            for step in range(1, points_per_interval + 1):
                fraction = step / (points_per_interval + 1)
                temperature = left.temp + fraction * (right.temp - left.temp)
                target = float(left.y) + fraction * (float(right.y) - float(left.y))
                formula = left.form
                vector = np.hstack((get_form_vec_sparse(formula), temperature))
                generated.append(MatData(vector, target, temperature, formula))
    augmented = Dataset(list(dataset.data) + generated)
    return augmented, len(generated)


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    dataset = read_estm(args.estm)
    splits = list(paper_folds(dataset, args.folds, args.seed))
    metadata = {
        "task": "ESTM-only paper-style material-group extrapolation",
        "starry_used": False,
        "estm_rows": len(dataset.data),
        "fold_rule": "pristine material system, np.random.RandomState permutation, np.array_split",
        "folds": args.folds,
        "seed": args.seed,
        "models": ["XGBoost 101d", "TabPFN 101d", "TabPFN 10-slot",
                   "TabICLv2 101d", "TabICLv2 10-slot"],
        "n_estimators": args.n_estimators,
        "augmentation": "same-formula linear temperature interpolation within training fold only",
        "augmentation_points": args.augmentation_points,
        "xgboost": {"max_depth": 7, "n_estimators": 700,
                    "objective": "reg:squaredlogerror"},
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rows, predictions = [], []
    for fold, (train, test) in enumerate(splits):
        augmented_train, generated_count = augment_temperature_curves(train, args.augmentation_points)
        y_train = augmented_train.y().reshape(-1)
        y_test = test.y().reshape(-1)
        train_101d, test_101d = augmented_train.x(), test.x()
        train_tabpfn_slots, test_tabpfn_slots = slot_frame(augmented_train, False), slot_frame(test, False)
        train_tabicl_slots, test_tabicl_slots = slot_frame(augmented_train, True), slot_frame(test, True)
        variants = [
            ("XGBoost 101d", train_101d, test_101d,
             lambda: XGBRegressor(max_depth=7, n_estimators=700,
                                  objective="reg:squaredlogerror")),
            ("TabPFN 101d", train_101d, test_101d,
             lambda: TabPFNRegressor(model_path=str(args.tabpfn_weights.resolve()),
                                     device=args.device, n_estimators=args.n_estimators,
                                     fit_mode="fit_preprocessors", ignore_pretraining_limits=True,
                                     random_state=args.seed + fold, show_progress_bar=False)),
            ("TabPFN 10-slot", train_tabpfn_slots, test_tabpfn_slots,
             lambda: TabPFNRegressor(model_path=str(args.tabpfn_weights.resolve()),
                                     device=args.device, n_estimators=args.n_estimators,
                                     fit_mode="fit_preprocessors", ignore_pretraining_limits=True,
                                     categorical_features_indices=tabpfn_categorical_indices(train_tabpfn_slots),
                                     random_state=args.seed + fold, show_progress_bar=False)),
            ("TabICLv2 101d", train_101d, test_101d,
             lambda: TabICLRegressor(n_estimators=args.n_estimators,
                                     model_path=str(args.tabicl_weights.resolve()),
                                     allow_auto_download=False, device=args.device,
                                     offload_mode="auto",
                                     disk_offload_dir=str(args.output / f"tabicl_101d_fold_{fold}"),
                                     random_state=args.seed + fold)),
            ("TabICLv2 10-slot", train_tabicl_slots, test_tabicl_slots,
             lambda: TabICLRegressor(n_estimators=args.n_estimators,
                                     model_path=str(args.tabicl_weights.resolve()),
                                     allow_auto_download=False, device=args.device,
                                     offload_mode="auto",
                                     disk_offload_dir=str(args.output / f"tabicl_slot_fold_{fold}"),
                                     random_state=args.seed + fold)),
        ]
        for method, train_x, test_x, make_model in variants:
            model = make_model()
            start = time.perf_counter()
            model.fit(train_x, y_train)
            predicted = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
            elapsed = time.perf_counter() - start
            values = score(y_test, predicted)
            rows.append({"method": method, "fold": fold, "n_train": len(augmented_train.data),
                         "n_original_train": len(train.data), "n_augmented": generated_count,
                         "n_test": len(test.data), "seconds": elapsed, **values})
            predictions.extend({
                "method": method, "fold": fold, "formula": row.form,
                "temperature": row.temp, "actual_ZT": float(y_test[index]),
                "predicted_ZT": float(predicted[index]),
            } for index, row in enumerate(test.data))
            pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
            print(f"{method} fold={fold} R2={values['R2']:.6f} "
                  f"RMSE={values['RMSE']:.6f} MAE={values['MAE']:.6f}", flush=True)
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = pd.DataFrame(rows).groupby("method", sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"),
        R2_std=("R2", lambda values: values.std(ddof=0)),
        MSE_mean=("MSE", "mean"), RMSE_mean=("RMSE", "mean"),
        MAE_mean=("MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
