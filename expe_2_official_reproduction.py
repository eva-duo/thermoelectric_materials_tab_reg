#!/usr/bin/env python3
"""Official SIMD code-path reproduction on the locally available datasets.

This uses the KRICT-DATA/SIMD Dataset and MatSysDict implementations, the
paper fold/model protocol, and mendeleev 0.9.0 atomic attributes. It is not an
exact data reproduction when a 2022 paper Starry snapshot is unavailable.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tabpfn import TabPFNRegressor
from xgboost import XGBRegressor

from reproduce import tabpfn_categorical_indices, tabpfn_slot_features

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / ".external" / "SIMD"
sys.path.insert(0, str(OFFICIAL))

import simd.data as official_data  # noqa: E402
import simd.mat_system as official_mat_system  # noqa: E402
from simd.chem import get_form_vec_sparse  # noqa: E402
from simd.data import Dataset, MatData  # noqa: E402
from simd.mat_system import MatSysDict  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=OFFICIAL / "dataset/estm.xlsx")
    result.add_argument("--source", type=Path,
                        default=ROOT / "results/expe_2_starry_prepared/starry_zt_clean.csv")
    result.add_argument("--atomic-db", type=Path,
                        default=ROOT / ".external/mendeleev-0.9.0/elements.db")
    result.add_argument("--output", type=Path,
                        default=ROOT / "results/expe_2_official_reproduction")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--tabpfn-weights", type=Path,
                        default=ROOT / "models/tabpfn_3_5/tabpfn-v3.5-20260909.safetensors")
    result.add_argument("--tabpfn-estimators", type=int, default=8)
    result.add_argument("--device", default="cuda")
    return result


def atomic_attributes(path: Path) -> np.ndarray:
    with sqlite3.connect(path) as connection:
        table = pd.read_sql_query(
            "select atomic_number, atomic_volume, atomic_weight "
            "from elements order by atomic_number", connection,
        )
    return np.nan_to_num(table.to_numpy(dtype=float))[:100]


def read_rows(path: Path, source: bool) -> tuple[list[str], np.ndarray, np.ndarray]:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, low_memory=False)
        formulas = frame["formula"].to_numpy(str)
        temperatures = frame["temperature"].to_numpy(float)
        targets = frame["ZT"].to_numpy(float)
    else:
        frame = pd.read_excel(path)
        formula_column = "composition" if source else "Formula"
        temperature_column = "temperature" if source else "temperature(K)"
        target_column = "zt" if source else "ZT"
        formulas = frame[formula_column].to_numpy(str)
        temperatures = frame[temperature_column].to_numpy(float)
        targets = frame[target_column].to_numpy(float)
    return formulas.tolist(), temperatures, targets


def make_dataset(formulas: list[str], temperatures: np.ndarray,
                 targets: np.ndarray) -> Dataset:
    result = Dataset()
    for formula, temperature, target in zip(formulas, temperatures, targets, strict=True):
        vector = np.hstack((get_form_vec_sparse(formula), temperature))
        result.add(MatData(vector, target, temperature, formula))
    return result


def slot_dataset(dataset: Dataset) -> pd.DataFrame:
    frame = pd.DataFrame({
        "formula": [row.form for row in dataset.data],
        "temperature": [row.temp for row in dataset.data],
    })
    return tabpfn_slot_features(frame)


def paper_folds(dataset: Dataset, folds: int, seed: int):
    systems: dict[str, list[MatData]] = {}
    for row in dataset.data:
        systems.setdefault(row.sys_id, []).append(row)
    rng = np.random.RandomState(seed)
    parts = np.array_split(rng.permutation(len(systems)), folds)
    groups = list(systems.values())
    for part in parts:
        test = [row for index in part for row in groups[index]]
        test_ids = {id(row) for row in test}
        train = [row for row in dataset.data if id(row) not in test_ids]
        yield Dataset(train), Dataset(test)


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    attributes = atomic_attributes(args.atomic_db)
    official_data.load_mendeleev_feats = lambda names: attributes
    official_mat_system.load_mendeleev_feats = lambda names: attributes

    target = make_dataset(*read_rows(args.estm, source=False))
    source = make_dataset(*read_rows(args.source, source=True))
    splits = list(paper_folds(target, args.folds, args.seed))
    metadata = {
        "protocol": "KRICT-DATA/SIMD exec.py and official simd package code path",
        "estm_rows": len(target.data),
        "source_rows": len(source.data),
        "expected_paper_source_rows": 215683,
        "exact_paper_data_available": len(source.data) == 215683,
        "atomic_attributes": "mendeleev 0.9.0 elements.db: atomic_number, atomic_volume, atomic_weight",
        "folds": args.folds,
        "seed": args.seed,
        "fold_rule": "pristine material system, np.random.RandomState permutation, np.array_split",
        "simd": "official MatSysDict and Dataset.set_sys_info, k=1",
        "xgboost": {"max_depth": 7, "n_estimators": 700,
                    "objective": "reg:squaredlogerror"},
        "tabpfn": {"representation": "10-slot, NaN missing", "n_estimators": args.tabpfn_estimators,
                   "fit_mode": "low_memory", "weights": str(args.tabpfn_weights.resolve())},
        "warning": ("Official code path is reproduced, but official result 0.71 cannot be "
                    "claimed unless the paper's 2022 cleaned Starry snapshot is supplied."),
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    fold_rows: list[dict] = []
    prediction_rows: list[dict] = []
    for fold, (train, test) in enumerate(splits):
        merged = Dataset(list(train.data) + list(source.data))
        xgbd_train_x = merged.x().copy()
        xgbd_test_x = test.x().copy()
        system_dict = MatSysDict(merged)
        merged_simd = Dataset(list(merged.data))
        test_simd = Dataset(list(test.data))
        merged_simd.set_sys_info(system_dict)
        test_simd.set_sys_info(system_dict)
        variants = (
            ("XGBd Starry merged", xgbd_train_x, xgbd_test_x),
            ("SXGBd official SIMD", merged_simd.x(), test_simd.x()),
        )
        actual = test.y().reshape(-1)
        for method, fit_x, test_x in variants:
            model = XGBRegressor(max_depth=7, n_estimators=700,
                                 objective="reg:squaredlogerror")
            start = time.perf_counter()
            model.fit(fit_x, merged.y())
            predicted = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
            elapsed = time.perf_counter() - start
            metrics = {"R2": r2_score(actual, predicted),
                       "MAE": mean_absolute_error(actual, predicted),
                       "RMSE": mean_squared_error(actual, predicted) ** 0.5}
            fold_rows.append({"method": method, "fold": fold, "n_estm_train": len(train.data),
                              "n_source_train": len(source.data), "n_test": len(test.data),
                              "seconds": elapsed, **metrics})
            prediction_rows.extend({
                "method": method, "fold": fold, "formula": row.form,
                "temperature": row.temp, "actual_ZT": float(actual[index]),
                "predicted_ZT": float(predicted[index]),
            } for index, row in enumerate(test.data))
            pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
            print(f"{method} fold={fold} R2={metrics['R2']:.6f} "
                  f"MAE={metrics['MAE']:.6f}", flush=True)

        tabpfn_train_x = pd.concat((slot_dataset(train), slot_dataset(source)), ignore_index=True)
        tabpfn_test_x = slot_dataset(test)
        model = TabPFNRegressor(
            model_path=str(args.tabpfn_weights.resolve()), device=args.device,
            n_estimators=args.tabpfn_estimators, fit_mode="low_memory",
            categorical_features_indices=tabpfn_categorical_indices(tabpfn_train_x),
            ignore_pretraining_limits=True, random_state=args.seed + fold,
            show_progress_bar=False,
        )
        start = time.perf_counter()
        model.fit(tabpfn_train_x, merged.y().reshape(-1))
        predicted = np.asarray(model.predict(tabpfn_test_x), dtype=float).reshape(-1)
        elapsed = time.perf_counter() - start
        method = "TabPFN 10-slot + Starry"
        metrics = {"R2": r2_score(actual, predicted),
                   "MAE": mean_absolute_error(actual, predicted),
                   "RMSE": mean_squared_error(actual, predicted) ** 0.5}
        fold_rows.append({"method": method, "fold": fold, "n_estm_train": len(train.data),
                          "n_source_train": len(source.data), "n_test": len(test.data),
                          "seconds": elapsed, **metrics})
        prediction_rows.extend({
            "method": method, "fold": fold, "formula": row.form,
            "temperature": row.temp, "actual_ZT": float(actual[index]),
            "predicted_ZT": float(predicted[index]),
        } for index, row in enumerate(test.data))
        pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"{method} fold={fold} R2={metrics['R2']:.6f} "
              f"MAE={metrics['MAE']:.6f}", flush=True)
    summary = pd.DataFrame(fold_rows).groupby("method", sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"),
        R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", lambda values: values.std(ddof=0)),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda values: values.std(ddof=0)),
        seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
