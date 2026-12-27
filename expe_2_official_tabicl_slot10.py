#!/usr/bin/env python3
"""Official paper-fold TabICLv2 full-context comparison with 10-slot inputs."""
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

ROOT = Path(__file__).resolve().parent
OFFICIAL = ROOT / ".external" / "SIMD"
sys.path.insert(0, str(OFFICIAL))

from simd.chem import get_form_vec_sparse  # noqa: E402
from simd.data import Dataset, MatData  # noqa: E402
from reproduce import tabpfn_slot_features  # noqa: E402


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=OFFICIAL / "dataset/estm.xlsx")
    result.add_argument("--source", type=Path,
                        default=ROOT / "results/expe_2_starry_prepared/starry_zt_clean.csv")
    result.add_argument("--weights", type=Path,
                        default=ROOT / "models/tabicl-v2/tabicl-regressor-v2-20260212.ckpt")
    result.add_argument("--output", type=Path,
                        default=ROOT / "results/expe_2_official_tabicl_slot10")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--n-estimators", type=int, default=8)
    result.add_argument("--representation", choices=["10-slot", "101d"], default="101d")
    result.add_argument("--device", default="cuda")
    return result


def read_dataset(path: Path, source: bool) -> tuple[pd.DataFrame, Dataset]:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path, low_memory=False)
        formulas = frame["formula"].astype(str)
        temperatures = frame["temperature"].astype(float)
        targets = frame["ZT"].astype(float)
    else:
        frame = pd.read_excel(path)
        formula = "composition" if source else "Formula"
        temperature = "temperature" if source else "temperature(K)"
        target = "zt" if source else "ZT"
        formulas = frame[formula].astype(str)
        temperatures = frame[temperature].astype(float)
        targets = frame[target].astype(float)
    dataset = Dataset()
    for form, temp, target_value in zip(formulas, temperatures, targets, strict=True):
        dataset.add(MatData(np.hstack((get_form_vec_sparse(form), temp)),
                            target_value, temp, form))
    return pd.DataFrame({"formula": formulas.to_numpy(),
                         "temperature": temperatures.to_numpy(),
                         "ZT": targets.to_numpy()}), dataset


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


def tabicl_frame(dataset: Dataset, representation: str):
    if representation == "101d":
        return np.vstack([row.x_origin for row in dataset.data]).astype(np.float32)
    frame = pd.DataFrame({"formula": [row.form for row in dataset.data],
                          "temperature": [row.temp for row in dataset.data]})
    result = tabpfn_slot_features(frame)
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
    _, target = read_dataset(args.estm, source=False)
    _, source = read_dataset(args.source, source=True)
    splits = list(paper_folds(target, args.folds, args.seed))
    metadata = {
        "protocol": "KRICT-DATA/SIMD official paper folds",
        "task": "TabICLv2 zero-weight-update ICL with merged Starry and ESTM training fold",
        "representation": ("101 sparse elemental amounts + temperature, identical to XGBd"
                           if args.representation == "101d"
                           else "10-slot, NaN missing element categories"),
        "starry_rows": len(source.data),
        "starry_filter": "none",
        "weight_updates": 0,
        "n_estimators": args.n_estimators,
        "fold_rule": "pristine material system, np.random.RandomState permutation",
        "weights": str(args.weights.resolve()),
        "expected_paper_source_rows": 215683,
        "exact_paper_data_available": len(source.data) == 215683,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    source_x = tabicl_frame(source, args.representation)
    source_y = np.asarray([row.y for row in source.data], dtype=float).reshape(-1)
    rows, predictions = [], []
    for fold, (train, test) in enumerate(splits):
        train_x = tabicl_frame(train, args.representation)
        query_x = tabicl_frame(test, args.representation)
        context_x = (np.vstack((source_x, train_x)) if args.representation == "101d"
                     else pd.concat((source_x, train_x), ignore_index=True))
        context_y = np.concatenate((source_y, np.asarray([row.y for row in train.data], float)))
        actual = np.asarray([row.y for row in test.data], dtype=float).reshape(-1)
        model = TabICLRegressor(
            n_estimators=args.n_estimators,
            model_path=str(args.weights.resolve()), allow_auto_download=False,
            device=args.device, offload_mode="auto",
            disk_offload_dir=str(args.output / f"offload_fold_{fold}"),
            random_state=args.seed + fold,
        )
        start = time.perf_counter()
        model.fit(context_x, context_y)
        predicted = np.asarray(model.predict(query_x), dtype=float).reshape(-1)
        elapsed = time.perf_counter() - start
        values = metrics(actual, predicted)
        method_name = f"TabICLv2 {args.representation} + Starry"
        rows.append({"method": method_name, "fold": fold,
                     "n_estm_train": len(train.data), "n_source_train": len(source.data),
                     "n_test": len(test.data), "seconds": elapsed, **values})
        predictions.extend({
            "method": method_name, "fold": fold,
            "formula": row.form, "temperature": row.temp,
            "actual_ZT": float(actual[index]), "predicted_ZT": float(predicted[index]),
        } for index, row in enumerate(test.data))
        pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"TabICLv2 fold={fold} R2={values['R2']:.6f} "
              f"RMSE={values['RMSE']:.6f} MAE={values['MAE']:.6f} "
              f"seconds={elapsed:.1f}", flush=True)
        del model, context_x, query_x
        gc.collect()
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
