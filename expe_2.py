#!/usr/bin/env python3
"""Experiment 2: ESTM-only pristine-material-family ZT extrapolation.

The 247 formula-derived pristine material families are split by family: all
rows in one family occur in exactly one of the three test folds.
"""
from __future__ import annotations

import argparse
import gc
import json
import platform
import sys
import time
import warnings
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chemparse import parse_formula
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from reproduce import RunConfig, load_estm, models, sparse_features  # noqa: E402

WEIGHTS = ROOT / "models" / "tabpfn_3_5" / "tabpfn-v3.5-20260909.safetensors"
DATA = ROOT / "dataset" / "estm.xlsx"
OUTPUT = ROOT / "results" / "expe_2"
DISPLAY_NAMES = {
    "RidgeReg": "Ridge Regression",
    "KNNR": "KNN",
    "SVR": "SVR",
    "GPR": "GPR",
    "FCNN": "FCNN",
    "XGB": "XGBoost",
}


def family_split(frame: pd.DataFrame, folds: int, seed: int):
    """Randomly assign pristine-material-family labels, then make row folds."""
    families = np.asarray(sorted(frame["system"].unique()))
    np.random.default_rng(seed).shuffle(families)
    assignment = {family: i % folds for i, family in enumerate(families)}
    family_ids = frame["system"].map(assignment).to_numpy()
    for fold in range(folds):
        test = np.flatnonzero(family_ids == fold)
        train = np.flatnonzero(family_ids != fold)
        yield train, test


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--weights", type=Path, default=WEIGHTS)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--ensemble-size", type=int, default=4)
    result.add_argument("--source", type=Path, default=ROOT / "dataset" / "starry_example.xlsx")
    result.add_argument("--cpu-threads", type=int, default=8)
    return result


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(args.data)
    x = sparse_features(frame).astype(np.float32)
    y = frame["ZT"].to_numpy(dtype=float)
    splits = list(family_split(frame, args.folds, args.seed))

    source = pd.read_excel(args.source, engine="openpyxl")
    source_columns = {str(c).strip().lower(): c for c in source.columns}
    composition_column = source_columns["composition"]
    temperature_column = source_columns["temperature"]
    zt_column = source_columns["zt"]

    source_x = np.zeros((len(source), 101), dtype=np.float32)
    from reproduce import ELEMENT_INDEX
    for row, formula in enumerate(source[composition_column].astype(str).str.replace(" ", "", regex=False)):
        parsed = parse_formula(formula)
        for element, ratio in parsed.items():
            if element in ELEMENT_INDEX:
                source_x[row, ELEMENT_INDEX[element] - 1] = float(ratio)
        source_x[row, 100] = float(source.iloc[row][temperature_column])
    source_y = pd.to_numeric(source[zt_column], errors="coerce").to_numpy(dtype=float)

    config = RunConfig(data=args.data, source=None, output=args.output,
                       folds=args.folds, seed=args.seed)
    conventional = models(config)
    metadata = {
        "experiment": "Expe_2",
        "task": "ZT pristine-material-family holdout extrapolation",
        "data": str(args.data.resolve()),
        "weights": str(args.weights.resolve()),
        "rows": len(frame),
        "unique_formulas": int(frame["formula"].nunique()),
        "pristine_material_families": int(frame["system"].nunique()),
        "folds": args.folds,
        "seed": args.seed,
        "split_rule": "same pristine-material family is assigned to exactly one fold",
        "source_data": str(args.source.resolve()),
        "source_rows": len(source),
        "source_note": "Official repository subset only; full Starry dataset is not redistributed",
        "transfer_setting": "Starry subset merged with each ESTM training fold",
        "tabpfn_n_estimators": args.ensemble_size,
        "device": args.device,
        "versions": {
            name: version(name)
            for name in ("tabpfn", "torch", "scikit-learn", "xgboost", "numpy", "pandas")
        },
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0)
        if args.device.startswith("cuda") and torch.cuda.is_available() else None,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    membership = []
    for fold, (train, test) in enumerate(splits):
        membership.extend({"fold": fold, "row_id": int(i), "split": "train",
                           "pristine_material": frame.iloc[i]["system"]} for i in train)
        membership.extend({"fold": fold, "row_id": int(i), "split": "test",
                           "pristine_material": frame.iloc[i]["system"]} for i in test)
    pd.DataFrame(membership).to_csv(args.output / "fold_membership.csv", index=False)

    fold_rows, prediction_rows, warning_rows = [], [], []
    method_names = list(conventional) + ["TabPFN"]

    for method_key in method_names:
        if method_key == "TabPFN":
            display_name = ("TabPFN 3.5 Regression with Starry subset "
                            f"({args.ensemble_size}-member ensemble)")
        else:
            display_name = f"{DISPLAY_NAMES[method_key]} + Starry subset"

        for fold, (train, test) in enumerate(splits):
            if method_key == "TabPFN":
                model = TabPFNRegressor(
                    model_path=str(args.weights.resolve()),
                    device=args.device,
                    n_estimators=args.ensemble_size,
                    fit_mode="fit_preprocessors",
                    ignore_pretraining_limits=True,
                    random_state=args.seed + fold,
                    show_progress_bar=False,
                )
            else:
                model = clone(conventional[method_key])
                if method_key == "GPR":
                    model = make_pipeline(
                        StandardScaler(),
                        clone(conventional[method_key]).set_params(alpha=1e-6),
                    )

            fit_x = np.vstack([x[train], source_x])
            fit_y = np.concatenate([y[train], source_y])
            predict_x = x[test]

            start = time.perf_counter()
            with threadpool_limits(limits=args.cpu_threads), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model.fit(fit_x, fit_y)
                pred = np.asarray(model.predict(predict_x), dtype=float).reshape(-1)
            elapsed = time.perf_counter() - start

            if not np.isfinite(pred).all():
                raise ValueError(f"Non-finite predictions: {display_name}, fold {fold}")
            for warning in caught:
                warning_rows.append({
                    "method": display_name,
                    "fold": fold,
                    "category": warning.category.__name__,
                    "message": str(warning.message),
                })

            fold_rows.append({
                "method": display_name,
                "fold": fold,
                "n_train": len(train),
                "n_test": len(test),
                "n_pristine_families_train": int(frame.iloc[train]["system"].nunique()),
                "n_pristine_families_test": int(frame.iloc[test]["system"].nunique()),
                "R2": r2_score(y[test], pred),
                "MAE": mean_absolute_error(y[test], pred),
                "seconds": elapsed,
            })
            prediction_rows.extend({
                "method": display_name,
                "fold": fold,
                "row_id": int(index),
                "formula": frame.iloc[index]["formula"],
                "pristine_material": frame.iloc[index]["system"],
                "temperature": float(frame.iloc[index]["temperature"]),
                "actual_ZT": float(y[index]),
                "predicted_ZT": float(value),
            } for index, value in zip(test, pred))

            pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
            pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
            pd.DataFrame(warning_rows).to_csv(args.output / "warnings.csv", index=False)
            print(f"{display_name} fold={fold} train={len(train)} test={len(test)} "
                  f"R2={fold_rows[-1]['R2']:.6f} MAE={fold_rows[-1]['MAE']:.6f} "
                  f"seconds={elapsed:.1f}", flush=True)

            del model
            gc.collect()
            if args.device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    scores = pd.DataFrame(fold_rows)
    summary = scores.groupby("method", sort=False, as_index=False).agg(
        folds=("fold", "size"),
        R2_mean=("R2", "mean"),
        R2_std=("R2", lambda s: s.std(ddof=0)),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", lambda s: s.std(ddof=0)),
        n_train_mean=("n_train", "mean"),
        n_test_mean=("n_test", "mean"),
        seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print(summary.to_string(index=False), flush=True)
