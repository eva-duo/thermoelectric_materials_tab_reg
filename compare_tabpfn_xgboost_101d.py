#!/usr/bin/env python3
"""Compare TabPFN and XGBoost on the paper-style 101-column ZT features."""
from __future__ import annotations

import argparse
import gc
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from xgboost import XGBRegressor

from reproduce import (ELEMENTS, load_estm, pristine_formula, sparse_features,
                      tabpfn_categorical_indices, tabpfn_slot_features)

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "dataset" / "pre_encoding" / "estm_pre_encoding.csv"
DEFAULT_SOURCE = ROOT / "dataset" / "pre_encoding" / "starry_pre_encoding.csv"
DEFAULT_WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--source-max-zt", type=float, default=None,
                        help="Optional Starry ZT upper bound; for example 5 to exclude extreme outliers")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "tabpfn_xgboost_101d")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ensemble-size", type=int, default=4)
    parser.add_argument("--tabpfn-source-limit", type=int, default=4000,
                        help="0 uses all Starry rows; positive value samples this many source rows")
    parser.add_argument("--tabpfn-source-selection", choices=["random", "balanced", "all"], default="random",
                        help="Starry augmentation selection strategy for TabPFN")
    parser.add_argument("--tabpfn-representation", choices=["101d", "10-slot"], default="10-slot")
    parser.add_argument("--tabpfn-log-target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--quick", action="store_true", help="Use 100 XGBoost trees instead of 700")
    return parser.parse_args()


def load_frame(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
        frame = frame.rename(columns={"formula": "formula", "temperature": "temperature"})
        frame["formula"] = frame["formula"].astype(str).str.replace(" ", "", regex=False)
        frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
        frame["ZT"] = pd.to_numeric(frame["ZT"], errors="coerce")
        frame = frame.dropna(subset=["formula", "temperature", "ZT"]).copy()
        frame["system"] = frame["formula"].map(pristine_formula)
        return frame[frame["system"] != ""].reset_index(drop=True)
    return load_estm(path)


def family_splits(frame: pd.DataFrame, folds: int, seed: int):
    families = np.asarray(sorted(frame["system"].unique()))
    np.random.default_rng(seed).shuffle(families)
    assignment = {family: index % folds for index, family in enumerate(families)}
    family_ids = frame["system"].map(assignment).to_numpy()
    for fold in range(folds):
        test = np.flatnonzero(family_ids == fold)
        yield np.flatnonzero(family_ids != fold), test


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    mse = mean_squared_error(actual, predicted)
    return {"R2": r2_score(actual, predicted), "MSE": mse, "RMSE": mse**0.5,
            "MAE": mean_absolute_error(actual, predicted)}


def balanced_indices(groups: np.ndarray, limit: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    pools = [rng.permutation(indices) for indices in
             (np.flatnonzero(groups == group) for group in pd.unique(groups))]
    rng.shuffle(pools)
    selected: list[int] = []
    depth = 0
    while len(selected) < limit:
        advanced = False
        for pool in pools:
            if depth < len(pool):
                selected.append(int(pool[depth]))
                advanced = True
                if len(selected) == limit:
                    break
        if not advanced:
            break
        depth += 1
    return np.asarray(selected, dtype=int)


def main() -> None:
    args = parse_args()
    if args.folds < 2 or args.ensemble_size < 1 or args.tabpfn_source_limit < 0:
        raise ValueError("folds and ensemble-size must be positive; tabpfn-source-limit cannot be negative")
    if args.tabpfn_source_selection == "all" and args.tabpfn_source_limit != 0:
        raise ValueError("all selection requires --tabpfn-source-limit 0")
    if args.tabpfn_source_selection in {"random", "balanced"} and args.tabpfn_source_limit == 0:
        raise ValueError("sampled selection requires a positive --tabpfn-source-limit")
    args.output.mkdir(parents=True, exist_ok=True)

    frame = load_frame(args.data)
    source = load_frame(args.source)
    source_rows_before_filter = len(source)
    if args.source_max_zt is not None:
        source = source.loc[source["ZT"] <= args.source_max_zt].reset_index(drop=True)
    features = sparse_features(frame).astype(np.float32)
    source_features = sparse_features(source).astype(np.float32)
    tabpfn_features = tabpfn_slot_features(frame)
    source_tabpfn_features = tabpfn_slot_features(source)
    target = frame["ZT"].to_numpy(dtype=float)
    source_target = source["ZT"].to_numpy(dtype=float)
    experiments = {
        "experiment_1_interpolation": list(
            KFold(n_splits=args.folds, shuffle=True, random_state=args.seed).split(features)
        ),
        "experiment_2_family_holdout": list(family_splits(frame, args.folds, args.seed)),
    }
    xgboost = XGBRegressor(
        n_estimators=100 if args.quick else 700,
        max_depth=7,
        learning_rate=0.1,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=args.seed,
    )
    tabpfn = TabPFNRegressor(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode="low_memory",
        categorical_features_indices=(tabpfn_categorical_indices(tabpfn_features)
                                      if args.tabpfn_representation == "10-slot" else None),
        ignore_pretraining_limits=True, random_state=args.seed,
        show_progress_bar=False,
    )
    models = {"XGBoost": make_pipeline(StandardScaler(), xgboost), "TabPFN": tabpfn}
    metadata = {
        "task": "ZT regression: TabPFN vs XGBoost on identical 101-column inputs",
        "data": str(args.data.resolve()),
        "source": str(args.source.resolve()),
        "weights": str(args.weights.resolve()),
        "rows": len(frame),
        "source_rows_before_filter": source_rows_before_filter,
        "source_rows": len(source),
        "source_max_zt": args.source_max_zt,
        "feature_shape": list(features.shape),
        "feature_order": [*ELEMENTS, "temperature"],
        "feature_definition": "raw elemental stoichiometric amounts for atomic numbers 1-100, then temperature; no composition normalization",
        "preprocessing": "StandardScaler fitted only on each training fold, shared protocol for both models",
        "folds": args.folds,
        "seed": args.seed,
        "experiment_1_split": "shuffled row-level KFold",
        "experiment_2_split": "randomized pristine material-family holdout",
        "experiment_2_transfer": "Both models merge Starry rows with each ESTM training fold and predict the ESTM test fold",
        "xgboost_transfer_objective": "reg:squaredlogerror (paper-code-style)",
        "tabpfn_source_limit": args.tabpfn_source_limit,
        "tabpfn_source_selection": args.tabpfn_source_selection,
        "tabpfn_sampling": ("balanced random round-robin by material family; seed + fold"
                            if args.tabpfn_source_selection == "balanced"
                            else "reproducible random sample without replacement; seed + fold"
                            if args.tabpfn_source_selection == "random" else "all Starry rows"),
        "tabpfn_augmentation": "Starry real samples are merged with each ESTM training fold before TabPFN fit",
        "tabpfn_representation": args.tabpfn_representation,
        "tabpfn_log_target": args.tabpfn_log_target,
        "tabpfn_fit_mode": "low_memory",
        "tabpfn_pretraining_limits_ignored": True,
        "source_overlap": "Paper-compatible unrestricted overlap; no family, composition, or DOI exclusion",
        "quick": args.quick,
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0)
        if args.device.startswith("cuda") and torch.cuda.is_available() else None,
    }
    (args.output / "config.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fold_rows: list[dict] = []
    prediction_rows: list[dict] = []
    for experiment, splits in experiments.items():
        membership = [{"experiment": experiment, "fold": fold, "row_id": int(row),
                       "split": label, "system": frame.iloc[row]["system"]}
                      for fold, (train, test) in enumerate(splits)
                      for label, rows in (("train", train), ("test", test)) for row in rows]
        pd.DataFrame(membership).to_csv(args.output / f"{experiment}_fold_membership.csv", index=False)
        variants = [(method, base_model, False) for method, base_model in models.items()]
        if experiment == "experiment_2_family_holdout":
            tabpfn_transfer_name = ("TabPFN + Starry all" if args.tabpfn_source_selection == "all"
                                    else f"TabPFN + Starry random-{min(args.tabpfn_source_limit, len(source))}")
            variants.extend((f"{method} + Starry" if method == "XGBoost" else tabpfn_transfer_name,
                             base_model, True) for method, base_model in models.items())
        for method, base_model, use_source in variants:
            for fold, (train, test) in enumerate(splits):
                model = clone(base_model)
                if use_source and method.startswith("XGBoost"):
                    model.set_params(xgbregressor__objective="reg:squaredlogerror")
                is_tabpfn = method.startswith("TabPFN")
                use_slots = is_tabpfn and args.tabpfn_representation == "10-slot"
                model_features = tabpfn_features if use_slots else features
                model_source_features = source_tabpfn_features if use_slots else source_features
                fit_features = (model_features.iloc[train].reset_index(drop=True)
                                if use_slots else model_features[train])
                fit_target = (np.log1p(target[train])
                              if is_tabpfn and args.tabpfn_log_target else target[train])
                source_count = 0
                if use_source:
                    limit = min(args.tabpfn_source_limit, len(source))
                    if is_tabpfn and limit > 0:
                        selected = (balanced_indices(source["system"].to_numpy(), limit, args.seed + fold)
                                    if args.tabpfn_source_selection == "balanced"
                                    else np.random.default_rng(args.seed + fold).choice(
                                        len(source), size=limit, replace=False
                                    ))
                        transfer_x = (model_source_features.iloc[selected].reset_index(drop=True)
                                      if use_slots else model_source_features[selected])
                        transfer_y = source_target[selected]
                    else:
                        transfer_x = model_source_features
                        transfer_y = source_target
                    if is_tabpfn and args.tabpfn_log_target:
                        transfer_y = np.log1p(transfer_y)
                    source_count = len(transfer_x)
                    fit_features = (pd.concat((fit_features, transfer_x), ignore_index=True)
                                    if use_slots else np.vstack((fit_features, transfer_x)))
                    fit_target = np.concatenate((fit_target, transfer_y))
                test_features = (model_features.iloc[test].reset_index(drop=True)
                                 if use_slots else model_features[test])
                start = time.perf_counter()
                model.fit(fit_features, fit_target)
                prediction = np.asarray(model.predict(test_features), dtype=float).reshape(-1)
                if is_tabpfn and args.tabpfn_log_target:
                    prediction = np.expm1(prediction)
                elapsed = time.perf_counter() - start
                scores = metrics(target[test], prediction)
                fold_rows.append({"experiment": experiment, "method": method, "fold": fold,
                                  "n_estm_train": len(train), "n_source_train": source_count,
                                  "n_train": len(fit_features), "n_test": len(test),
                                  "seconds": elapsed, **scores})
                prediction_rows.extend({
                    "experiment": experiment, "method": method, "fold": fold,
                    "row_id": int(index), "formula": frame.iloc[index]["formula"],
                    "system": frame.iloc[index]["system"],
                    "actual_ZT": float(actual), "predicted_ZT": float(predicted_value),
                } for index, actual, predicted_value in zip(test, target[test], prediction))
                pd.DataFrame(fold_rows).to_csv(args.output / "fold_metrics.csv", index=False)
                pd.DataFrame(prediction_rows).to_csv(args.output / "oof_predictions.csv", index=False)
                print(f"{experiment} | {method} | fold={fold} "
                      f"R2={scores['R2']:.6f} MSE={scores['MSE']:.6f} "
                      f"RMSE={scores['RMSE']:.6f} MAE={scores['MAE']:.6f}", flush=True)
                del model
                gc.collect()
                if args.device.startswith("cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()

    scores = pd.DataFrame(fold_rows)
    aggregations = {f"{metric}_{stat}": (metric, operation)
                    for metric in ("R2", "MSE", "RMSE", "MAE")
                    for stat, operation in (("mean", "mean"),
                                            ("std", lambda values: values.std(ddof=0)))}
    summary = scores.groupby(["experiment", "method"], sort=False, as_index=False).agg(
        folds=("fold", "size"), n_train_mean=("n_train", "mean"),
        n_test_mean=("n_test", "mean"), seconds_mean=("seconds", "mean"),
        **aggregations,
    )
    summary.to_csv(args.output / "comparison.csv", index=False)
    print("\n" + summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
