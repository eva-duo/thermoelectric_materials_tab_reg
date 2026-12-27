#!/usr/bin/env python3
"""Experiment 2 TabPFN context and representation ablations.

Uses the same ESTM material-system folds as the existing Experiment 2 runs.
Source retrieval uses only input features and never test ZT labels. Random and
nearest-source contexts are evaluated at reproducible sizes; SIMD variants use
cross-fitting in the strict protocol and direct descriptors in the
original-compatible protocol.
"""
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
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import scale
from tabpfn import TabPFNRegressor

from expe_2 import family_split
from expe_2_starry_paper import make_simd, paper_folds
from reproduce import (ELEMENT_INDEX, ROOT, atomic_attributes, load_estm, sparse_features,
                      tabpfn_categorical_indices, tabpfn_slot_features)
from simd_descriptor import FamilyDescriptor, cross_fit
from starry_data import normalize_doi, validated_formula

DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
OUTPUT = ROOT / "results" / "expe_2_tabpfn_context"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--weights", type=Path, default=WEIGHTS)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--protocol", choices=("all", "strict", "original-compatible"), default="all")
    result.add_argument("--device", default="cuda")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--ensemble-size", type=int, default=4)
    result.add_argument("--softmax-temperature", type=float, default=1.0)
    result.add_argument("--average-before-softmax", action=argparse.BooleanOptionalAction, default=True)
    result.add_argument("--source-limits", nargs="+", type=int, default=[1000, 2000, 4000])
    result.add_argument("--beam-per-system", type=int, default=0,
                        help="Run beam-expanded KNN retrieval with this many Starry rows per ESTM system")
    result.add_argument("--beam-width", type=int, default=10)
    result.add_argument("--max-zt", type=float, default=0.0,
                        help="Positive values filter Starry ZT; 0 disables filtering")
    result.add_argument("--estm-context-limit", type=int, default=3564)
    return result


def source_for_fold(source: pd.DataFrame, estm: pd.DataFrame, test: np.ndarray, strict: bool) -> np.ndarray:
    if not strict:
        return np.ones(len(source), dtype=bool)
    test_frame = estm.iloc[test]
    test_systems = set(test_frame["system"])
    test_dois = {normalize_doi(value) for value in test_frame["reference"]} - {""}
    test_canonical = {
        parsed[1]
        for formula in test_frame["formula"]
        if (parsed := validated_formula(str(formula))) is not None
    }
    source_dois = source["doi"].fillna("").map(normalize_doi)
    return ~(
        source["system"].isin(test_systems).to_numpy()
        | source["canonical"].isin(test_canonical).to_numpy()
        | source_dois.isin(test_dois).to_numpy()
    )


def random_indices(size: int, limit: int, seed: int) -> np.ndarray:
    if size <= limit:
        return np.arange(size)
    return np.random.default_rng(seed).choice(size, size=limit, replace=False)


def tabpfn_numeric_retrieval(frame: pd.DataFrame) -> np.ndarray:
    result = pd.DataFrame({"n_elements": frame["n_elements"].astype(float)})
    for slot in range(1, 11):
        result[f"element_{slot}"] = frame[f"element_{slot}"].map(
            lambda value: ELEMENT_INDEX.get(str(value), 0)
        ).astype(float)
        result[f"amount_{slot}"] = frame[f"amount_{slot}"].astype(float)
    result["temperature"] = frame["temperature"].astype(float)
    return result.to_numpy(np.float32)


def nearest_source_indices(train_x: np.ndarray, source_x: np.ndarray, test_x: np.ndarray,
                          limit: int) -> np.ndarray:
    if len(source_x) <= limit:
        return np.arange(len(source_x))
    scaler = StandardScaler().fit(train_x)
    query = scaler.transform(test_x)
    source = scaler.transform(source_x)
    nearest = NearestNeighbors(n_neighbors=1, algorithm="brute", metric="euclidean", n_jobs=-1)
    nearest.fit(query)
    distances = nearest.kneighbors(source, return_distance=True)[0].reshape(-1)
    return np.argpartition(distances, limit - 1)[:limit]


def beam_knn_source_indices(train_x: np.ndarray, source_x: np.ndarray,
                           test_x: np.ndarray, test_groups: np.ndarray,
                           per_system: int, beam_width: int) -> np.ndarray:
    scaler = StandardScaler().fit(train_x)
    source_scaled = scaler.transform(source_x)
    neighbor = NearestNeighbors(
        n_neighbors=min(max(beam_width * 3, 20), len(source_x)),
        algorithm="brute", metric="euclidean", n_jobs=-1,
    )
    neighbor.fit(source_scaled)
    selected_all: set[int] = set()
    for group in pd.unique(test_groups):
        query = scaler.transform(test_x[test_groups == group])
        centroid = query.mean(axis=0, keepdims=True)
        selected: set[int] = set()
        frontier: list[int] = []
        initial = neighbor.kneighbors(centroid, n_neighbors=min(beam_width, len(source_x)),
                                      return_distance=False)[0]
        frontier.extend(map(int, initial))
        selected.update(frontier)
        while len(selected) < per_system and frontier:
            expanded = neighbor.kneighbors(source_scaled[frontier], return_distance=False)
            candidates = sorted(set(map(int, expanded.ravel())) - selected)
            if not candidates:
                break
            distances = np.linalg.norm(source_scaled[candidates] - centroid[0], axis=1)
            order = np.argsort(distances)
            take = [candidates[index] for index in order[: min(beam_width, per_system - len(selected))]]
            selected.update(take)
            frontier = take
        if len(selected) > per_system:
            selected_list = np.asarray(sorted(selected), dtype=int)
            distances = np.linalg.norm(source_scaled[selected_list] - centroid[0], axis=1)
            selected = set(map(int, selected_list[np.argsort(distances)[:per_system]]))
        selected_all.update(selected)
    return np.asarray(sorted(selected_all), dtype=int)


def sample_context(x: np.ndarray, y: np.ndarray, groups: np.ndarray, formulas: np.ndarray,
                   limit: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    indices = random_indices(len(x), limit, seed)
    return x[indices], y[indices], groups[indices], formulas[indices]


def fit_predict(args: argparse.Namespace, train_x: pd.DataFrame, train_y: np.ndarray,
                test_x: pd.DataFrame, seed: int) -> np.ndarray:
    model = TabPFNRegressor(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
        softmax_temperature=args.softmax_temperature,
        average_before_softmax=args.average_before_softmax,
        categorical_features_indices=tabpfn_categorical_indices(train_x),
        ignore_pretraining_limits=True, random_state=seed, show_progress_bar=False,
    )
    model.fit(train_x, train_y.astype(np.float32))
    prediction = np.asarray(model.predict(test_x), dtype=float).reshape(-1)
    del model
    gc.collect()
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return prediction


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    high = actual >= 1.5
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": mean_squared_error(actual, predicted) ** 0.5,
        "R2": r2_score(actual, predicted),
        "high_ZT_n": int(high.sum()),
        "high_ZT_MAE": mean_absolute_error(actual[high], predicted[high]) if high.any() else np.nan,
        "high_ZT_RMSE": mean_squared_error(actual[high], predicted[high]) ** 0.5 if high.any() else np.nan,
    }


def make_simd_context(protocol: str, train_x: np.ndarray, train_y: np.ndarray,
                      train_groups: np.ndarray, train_formulas: np.ndarray,
                      test_x: np.ndarray, test_groups: np.ndarray, test_formulas: np.ndarray,
                      seed: int) -> tuple[np.ndarray, np.ndarray]:
    if protocol == "strict":
        transformed_train = cross_fit(train_x, train_y, train_groups, 1, seed)
        dictionary = FamilyDescriptor(1).fit(train_x, train_y, train_groups)
        transformed_test = dictionary.transform(test_x, test_groups, use_known=False)
        return transformed_train, transformed_test
    attributes = atomic_attributes()
    return make_simd(
        train_x, train_y, train_groups, train_formulas, test_x, test_groups, test_formulas,
        scale(attributes, axis=0), attributes,
    )[:2]


def run_protocol(args: argparse.Namespace, protocol: str, frame: pd.DataFrame,
                 source: pd.DataFrame) -> None:
    output = args.output / protocol
    output.mkdir(parents=True, exist_ok=True)
    estm_x = sparse_features(frame).astype(np.float32)
    estm_raw = tabpfn_slot_features(frame)
    estm_y = frame["ZT"].to_numpy(float)
    estm_groups = frame["system"].astype(str).to_numpy()
    estm_formulas = frame["formula"].astype(str).to_numpy()
    source_x = sparse_features(source).astype(np.float32)
    source_raw = tabpfn_slot_features(source)
    estm_retrieval = tabpfn_numeric_retrieval(estm_raw)
    source_retrieval = tabpfn_numeric_retrieval(source_raw)
    source_y = source["ZT"].to_numpy(float)
    source_groups = source["system"].astype(str).to_numpy()
    source_formulas = source["formula"].astype(str).to_numpy()
    splits = list(paper_folds(frame, args.folds, args.seed) if protocol == "original-compatible"
                  else family_split(frame, args.folds, args.seed))
    rows, predictions, audits = [], [], []

    for fold, (train, test) in enumerate(splits):
        keep = source_for_fold(source, frame, test, protocol == "strict")
        sx, sy = source_x[keep], source_y[keep]
        sx_retrieval = source_retrieval[keep]
        sg, sf = source_groups[keep], source_formulas[keep]
        audits.append({
            "fold": fold, "protocol": protocol, "source_total": len(source),
            "source_used_pool": int(keep.sum()), "estm_train": len(train), "estm_test": len(test),
        })
        sampled = random_indices(len(train), min(args.estm_context_limit, len(train)), args.seed + fold)
        base_indices = train[sampled]
        base_x = estm_raw.iloc[base_indices].reset_index(drop=True)
        base_y = estm_y[base_indices]

        variants = [("TabPFN 10-slot ESTM only", base_x, base_y,
                     estm_raw.iloc[test].reset_index(drop=True), "none")]

        random_source_by_limit = {}
        nearest_source_by_limit = {}
        for source_limit in args.source_limits:
            limit = min(source_limit, len(sx))
            random_source_by_limit[source_limit] = random_indices(len(sx), limit, args.seed + fold + source_limit)
            nearest_source_by_limit[source_limit] = nearest_source_indices(
                estm_retrieval[train], sx_retrieval, estm_retrieval[test], limit
            )

        for source_limit in args.source_limits:
            for selection, indices in (
                ("random", random_source_by_limit[source_limit]),
                ("KNN", nearest_source_by_limit[source_limit]),
            ):
                source_raw_indices = np.flatnonzero(keep)[indices]
                context_x = pd.concat((base_x, source_raw.iloc[source_raw_indices]), ignore_index=True)
                context_y = np.r_[base_y, sy[indices]]
                name = f"TabPFN 10-slot + Starry {selection} (source={len(indices)})"
                variants.append((name, context_x, context_y, estm_raw.iloc[test].reset_index(drop=True), selection))
        if args.beam_per_system > 0:
            beam_indices = beam_knn_source_indices(
                estm_retrieval[train], sx_retrieval, estm_retrieval[test],
                estm_groups[test], args.beam_per_system, args.beam_width,
            )
            source_raw_indices = np.flatnonzero(keep)[beam_indices]
            context_x = pd.concat((base_x, source_raw.iloc[source_raw_indices]), ignore_index=True)
            context_y = np.r_[base_y, sy[beam_indices]]
            variants.append((
                f"TabPFN 10-slot + Starry beam-KNN ({args.beam_per_system}/system)",
                context_x, context_y, estm_raw.iloc[test].reset_index(drop=True), "beam-knn",
            ))

        for method, train_x, train_y, test_x, context_type in variants:
            start = time.perf_counter()
            predicted = fit_predict(args, train_x, train_y, test_x, args.seed + fold)
            elapsed = time.perf_counter() - start
            metric = metrics(estm_y[test], predicted)
            rows.append({
                "protocol": protocol, "method": method, "fold": fold,
                "context_type": context_type, "n_context": len(train_x), "seconds": elapsed,
                "n_test": len(test), **metric,
            })
            predictions.extend({
                "protocol": protocol, "method": method, "fold": fold, "row_id": int(row_id),
                "family": estm_groups[row_id], "actual_ZT": float(estm_y[row_id]),
                "predicted_ZT": float(value),
            } for row_id, value in zip(test, predicted))
            print(f"{protocol} | fold {fold} | {method}: R2={metric['R2']:.5f}, "
                  f"MAE={metric['MAE']:.5f}, {elapsed:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(output / "fold_metrics.csv", index=False)
            pd.DataFrame(predictions).to_csv(output / "oof_predictions.csv", index=False)

    scores = pd.DataFrame(rows)
    summary = scores.groupby("method", sort=False, as_index=False).agg(
        folds=("fold", "size"), n_context_mean=("n_context", "mean"),
        R2_mean=("R2", "mean"), R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", lambda values: values.std(ddof=0)),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda values: values.std(ddof=0)),
        high_ZT_MAE_mean=("high_ZT_MAE", "mean"), seconds_mean=("seconds", "mean"),
    )
    summary.to_csv(output / "comparison.csv", index=False)
    pd.DataFrame(audits).to_csv(output / "source_overlap.csv", index=False)
    metadata = {
        "experiment": "Expe_2 TabPFN context ablations",
        "protocol": protocol,
        "fold_rule": "same as expe_2_starry_paper_style" if protocol == "original-compatible" else "same as expe_2_starry strict family holdout",
        "source_points": len(source),
        "source_limits": args.source_limits,
        "estm_context_limit": args.estm_context_limit,
        "tabpfn_input_schema": {"representation": "10-slot", "element": "string", "amount": "float", "temperature": "float"},
        "retrieval": "Nearest Starry source rows are selected in standardized numeric 10-slot space: atomic numbers, stoichiometric amounts, n_elements and temperature; no target labels are used",
        "simd": "cross-fitted target descriptors" if protocol == "strict" else "paper-code-style direct descriptors on sampled context",
        "weights": str(args.weights.resolve()),
        "ensemble_size": args.ensemble_size,
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def run(args: argparse.Namespace) -> None:
    if any(limit <= 0 for limit in args.source_limits) or args.estm_context_limit <= 0:
        raise ValueError("context limits must be positive")
    frame = load_estm(args.data)
    source = pd.read_csv(args.source, low_memory=False).fillna({"doi": ""})
    if args.max_zt > 0:
        source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    protocols = ["strict", "original-compatible"] if args.protocol == "all" else [args.protocol]
    for protocol in protocols:
        run_protocol(args, protocol, frame, source)


if __name__ == "__main__":
    run(parser().parse_args())
