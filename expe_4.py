#!/usr/bin/env python3
"""Experiment 4: virtual dopant-space exploration with paper and TabPFN methods.

The candidate grid follows the paper: Bi0.5Sb1.5Te3 combined with elements H-Fm
at concentrations 0.001-0.1 and temperatures 300-800 K. XGBd and SXGBd are
paper-style baselines; TabPFN 3.5 regression is the proposed comparison method.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import scale
from tabpfn import TabPFNRegressor
from xgboost import XGBRegressor

from expe_2_starry_paper import make_simd
from expe_2_tabpfn_context import nearest_source_indices
from reproduce import ELEMENTS, ROOT, atomic_attributes, load_estm, pristine_formula, sparse_features, tabpfn_slot_features

DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
OUTPUT = ROOT / "results" / "expe_4"
HOST = "Bi0.5Sb1.5Te3"
PAPER_METHODS = ("XGBoost ESTM only", "XGBd paper-code-style", "SXGBd paper-code-style")
TABPFN_METHODS = ("TabPFN 10-slot ESTM only", "TabPFN 10-slot + Starry KNN")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--weights", type=Path, default=WEIGHTS)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--ensemble-size", type=int, default=4)
    result.add_argument("--xgb-estimators", type=int, default=700)
    result.add_argument("--xgb-depth", type=int, default=7)
    result.add_argument("--max-zt", type=float, default=5.0,
                        help="Conservative Starry ZT cutoff; set 0 to disable")
    result.add_argument("--tabpfn-estm-limit", type=int, default=3564)
    result.add_argument("--tabpfn-source-limit", type=int, default=4000)
    result.add_argument("--predict-batch-size", type=int, default=2000)
    result.add_argument("--quick", action="store_true",
                        help="Small H/He/Li, 3-concentration, 4-temperature smoke test")
    return result


def candidate_grid(quick: bool) -> pd.DataFrame:
    dopants = ELEMENTS[:3] if quick else ELEMENTS[:100]
    concentrations = np.asarray([0.001, 0.01, 0.1] if quick else np.arange(0.001, 0.101, 0.001))
    temperatures = np.asarray([300.0, 400.0, 600.0, 800.0] if quick else np.arange(300.0, 801.0, 50.0))
    rows = []
    for dopant in dopants:
        for concentration in concentrations:
            formula = f"{HOST}{dopant}{concentration:g}"
            for temperature in temperatures:
                rows.append({
                    "host": HOST,
                    "dopant": dopant,
                    "concentration": float(concentration),
                    "temperature": float(temperature),
                    "formula": formula,
                })
    frame = pd.DataFrame(rows)
    frame["system"] = frame["formula"].map(pristine_formula)
    return frame


def sampled_context(x: np.ndarray, y: np.ndarray, limit: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if len(x) <= limit:
        indices = np.arange(len(x))
    else:
        indices = np.random.default_rng(seed).choice(len(x), size=limit, replace=False)
    return x[indices], y[indices], indices


def batched_predict(model: TabPFNRegressor, x: pd.DataFrame, batch_size: int) -> np.ndarray:
    output = np.empty(len(x), dtype=float)
    for start in range(0, len(x), batch_size):
        stop = min(start + batch_size, len(x))
        output[start:stop] = np.asarray(model.predict(x.iloc[start:stop]), dtype=float).reshape(-1)
        print(f"  TabPFN candidates: {stop}/{len(x)}", flush=True)
    return output


def summarize_predictions(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    ranking = []
    for method, subset in frame.groupby("method", sort=False):
        at_300 = subset[subset["temperature"] == 300.0]
        top_count = max(1, int(np.ceil(len(at_300) * 0.10)))
        top = at_300.nlargest(top_count, "predicted_ZT").copy()
        top["method_rank"] = np.arange(1, len(top) + 1)
        method_slug = method.lower().replace(" ", "_").replace(".", "")
        top.to_csv(output / f"top_10_percent_300k_{method_slug}.csv", index=False)
        top.head(100).to_csv(output / f"top_100_300k_{method_slug}.csv", index=False)
        frequencies = top["dopant"].value_counts().rename_axis("dopant").reset_index(name="top_count")
        frequencies["method"] = method
        frequencies.to_csv(output / f"top_dopants_300k_{method.lower().replace(' ', '_').replace('.', '')}.csv", index=False)
        top_dopant = str(frequencies.iloc[0].dopant) if len(frequencies) else ""
        selected = subset[subset["dopant"].isin(("Ag", "Ti"))]
        ag_ti = selected.groupby(["dopant", "temperature"], as_index=False)["predicted_ZT"].agg(["min", "max"]).reset_index()
        ranking.append({
            "method": method,
            "candidates": len(subset),
            "predicted_ZT_min": float(subset["predicted_ZT"].min()),
            "predicted_ZT_max": float(subset["predicted_ZT"].max()),
            "negative_prediction_count": int((subset["predicted_ZT"] < 0).sum()),
            "top_10_percent_size_300k": top_count,
            "most_frequent_dopant_top_300k": top_dopant,
            "top_300k_frequency": int(frequencies.iloc[0].top_count) if len(frequencies) else 0,
            "ag_max_predicted_ZT": float(selected[selected["dopant"] == "Ag"]["predicted_ZT"].max())
            if (selected["dopant"] == "Ag").any() else np.nan,
            "ti_max_predicted_ZT": float(selected[selected["dopant"] == "Ti"]["predicted_ZT"].max())
            if (selected["dopant"] == "Ti").any() else np.nan,
        })
        ag_ti.to_csv(output / f"ag_ti_envelope_{method.lower().replace(' ', '_').replace('.', '')}.csv", index=False)
    return pd.DataFrame(ranking)


def rank_overlap(frame: pd.DataFrame, output: Path) -> pd.DataFrame:
    at_300 = frame[frame["temperature"] == 300.0]
    methods = list(at_300["method"].drop_duplicates())
    rows = []
    for left_index, left in enumerate(methods):
        left_values = at_300[at_300["method"] == left][["dopant", "concentration", "predicted_ZT"]]
        left_values = left_values.rename(columns={"predicted_ZT": "left_ZT"})
        for right in methods[left_index + 1:]:
            right_values = at_300[at_300["method"] == right][["dopant", "concentration", "predicted_ZT"]]
            right_values = right_values.rename(columns={"predicted_ZT": "right_ZT"})
            merged = left_values.merge(right_values, on=["dopant", "concentration"])
            left_keys = set(zip(at_300[at_300["method"] == left].nlargest(max(1, len(at_300[at_300["method"] == left]) // 10), "predicted_ZT").dopant,
                                at_300[at_300["method"] == left].nlargest(max(1, len(at_300[at_300["method"] == left]) // 10), "predicted_ZT").concentration))
            right_keys = set(zip(at_300[at_300["method"] == right].nlargest(max(1, len(at_300[at_300["method"] == right]) // 10), "predicted_ZT").dopant,
                                 at_300[at_300["method"] == right].nlargest(max(1, len(at_300[at_300["method"] == right]) // 10), "predicted_ZT").concentration))
            intersection = left_keys & right_keys
            union = left_keys | right_keys
            rows.append({
                "method_a": left,
                "method_b": right,
                "spearman_rank_correlation": float(merged["left_ZT"].corr(merged["right_ZT"], method="spearman")),
                "top_10_percent_intersection": len(intersection),
                "top_10_percent_jaccard": len(intersection) / len(union) if union else np.nan,
            })
    result = pd.DataFrame(rows)
    result.to_csv(output / "method_agreement.csv", index=False)
    return result


def plot_exploration(frame: pd.DataFrame, output: Path) -> None:
    at_300 = frame[frame["temperature"] == 300.0]
    for method, subset in at_300.groupby("method", sort=False):
        top_count = max(1, int(np.ceil(len(subset) * 0.10)))
        frequencies = subset.nlargest(top_count, "predicted_ZT")["dopant"].value_counts().head(30)
        figure, axis = plt.subplots(figsize=(11, 5))
        axis.bar(frequencies.index, frequencies.to_numpy(), color="#CC6677")
        axis.tick_params(axis="x", rotation=70, labelsize=7)
        axis.set(ylabel="Top-10% candidates", title=f"{method}: dopant frequency")
        method_slug = method.lower().replace(" ", "_").replace(".", "")
        figure.tight_layout()
        figure.savefig(output / f"dopant_frequency_{method_slug}.png", dpi=180)
        figure.savefig(output / f"dopant_frequency_{method_slug}.pdf")
        plt.close(figure)

        heat = subset.pivot_table(index="dopant", columns="concentration", values="predicted_ZT", aggfunc="mean")
        heat.to_csv(output / f"dopant_concentration_zt_300k_{method_slug}.csv")
        figure, axis = plt.subplots(figsize=(14, 8))
        image = axis.imshow(heat.to_numpy(), aspect="auto", cmap="viridis")
        axis.set_yticks(np.arange(len(heat)))
        axis.set_yticklabels(heat.index, fontsize=6)
        axis.set_xticks(np.arange(len(heat.columns))[::10])
        axis.set_xticklabels([f"{value:.2f}" for value in heat.columns[::10]], rotation=45)
        axis.set(xlabel="Dopant concentration", ylabel="Dopant", title=f"{method}: 300 K predicted ZT")
        figure.colorbar(image, ax=axis, label="Predicted ZT")
        figure.tight_layout()
        figure.savefig(output / f"dopant_concentration_heatmap_{method_slug}.png", dpi=180)
        figure.savefig(output / f"dopant_concentration_heatmap_{method_slug}.pdf")
        plt.close(figure)

    for dopant in ("Ag", "Ti"):
        figure, axis = plt.subplots(figsize=(8, 5))
        subset = frame[frame["dopant"] == dopant]
        for method, method_frame in subset.groupby("method", sort=False):
            envelope = method_frame.groupby("temperature")["predicted_ZT"].agg(["min", "max"])
            if envelope.empty:
                continue
            axis.plot(envelope.index, envelope["max"], marker="o", label=f"{method} max")
            axis.plot(envelope.index, envelope["min"], marker="o", linestyle="--", label=f"{method} min")
        axis.set(xlabel="Temperature (K)", ylabel="Predicted ZT")
        axis.set_title(f"{dopant}-doped {HOST}")
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=8)
        figure.tight_layout()
        figure.savefig(output / f"figure6_{dopant.lower()}_comparison.png", dpi=180)
        figure.savefig(output / f"figure6_{dopant.lower()}_comparison.pdf")
        plt.close(figure)


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_estm(args.data)
    source = pd.read_csv(args.source, low_memory=False).dropna(subset=["formula", "temperature", "ZT"])
    source["temperature"] = pd.to_numeric(source["temperature"], errors="coerce")
    source["ZT"] = pd.to_numeric(source["ZT"], errors="coerce")
    source = source.dropna(subset=["temperature", "ZT"]).reset_index(drop=True)
    source_rows_before_filter = len(source)
    if args.max_zt > 0:
        source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    candidates = candidate_grid(args.quick)

    estm_x = sparse_features(estm).astype(np.float32)
    source_x = sparse_features(source).astype(np.float32)
    source_y = source["ZT"].to_numpy(float)
    candidate_x = sparse_features(candidates).astype(np.float32)
    estm_raw = tabpfn_slot_features(estm)
    source_raw = tabpfn_slot_features(source)
    candidate_raw = tabpfn_slot_features(candidates)
    train_x = np.vstack((estm_x, source_x))
    train_y = np.r_[estm.ZT.to_numpy(float), source.ZT.to_numpy(float)]
    train_groups = np.r_[estm.system.astype(str).to_numpy(), source.system.astype(str).to_numpy()]
    train_formulas = np.r_[estm.formula.astype(str).to_numpy(), source.formula.astype(str).to_numpy()]
    candidate_groups = candidates.system.astype(str).to_numpy()
    candidate_formulas = candidates.formula.astype(str).to_numpy()

    metadata = {
        "experiment": "Expe_4",
        "task": "Virtual dopant-space exploration",
        "host": HOST,
        "quick": args.quick,
        "candidate_rows": len(candidates),
        "unique_dopants": int(candidates.dopant.nunique()),
        "concentrations": sorted(candidates.concentration.unique().tolist()),
        "temperatures_K": sorted(candidates.temperature.unique().tolist()),
        "training_estm_rows": len(estm),
        "training_source_rows_before_filter": source_rows_before_filter,
        "training_source_rows": len(source),
        "source_rows_removed_by_zt_cutoff": source_rows_before_filter - len(source),
        "source_max_zt": args.max_zt if args.max_zt > 0 else None,
        "tabpfn_estm_context_limit": args.tabpfn_estm_limit,
        "tabpfn_source_context_limit": args.tabpfn_source_limit,
        "tabpfn_ensemble_size": args.ensemble_size,
        "weights": str(args.weights.resolve()),
        "checkpoint_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
        "model_variants": [*PAPER_METHODS, *TABPFN_METHODS],
        "tabpfn_input_schema": {"representation": "10-slot", "element": "string", "amount": "float", "temperature": "float"},
        "tabpfn_source_strategy": f"KNN retrieval selects {args.tabpfn_source_limit} source rows using paper-compatible sparse inputs, but TabPFN fits six element/amount slots",
        "top_selection": "Top 10% predicted ZT at 300 K within each method",
        "paper_protocol": "H-Fm dopants; 0.001-0.1 concentration; 300-800 K in 50 K steps",
        "quality_filter": "Conservative ZT cutoff removes obvious current-export parsing outliers; this is not verified as a paper filter.",
        "data_warning": "The current Starry export differs from the paper's 2022 cleaned snapshot.",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    predictions = []
    timings = []
    attributes = atomic_attributes()
    dictionary_attributes = scale(attributes, axis=0)
    start = time.perf_counter()
    simd_train, simd_candidate, _ = make_simd(
        train_x, train_y, train_groups, train_formulas,
        candidate_x, candidate_groups, candidate_formulas,
        dictionary_attributes, attributes,
    )
    timings.append({"method": "SIMD preprocessing", "seconds": time.perf_counter() - start})

    xgb_params = {
        "max_depth": args.xgb_depth,
        "n_estimators": args.xgb_estimators,
        "objective": "reg:squaredlogerror",
        "n_jobs": -1,
        "random_state": args.seed,
    }
    xgb_variants = (
        (PAPER_METHODS[0], estm_x, estm.ZT.to_numpy(float), candidate_x),
        (PAPER_METHODS[1], train_x, train_y, candidate_x),
        (PAPER_METHODS[2], simd_train, train_y, simd_candidate),
    )
    for method, fit_x, fit_y, predict_x in xgb_variants:
        model = XGBRegressor(**xgb_params)
        start = time.perf_counter()
        model.fit(fit_x, fit_y)
        predicted = np.asarray(model.predict(predict_x), dtype=float)
        elapsed = time.perf_counter() - start
        timings.append({"method": method, "seconds": elapsed})
        subset = candidates.copy()
        subset["method"] = method
        subset["predicted_ZT"] = predicted
        predictions.append(subset)
        print(f"{method}: predicted {len(predicted)} candidates in {elapsed:.1f}s", flush=True)

    estm_context_x, estm_context_y, estm_context_indices = sampled_context(
        estm_x, estm.ZT.to_numpy(float), args.tabpfn_estm_limit, args.seed
    )
    knn_context_indices = nearest_source_indices(
        estm_x, source_x, candidate_x, min(args.tabpfn_source_limit, len(source_x))
    )
    context_membership = []
    context_membership.extend({
        "model": TABPFN_METHODS[0], "context_source": "ESTM", "row_id": int(index),
        "formula": str(estm.iloc[index]["formula"]), "temperature": float(estm.iloc[index]["temperature"]),
        "ZT": float(estm.iloc[index]["ZT"]), "doi": str(estm.iloc[index]["reference"]),
    } for index in estm_context_indices)
    context_membership.extend({
        "model": TABPFN_METHODS[1], "context_source": "ESTM", "row_id": int(index),
        "formula": str(estm.iloc[index]["formula"]), "temperature": float(estm.iloc[index]["temperature"]),
        "ZT": float(estm.iloc[index]["ZT"]), "doi": str(estm.iloc[index]["reference"]),
    } for index in estm_context_indices)
    context_membership.extend({
        "model": TABPFN_METHODS[1], "context_source": "Starry", "row_id": int(index),
        "formula": str(source.iloc[index]["formula"]), "temperature": float(source.iloc[index]["temperature"]),
        "ZT": float(source.iloc[index]["ZT"]), "doi": str(source.iloc[index]["doi"]),
    } for index in knn_context_indices)
    pd.DataFrame(context_membership).to_csv(args.output / "tabpfn_context_membership.csv", index=False)

    tabpfn_contexts = (
        (TABPFN_METHODS[0], estm_raw.iloc[estm_context_indices].reset_index(drop=True),
         estm_context_y, "Raw ESTM only"),
        (TABPFN_METHODS[1], pd.concat((estm_raw.iloc[estm_context_indices],
                                      source_raw.iloc[knn_context_indices]), ignore_index=True),
         np.r_[estm_context_y, source_y[knn_context_indices]], "Raw KNN source retrieval"),
    )
    for method, context_x, context_y, context_type in tabpfn_contexts:
        model = TabPFNRegressor(
            model_path=str(args.weights.resolve()),
            device=args.device,
            n_estimators=args.ensemble_size,
            fit_mode="fit_preprocessors",
            ignore_pretraining_limits=True,
            random_state=args.seed,
            show_progress_bar=False,
        )
        start = time.perf_counter()
        model.fit(context_x, context_y.astype(np.float32))
        predicted = batched_predict(model, candidate_raw, args.predict_batch_size)
        elapsed = time.perf_counter() - start
        timings.append({"method": method, "seconds": elapsed, "context_type": context_type,
                        "n_context": len(context_x)})
        subset = candidates.copy()
        subset["method"] = method
        subset["predicted_ZT"] = predicted
        predictions.append(subset)
        print(f"{method}: predicted {len(predicted)} candidates in {elapsed:.1f}s", flush=True)
        del model
        gc.collect()
        if args.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()

    all_predictions = pd.concat(predictions, ignore_index=True)
    if not np.isfinite(all_predictions.predicted_ZT).all():
        raise ValueError("Virtual-doping predictions contain non-finite values")
    all_predictions.to_csv(args.output / "virtual_dopant_predictions.csv", index=False)
    summary = summarize_predictions(all_predictions, args.output)
    rank_overlap(all_predictions, args.output)
    summary.to_csv(args.output / "comparison.csv", index=False)
    pd.DataFrame(timings).to_csv(args.output / "timings.csv", index=False)
    feasibility = all_predictions[["host", "dopant", "concentration", "temperature", "formula", "system"]].drop_duplicates()
    feasibility["formula_parse_valid"] = feasibility["system"].astype(str).ne("")
    feasibility["contains_duplicate_formula"] = feasibility.duplicated("formula", keep=False)
    feasibility["screening_caution"] = ~feasibility["formula_parse_valid"]
    feasibility.to_csv(args.output / "candidate_feasibility_audit.csv", index=False)
    plot_exploration(all_predictions, args.output)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    run(parser().parse_args())
