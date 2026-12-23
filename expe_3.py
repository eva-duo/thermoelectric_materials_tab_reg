#!/usr/bin/env python3
"""Experiment 3: high-throughput high-ZT screening.

Converts Experiment 2 out-of-fold ZT predictions into binary high-ZT labels.
Supports the paper's global threshold and its three temperature-constrained
screening tasks. Results report fold metrics and pooled confusion matrices.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from reproduce import load_estm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "estm.xlsx"
OOF = ROOT / "results" / "expe_2_starry_paper_style" / "oof_predictions.csv"
OUTPUT = ROOT / "results" / "expe_3"

TASKS = [
    ("ZT >= 1.5", 1.5, None, None),
    ("290 <= T <= 310, ZT >= 0.5", 0.5, 290.0, 310.0),
    ("300 <= T <= 600, ZT >= 0.8", 0.8, 300.0, 600.0),
    ("T >= 600, ZT >= 1.5", 1.5, 600.0, None),
]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", type=Path, default=DATA)
    result.add_argument("--oof", type=Path, help="Evaluate one custom regression OOF file")
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--protocol", choices=("all", "original-compatible", "strict"), default="all")
    result.add_argument("--precision-k", type=int, default=100)
    return result


def safe_name(value: str) -> str:
    return value.lower().replace(" ", "_").replace("=", "eq").replace("<", "lt").replace(">", "gt").replace("/", "_")


def precision_at_k(actual: np.ndarray, score: np.ndarray, k: int) -> float:
    actual = np.asarray(actual, dtype=bool)
    score = np.asarray(score, dtype=float)
    if not len(actual) or k <= 0:
        return np.nan
    k = min(k, len(actual))
    return float(actual[np.argsort(score)[-k:]].mean())


def screening_metrics(actual: np.ndarray, predicted: np.ndarray, score: np.ndarray, k: int) -> dict:
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    score = np.asarray(score, dtype=float)
    tn = int(((~actual) & (~predicted)).sum())
    fp = int(((~actual) & predicted).sum())
    fn = int((actual & (~predicted)).sum())
    tp = int((actual & predicted).sum())
    positives = int(actual.sum())
    has_both = 0 < positives < len(actual)
    return {
        "total_samples": int(len(actual)),
        "positive_samples": positives,
        "negative_samples": int(len(actual) - positives),
        "imbalance_ratio": float(len(actual) / positives) if positives else np.inf,
        "positive_prevalence": float(actual.mean()) if len(actual) else np.nan,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "pr_auc": average_precision_score(actual, score) if positives else np.nan,
        "roc_auc": roc_auc_score(actual, score) if has_both else np.nan,
        "precision_at_k": precision_at_k(actual, score, k),
        "precision_at_prevalence_k": precision_at_k(actual, score, positives) if positives else np.nan,
        "k": min(k, len(actual)),
        "prevalence_k": positives,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
    }


def load_oof(path: Path, data: Path) -> pd.DataFrame:
    frame = load_estm(data).reset_index().rename(columns={"index": "row_id"})
    oof = pd.read_csv(path)
    required = {"method", "fold", "row_id", "actual_ZT", "predicted_ZT"}
    missing = required - set(oof.columns)
    if missing:
        raise ValueError(f"{path} is missing OOF columns: {sorted(missing)}")
    joined = oof.merge(
        frame[["row_id", "formula", "temperature", "system", "reference", "ZT"]],
        on="row_id",
        how="left",
        validate="many_to_one",
    )
    if joined[["formula", "temperature", "system", "reference", "ZT"]].isna().any().any():
        raise ValueError("Could not join all OOF rows to ESTM rows")
    if not np.allclose(joined["actual_ZT"], joined["ZT"], rtol=0.0, atol=1e-12):
        raise ValueError("OOF actual_ZT does not match the ESTM source")
    coverage = joined.groupby("method")["row_id"].nunique()
    if (coverage != len(frame)).any():
        raise ValueError(f"Each method must cover all {len(frame)} ESTM rows exactly once: {coverage.to_dict()}")
    duplicates = joined.duplicated(["method", "row_id"])
    if duplicates.any():
        raise ValueError(f"OOF contains duplicate method/row_id predictions: {int(duplicates.sum())}")
    return joined.drop(columns="ZT").rename(columns={"actual_ZT": "actual_ZT_source"})


def save_figures(fig: plt.Figure, stem: Path) -> None:
    fig.tight_layout()
    fig.savefig(stem.with_suffix(".png"), dpi=200)
    fig.savefig(stem.with_suffix(".pdf"))
    plt.close(fig)


def evaluate_protocol(oof_path: Path, output: Path, data: Path, protocol: str, precision_k: int) -> pd.DataFrame:
    output.mkdir(parents=True, exist_ok=True)
    oof = load_oof(oof_path, data)
    oof = oof.rename(columns={"actual_ZT_source": "actual_ZT"})
    fold_rows, pooled_rows, curve_rows, prediction_rows, error_rows = [], [], [], [], []

    for task_index, (task_name, threshold, temp_min, temp_max) in enumerate(TASKS, start=1):
        task = oof.copy()
        if temp_min is not None:
            task = task[task["temperature"] >= temp_min]
        if temp_max is not None:
            task = task[task["temperature"] <= temp_max]
        task_dir = output / f"scenario_{task_index}_{safe_name(task_name)}"
        task_dir.mkdir(parents=True, exist_ok=True)
        curves = task_dir / "curves"
        curves.mkdir(parents=True, exist_ok=True)
        matrices = task_dir / "confusion_matrices"
        matrices.mkdir(parents=True, exist_ok=True)

        roc_rows, pr_rows, threshold_rows = [], [], []
        methods = list(task["method"].drop_duplicates())
        figure_roc, axis_roc = plt.subplots(figsize=(7, 6))
        figure_pr, axis_pr = plt.subplots(figsize=(7, 6))
        for method in methods:
            method_frame = task[task["method"] == method].copy()
            actual = method_frame["actual_ZT"].to_numpy(float) >= threshold
            score = method_frame["predicted_ZT"].to_numpy(float)
            predicted = score >= threshold

            for fold, fold_frame in method_frame.groupby("fold"):
                fold_actual = fold_frame["actual_ZT"].to_numpy(float) >= threshold
                fold_score = fold_frame["predicted_ZT"].to_numpy(float)
                metric = screening_metrics(fold_actual, fold_score >= threshold, fold_score, precision_k)
                fold_rows.append({"task": task_name, "method": method, "fold": int(fold), **metric})

            metric = screening_metrics(actual, predicted, score, precision_k)
            pooled_rows.append({"task": task_name, "method": method, "setting": "pooled OOF", **metric})

            scored = method_frame.assign(
                task=task_name,
                actual_label=actual.astype(int),
                predicted_label=predicted.astype(int),
                outcome=np.select(
                    [actual & predicted, (~actual) & predicted, actual & (~predicted)],
                    ["TP", "FP", "FN"],
                    default="TN",
                ),
            )
            prediction_rows.extend(scored.assign(method=method).to_dict("records"))
            error_rows.extend(scored[scored["outcome"].isin(("FP", "FN"))].to_dict("records"))

            figure_cm, axis_cm = plt.subplots(figsize=(5, 4))
            ConfusionMatrixDisplay.from_predictions(actual, predicted, ax=axis_cm, colorbar=False, labels=[False, True])
            axis_cm.set_title(f"{method}\nF1={metric['f1']:.3f}")
            save_figures(figure_cm, matrices / safe_name(method))

            if 0 < actual.sum() < len(actual):
                false_positive, true_positive, _ = roc_curve(actual, score)
                axis_roc.plot(false_positive, true_positive, label=f"{method} ({metric['roc_auc']:.3f})")
                precision, recall, _ = precision_recall_curve(actual, score)
                axis_pr.plot(recall, precision, label=f"{method} (AP={metric['pr_auc']:.3f})")
                roc_rows.extend({"task": task_name, "method": method, "fpr": x, "tpr": y}
                                for x, y in zip(false_positive, true_positive))
                pr_rows.extend({"task": task_name, "method": method, "precision": x, "recall": y}
                               for x, y in zip(precision, recall))

            thresholds = np.unique(np.quantile(score, np.linspace(0, 1, 201)))
            for value in thresholds:
                binary = score >= value
                threshold_rows.append({
                    "task": task_name,
                    "method": method,
                    "score_threshold": float(value),
                    "precision": precision_score(actual, binary, zero_division=0),
                    "recall": recall_score(actual, binary, zero_division=0),
                    "f1": f1_score(actual, binary, zero_division=0),
                })

            selected = scored[scored["predicted_label"] == 1].sort_values("predicted_ZT", ascending=False)
            selected.to_csv(task_dir / f"candidates_{safe_name(method)}.csv", index=False)

        axis_roc.plot([0, 1], [0, 1], "k--", lw=1)
        axis_roc.set(xlabel="False-positive rate", ylabel="True-positive rate", title=f"ROC: {task_name}")
        axis_roc.legend(fontsize=8)
        save_figures(figure_roc, curves / "roc")
        axis_pr.set(xlabel="Recall", ylabel="Precision", title=f"PR: {task_name}")
        axis_pr.legend(fontsize=8)
        save_figures(figure_pr, curves / "precision_recall")

        pd.DataFrame(roc_rows).to_csv(curves / "roc_points.csv", index=False)
        pd.DataFrame(pr_rows).to_csv(curves / "pr_points.csv", index=False)
        pd.DataFrame(threshold_rows).to_csv(curves / "threshold_sweep.csv", index=False)
        sweep = pd.DataFrame(threshold_rows)
        if not sweep.empty:
            figure, axis = plt.subplots(figsize=(7, 5))
            for method, values in sweep.groupby("method", sort=False):
                axis.plot(values["score_threshold"], values["precision"], label=f"{method} precision", alpha=0.8)
                axis.plot(values["score_threshold"], values["recall"], label=f"{method} recall", linestyle="--", alpha=0.8)
            axis.set(xlabel="Predicted ZT threshold", ylabel="Metric", title=f"Threshold sweep: {task_name}")
            axis.legend(fontsize=7)
            save_figures(figure, curves / "threshold_sweep")

    folds = pd.DataFrame(fold_rows)
    pooled = pd.DataFrame(pooled_rows)
    summary_columns = [column for column in (
        "accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc", "precision_at_k"
    ) if column in folds]
    summary = folds.groupby(["task", "method"], sort=False).agg(
        **{f"{column}_mean": (column, "mean") for column in summary_columns},
        **{f"{column}_std": (column, lambda series: series.std(ddof=0)) for column in summary_columns},
    ).reset_index()
    folds.to_csv(output / "fold_metrics.csv", index=False)
    summary.to_csv(output / "fold_summary.csv", index=False)
    pooled.to_csv(output / "pooled_metrics.csv", index=False)
    predictions = pd.DataFrame(prediction_rows)
    predictions.to_csv(output / "screening_predictions.csv", index=False)
    pd.DataFrame(error_rows).to_csv(output / "false_positive_negative_materials.csv", index=False)

    statistics = pooled[["task", "method", "total_samples", "positive_samples", "negative_samples",
                         "positive_prevalence", "imbalance_ratio"]]
    statistics.to_csv(output / "screening_statistics.csv", index=False)
    metadata = {
        "experiment": "Expe_3",
        "task": "High-throughput high-ZT screening from Experiment 2 regression OOF predictions",
        "protocol": protocol,
        "source_predictions": str(oof_path.resolve()),
        "data": str(data.resolve()),
        "methods": sorted(oof["method"].unique().tolist()),
        "threshold_tasks": TASKS,
        "precision_at_k": precision_k,
        "calibration_note": "Fixed task thresholds are applied directly to Experiment 2 OOF ZT predictions; no classifier is retrained.",
        "ranking_note": "PR-AUC and ROC-AUC use continuous predicted_ZT scores.",
        "metric_note": "Fold metrics use outer-fold OOF predictions; pooled metrics combine OOF rows without refitting.",
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{protocol}] {len(pooled)} task/method results -> {output}")
    return pooled


def run(args: argparse.Namespace) -> None:
    if args.precision_k <= 0:
        raise ValueError("precision-k must be positive")
    if args.oof is not None:
        evaluate_protocol(args.oof, args.output, args.data, "custom", args.precision_k)
        return

    protocol_paths = {
        "original-compatible": ROOT / "results" / "expe_2_starry_paper_style" / "oof_predictions.csv",
        "strict": ROOT / "results" / "expe_2_starry" / "oof_predictions.csv",
    }
    selected = list(protocol_paths) if args.protocol == "all" else [args.protocol]
    for protocol in selected:
        evaluate_protocol(protocol_paths[protocol], args.output / protocol, args.data, protocol, args.precision_k)


if __name__ == "__main__":
    run(parser().parse_args())
