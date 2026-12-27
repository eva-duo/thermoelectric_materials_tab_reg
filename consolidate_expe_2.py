#!/usr/bin/env python3
"""Consolidate Experiment 2 OOF predictions across all completed variants."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from reproduce import ROOT

OUTPUT = ROOT / "results" / "expe_2_consolidated"
SOURCES = {
    "strict": [
        ROOT / "results" / "expe_2_starry" / "oof_predictions.csv",
        ROOT / "results" / "expe_2_tabpfn_context" / "strict" / "oof_predictions.csv",
        ROOT / "results" / "expe_2_transfer_extended" / "strict" / "oof_predictions.csv",
    ],
    "original-compatible": [
        ROOT / "results" / "expe_2_starry_paper_style" / "oof_predictions.csv",
        ROOT / "results" / "expe_2_tabpfn_context" / "original-compatible" / "oof_predictions.csv",
        ROOT / "results" / "expe_2_transfer_extended" / "original-compatible" / "oof_predictions.csv",
    ],
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, default=OUTPUT)
    return result


def load_oof(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if "expe_2_starry/oof_predictions.csv" in str(path):
            frame = frame.loc[~frame["method"].str.contains("TabPFN", case=False)].copy()
        frames.append(frame[["method", "fold", "row_id", "family", "actual_ZT", "predicted_ZT"]])
    result = pd.concat(frames, ignore_index=True)
    coverage = result.groupby("method")["row_id"].nunique()
    if (coverage != 5205).any():
        raise ValueError(f"Incomplete method coverage: {coverage[coverage != 5205].to_dict()}")
    if result.duplicated(["method", "row_id"]).any():
        raise ValueError("Duplicate method/row_id predictions remain after consolidation")
    return result


def save_figures(frame: pd.DataFrame, output: Path) -> None:
    plots = output / "plots"
    plots.mkdir(exist_ok=True)
    for method, subset in frame.groupby("method", sort=False):
        figure, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        actual = subset["actual_ZT"].to_numpy(float)
        predicted = subset["predicted_ZT"].to_numpy(float)
        axes[0].scatter(actual, predicted, s=7, alpha=0.3, color="#4477AA")
        low, high = min(actual.min(), predicted.min()), max(actual.max(), predicted.max())
        axes[0].plot([low, high], [low, high], "k--", lw=1)
        axes[0].set(xlabel="Observed ZT", ylabel="Predicted ZT")
        residual = predicted - actual
        axes[1].hist(residual, bins=60, color="#CC6677")
        axes[1].axvline(0, color="black", linestyle="--")
        axes[1].set(xlabel="Residual", ylabel="Observations")
        figure.suptitle(method)
        figure.tight_layout()
        slug = method.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_").replace("+", "plus")
        stem = plots / slug
        figure.savefig(stem.with_suffix(".png"), dpi=180)
        figure.savefig(stem.with_suffix(".pdf"))
        plt.close(figure)


def run_protocol(protocol: str, paths: list[Path], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    frame = load_oof(paths)
    frame.to_csv(output / "oof_predictions.csv", index=False)

    fold_rows = []
    for (method, fold), subset in frame.groupby(["method", "fold"], sort=False):
        actual = subset["actual_ZT"].to_numpy(float)
        predicted = subset["predicted_ZT"].to_numpy(float)
        high = actual >= 1.5
        fold_rows.append({
            "protocol": protocol, "method": method, "fold": int(fold),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "R2": r2_score(actual, predicted),
            "high_ZT_n": int(high.sum()),
            "high_ZT_MAE": mean_absolute_error(actual[high], predicted[high]) if high.any() else np.nan,
            "high_ZT_RMSE": mean_squared_error(actual[high], predicted[high]) ** 0.5 if high.any() else np.nan,
        })
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(output / "fold_metrics.csv", index=False)
    summary = folds.groupby("method", sort=False, as_index=False).agg(
        folds=("fold", "size"), R2_mean=("R2", "mean"), R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), MAE_std=("MAE", lambda values: values.std(ddof=0)),
        RMSE_mean=("RMSE", "mean"), RMSE_std=("RMSE", lambda values: values.std(ddof=0)),
        high_ZT_MAE_mean=("high_ZT_MAE", "mean"),
    )
    summary.to_csv(output / "comparison.csv", index=False)

    family_rows = []
    for (method, family), subset in frame.groupby(["method", "family"], sort=False):
        actual = subset["actual_ZT"].to_numpy(float)
        predicted = subset["predicted_ZT"].to_numpy(float)
        family_rows.append({
            "method": method, "family": family, "observations": len(subset),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": mean_squared_error(actual, predicted) ** 0.5,
            "R2": r2_score(actual, predicted) if len(subset) > 1 else np.nan,
        })
    pd.DataFrame(family_rows).to_csv(output / "family_errors.csv", index=False)
    save_figures(frame, output)
    (output / "config.json").write_text(json.dumps({
        "protocol": protocol, "sources": [str(path.resolve()) for path in paths],
        "methods": sorted(frame["method"].unique().tolist()),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{protocol}: {frame.method.nunique()} methods, {len(frame)} OOF rows -> {output}")


def run(args: argparse.Namespace) -> None:
    for protocol, paths in SOURCES.items():
        run_protocol(protocol, paths, args.output / protocol)


if __name__ == "__main__":
    run(parser().parse_args())
