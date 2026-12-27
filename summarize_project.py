#!/usr/bin/env python3
"""Generate publication-facing cross-experiment summaries from saved results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reproduce import ROOT

EXP1 = ROOT / "results" / "expe_1" / "comparison.csv"
EXP2 = ROOT / "results" / "expe_2_consolidated"
EXP3 = ROOT / "results" / "expe_3"
EXP4 = ROOT / "results" / "expe_4" / "comparison.csv"
REP = ROOT / "results" / "representation" / "probe_comparison.csv"
OUTPUT = ROOT / "results" / "project_summary"

ALIASES = {
    "TabPFN 10-slot 3.5 Regression (4-member ensemble)": "TabPFN 10-slot ESTM only",
    "TabPFN 10-slot ESTM only": "TabPFN 10-slot ESTM only",
    "Random Forest": "Random Forest",
    "LightGBM": "LightGBM",
    "CatBoost": "CatBoost",
    "XGB ESTM only": "XGBoost",
    "XGBoost": "XGBoost",
}


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--output", type=Path, default=OUTPUT)
    return result


def normalized(value: object) -> str:
    text = str(value)
    return ALIASES.get(text, text)


def save_figure(figure: plt.Figure, stem: Path) -> None:
    figure.tight_layout()
    figure.savefig(stem.with_suffix(".png"), dpi=180)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)


def performance_drop() -> pd.DataFrame:
    exp1 = pd.read_csv(EXP1)
    exp1 = exp1[exp1["target"] == "ZT"][["method", "R2_original_mean", "MAE_original_mean", "RMSE_original_mean"]].copy()
    exp1["normalized_method"] = exp1["method"].map(normalized)
    rows = []
    for protocol in ("strict", "original-compatible"):
        exp2 = pd.read_csv(EXP2 / protocol / "comparison.csv")
        exp2["normalized_method"] = exp2["method"].map(normalized)
        merged = exp1.merge(exp2, on="normalized_method", how="inner", suffixes=("_interpolation", "_extrapolation"))
        for row in merged.itertuples(index=False):
            rows.append({
                "protocol": protocol,
                "normalized_method": row.normalized_method,
                "interpolation_method": row.method_interpolation,
                "extrapolation_method": row.method_extrapolation,
                "R2_interpolation": row.R2_original_mean,
                "R2_extrapolation": row.R2_mean,
                "R2_drop_absolute": row.R2_mean - row.R2_original_mean,
                "R2_drop_fraction": (row.R2_mean - row.R2_original_mean) / abs(row.R2_original_mean)
                if row.R2_original_mean else np.nan,
                "MAE_interpolation": row.MAE_original_mean,
                "MAE_extrapolation": row.MAE_mean,
                "MAE_increase_absolute": row.MAE_mean - row.MAE_original_mean,
                "RMSE_extrapolation": row.RMSE_mean,
            })
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    return frame.to_markdown(index=False, floatfmt=".4f")


def write_report(output: Path) -> None:
    exp1 = pd.read_csv(output / "experiment1_best_by_target.csv")
    highlights = pd.read_csv(output / "experiment2_experiment3_highlights.csv")
    representation = pd.read_csv(output / "representation_summary.csv")
    exp4 = pd.read_csv(output / "experiment4_model_summary.csv")
    report = f"""# SIMD + TabPFN Results Summary

## Scope

This report is generated only from saved computational outputs. Paper reference values are not copied into the result tables. The original-compatible and strict extrapolation protocols are reported separately because they differ in Starry overlap and SIMD target-feature handling.

## Experiment 1

{markdown_table(exp1)}

Experiment 1 uses 5,205 ESTM observations, four targets, and ten model variants. TabPFN receives ten atom-number-sorted element/amount slots, `n_elements`, and numeric temperature; traditional baselines retain the 101-dimensional paper encoding. Missing slots are explicit `__MISSING__`/0 pairs. Electrical and thermal conductivity are additionally scored on the inverse-transformed physical scale.

## Experiments 2 and 3

{markdown_table(highlights)}

The strict protocol removes held-out material systems, canonical compositions, and DOI-overlapping Starry rows. Original-compatible results retain the public SIMD script's source-overlap behavior. Screening results must be interpreted with both fixed-threshold F1 and continuous-score PR-AUC: a model can rank high-ZT materials reasonably while missing a fixed physical threshold because of regression calibration.

## Experiment 4

{markdown_table(exp4)}

Experiment 4 contains 10,000 nominal compositions and 110,000 material-temperature records per method. Negative predictions, model agreement, and Top-10% composition overlap are recorded because virtual-search rankings are model-conditional and do not establish synthesizeability.

## Representation Analysis

{markdown_table(representation)}

TabPFN embeddings are 1024-dimensional and generated with inner out-of-fold contexts for outer-training rows. PCA/UMAP and the Ridge probe are fitted only on outer-training representations. The TabPFN probe result is a representation-comparison result, not the direct TabPFN regressor score.

## Literature Validation Status

No independent Ag/Ti experimental holdout points are available in the current repository. DOI matches found in Starry are explicitly classified as training-source evidence and are ineligible as independent validation. Predicted candidates must remain labeled as promising candidates until a separate DOI-, composition-, concentration-, temperature-, and digitization-audited literature table is supplied.

## Primary Limitations

- The current Starry export is not verified identical to the paper's 2022 cleaned snapshot.
- The conservative `ZT <= 5` source filter is a local quality-control decision, not a verified author rule.
- Original-compatible and strict protocols answer different leakage and leakage-control questions and should not be merged into one headline score.
- Virtual candidates are syntactically valid but are not chemically or experimentally guaranteed to be synthesizable.
- `tabpfn-extensions 0.7.0` cannot be imported with the installed scikit-learn 1.10 internal dataframe API; the documented equivalent public `get_embeddings` OOF workflow is used.
"""
    (output / "report.md").write_text(report, encoding="utf-8")


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    drop = performance_drop()
    drop.to_csv(args.output / "interpolation_to_extrapolation_drop.csv", index=False)

    figure, axis = plt.subplots(figsize=(8, 5))
    for protocol, subset in drop.groupby("protocol", sort=False):
        axis.scatter(subset["R2_interpolation"], subset["R2_extrapolation"], label=protocol, s=35)
        for row in subset.itertuples(index=False):
            axis.annotate(row.normalized_method, (row.R2_interpolation, row.R2_extrapolation), fontsize=7)
    axis.plot([-5, 1], [-5, 1], "k--", lw=1)
    axis.set(xlabel="Experiment 1 ZT R2", ylabel="Experiment 2 ZT R2", title="Interpolation to extrapolation performance")
    axis.set_xlim(-0.5, 1.0)
    axis.set_ylim(-1.0, 1.0)
    axis.legend()
    save_figure(figure, args.output / "interpolation_extrapolation_drop")

    records = []
    for protocol in ("strict", "original-compatible"):
        exp2 = pd.read_csv(EXP2 / protocol / "comparison.csv")
        best = exp2.sort_values("R2_mean", ascending=False).iloc[0]
        exp3 = pd.read_csv(EXP3 / f"consolidated-{protocol}" / "pooled_metrics.csv")
        global_task = exp3[exp3["task"] == "ZT >= 1.5"]
        global_screen = global_task.sort_values("f1", ascending=False).iloc[0]
        ranking_screen = global_task.sort_values("pr_auc", ascending=False).iloc[0]
        records.append({
            "protocol": protocol,
            "experiment_2_best_R2": float(best.R2_mean),
            "experiment_2_best_method": best.method,
            "global_screening_best_F1": float(global_screen.f1),
            "global_screening_best_F1_method": global_screen.method,
            "global_screening_best_precision": float(global_screen.precision),
            "global_screening_best_recall": float(global_screen.recall),
            "global_screening_best_F1_PR_AUC": float(global_screen.pr_auc),
            "global_screening_best_PR_AUC": float(ranking_screen.pr_auc),
            "global_screening_best_PR_AUC_method": ranking_screen.method,
            "global_screening_best_PR_AUC_F1": float(ranking_screen.f1),
        })
    pd.DataFrame(records).to_csv(args.output / "experiment2_experiment3_highlights.csv", index=False)

    exp1 = pd.read_csv(EXP1)
    best_exp1 = exp1.loc[exp1.groupby("target")["R2_original_mean"].idxmax()]
    best_exp1[["target", "method", "R2_original_mean", "MAE_original_mean", "RMSE_original_mean"]].to_csv(
        args.output / "experiment1_best_by_target.csv", index=False
    )
    pd.read_csv(EXP4).to_csv(args.output / "experiment4_model_summary.csv", index=False)
    pd.read_csv(REP).to_csv(args.output / "representation_summary.csv", index=False)
    write_report(args.output)

    artifact_rows = []
    for path in sorted(ROOT.joinpath("results").rglob("*")):
        if path.is_file() and path.suffix.lower() in {".csv", ".json", ".png", ".pdf", ".npz", ".md"}:
            artifact_rows.append({
                "path": str(path.relative_to(ROOT)),
                "suffix": path.suffix.lower(),
                "size_bytes": path.stat().st_size,
            })
    pd.DataFrame(artifact_rows).to_csv(args.output / "artifact_manifest.csv", index=False)

    metadata = {
        "generated_from": {
            "experiment_1": str(EXP1.resolve()),
            "experiment_2": str(EXP2.resolve()),
            "experiment_3": str(EXP3.resolve()),
            "experiment_4": str(EXP4.resolve()),
            "representation": str(REP.resolve()),
        },
        "note": "Only saved completed results are aggregated; no values are filled from the paper reference.",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
