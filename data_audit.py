#!/usr/bin/env python3
"""Audit and profile the local ESTM and prepared Starry thermoelectric data."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from reproduce import ELEMENTS, ROOT, load_estm, sparse_features
from starry_data import normalize_doi, validated_formula

DATA = ROOT / "dataset" / "estm.xlsx"
STARRY = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
OUTPUT = ROOT / "results" / "data_audit"
ZT_BINS = [-np.inf, 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, np.inf]
ZT_LABELS = ["<0.1", "0.1-0.3", "0.3-0.5", "0.5-0.8", "0.8-1.0", "1.0-1.5", "1.5-2.0", ">=2.0"]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=DATA)
    result.add_argument("--starry", type=Path, default=STARRY)
    result.add_argument("--output", type=Path, default=OUTPUT)
    return result


def save_figure(figure: plt.Figure, stem: Path) -> None:
    figure.tight_layout()
    figure.savefig(stem.with_suffix(".png"), dpi=200)
    figure.savefig(stem.with_suffix(".pdf"))
    plt.close(figure)


def dtype_summary(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    rows = []
    for column in frame.columns:
        series = frame[column]
        numeric = pd.to_numeric(series, errors="coerce")
        rows.append({
            "source": source,
            "column": str(column),
            "dtype": str(series.dtype),
            "rows": len(series),
            "missing": int(series.isna().sum()),
            "missing_fraction": float(series.isna().mean()),
            "unique": int(series.nunique(dropna=True)),
            "numeric_non_null": int(numeric.notna().sum()),
        })
    return pd.DataFrame(rows)


def estm_profile(raw: pd.DataFrame, estm: pd.DataFrame, output: Path) -> dict:
    numeric_columns = [
        "temperature",
        "seebeck_coefficient(μV/K)",
        "electrical_conductivity(S/m)",
        "thermal_conductivity(W/mK)",
        "power_factor(W/mK2)",
        "ZT",
    ]
    descriptions = estm[numeric_columns].describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).T.reset_index(names="field")
    descriptions.to_csv(output / "estm_descriptive_statistics.csv", index=False)

    distributions = estm[numeric_columns].melt(var_name="field", value_name="value")
    distributions.to_csv(output / "estm_target_values.csv", index=False)
    figure, axes = plt.subplots(3, 2, figsize=(11, 13))
    for axis, field in zip(axes.flat, numeric_columns):
        values = estm[field].to_numpy(float)
        axis.hist(values, bins=80, color="#4477AA", edgecolor="white")
        axis.set_title(field)
        axis.set_ylabel("Observations")
    save_figure(figure, output / "estm_numeric_distributions")

    encoded = sparse_features(estm)[:, :100]
    element_frequency = pd.DataFrame({
        "element": ELEMENTS[:100],
        "atomic_number": np.arange(1, 101),
        "observation_count": (encoded != 0).sum(axis=0),
        "unique_composition_count": ((pd.DataFrame(encoded, columns=ELEMENTS[:100]).drop_duplicates() != 0).sum(axis=0)).to_numpy(),
    }).sort_values(["observation_count", "atomic_number"], ascending=[False, True])
    element_frequency.to_csv(output / "estm_element_frequency.csv", index=False)
    figure, axis = plt.subplots(figsize=(13, 5))
    top = element_frequency.head(65).sort_values("atomic_number")
    axis.bar(top["element"], top["observation_count"], color="#4477AA")
    axis.set(ylabel="Observation count", xlabel="Element")
    axis.tick_params(axis="x", rotation=90, labelsize=7)
    save_figure(figure, output / "estm_element_frequency")

    systems = estm.groupby("system", as_index=False).agg(
        observations=("ZT", "size"),
        unique_compositions=("formula", "nunique"),
        min_temperature=("temperature", "min"),
        max_temperature=("temperature", "max"),
        mean_ZT=("ZT", "mean"),
        max_ZT=("ZT", "max"),
    ).sort_values("observations", ascending=False)
    systems.to_csv(output / "estm_material_system_counts.csv", index=False)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.hist(systems["observations"], bins=40, color="#55AA88", edgecolor="white")
    axis.set(xlabel="Observations per material system", ylabel="Material systems")
    save_figure(figure, output / "estm_material_system_distribution")

    compositions = estm.groupby("formula", as_index=False).agg(
        temperature_observations=("temperature", "size"),
        unique_temperatures=("temperature", "nunique"),
        temperature_min=("temperature", "min"),
        temperature_max=("temperature", "max"),
        zt_min=("ZT", "min"),
        zt_max=("ZT", "max"),
    ).sort_values(["temperature_observations", "formula"], ascending=[False, True])
    compositions.to_csv(output / "estm_composition_temperature_counts.csv", index=False)

    zt_ranges = pd.cut(estm["ZT"], bins=ZT_BINS, labels=ZT_LABELS, include_lowest=True)
    zt_counts = zt_ranges.value_counts(sort=False).rename_axis("zt_range").reset_index(name="observations")
    zt_counts["fraction"] = zt_counts["observations"] / len(estm)
    zt_counts.to_csv(output / "estm_zt_range_counts.csv", index=False)
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.bar(zt_counts["zt_range"].astype(str), zt_counts["observations"], color="#CC6677")
    axis.tick_params(axis="x", rotation=30)
    axis.set(ylabel="Observations")
    save_figure(figure, output / "estm_zt_range_counts")

    return {
        "raw_rows": len(raw),
        "accepted_rows": len(estm),
        "unique_formulas": int(estm["formula"].nunique()),
        "unique_material_systems": int(estm["system"].nunique()),
        "elements_present": int((encoded != 0).any(axis=0).sum()),
        "temperature_min": float(estm["temperature"].min()),
        "temperature_max": float(estm["temperature"].max()),
        "zt_high_count": int((estm["ZT"] >= 1.5).sum()),
        "zt_high_fraction": float((estm["ZT"] >= 1.5).mean()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "formula_temperature_zt_duplicates": int(estm.duplicated(["formula", "temperature", "ZT"]).sum()),
    }


def starry_profile(starry: pd.DataFrame, estm: pd.DataFrame, output: Path) -> dict:
    descriptions = starry[["temperature", "ZT"]].describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).T.reset_index(names="field")
    descriptions.to_csv(output / "starry_descriptive_statistics.csv", index=False)

    anomaly_summary = pd.DataFrame([
        {"condition": "ZT < 0", "observations": int((starry["ZT"] < 0).sum())},
        {"condition": "ZT > 5", "observations": int((starry["ZT"] > 5).sum())},
        {"condition": "ZT > 10", "observations": int((starry["ZT"] > 10).sum())},
        {"condition": "T <= 0", "observations": int((starry["temperature"] <= 0).sum())},
        {"condition": "T > 2000", "observations": int((starry["temperature"] > 2000).sum())},
    ])
    anomaly_summary.to_csv(output / "starry_anomaly_summary.csv", index=False)

    duplicate_keys = starry.duplicated(["formula", "temperature", "ZT"])
    starry[duplicate_keys].to_csv(output / "starry_duplicate_value_rows.csv", index=False)

    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(starry["temperature"], bins=100, color="#4477AA")
    axes[0].set(title="Starry temperature", xlabel="K", ylabel="Observations")
    axes[1].hist(np.clip(starry["ZT"], 0, 5), bins=100, color="#CC6677")
    axes[1].set(title="Starry ZT (display clipped at 5)", xlabel="ZT", ylabel="Observations")
    save_figure(figure, output / "starry_distributions")

    estm_systems = set(estm["system"])
    estm_canonical = {
        value[1]
        for formula in estm["formula"]
        if (value := validated_formula(str(formula))) is not None
    }
    estm_dois = {normalize_doi(value) for value in estm["reference"]} - {""}
    starry_doi = starry["doi"].map(normalize_doi)
    overlap = pd.DataFrame([
        {"key": "material_system", "starry_rows": int(starry["system"].isin(estm_systems).sum()),
         "unique_overlap": len(estm_systems & set(starry["system"]))},
        {"key": "canonical_composition", "starry_rows": int(starry["canonical"].isin(estm_canonical).sum()),
         "unique_overlap": len(estm_canonical & set(starry["canonical"]))},
        {"key": "doi", "starry_rows": int(starry_doi.isin(estm_dois).sum()),
         "unique_overlap": len(estm_dois & set(starry_doi))},
    ])
    overlap.to_csv(output / "starry_estm_overlap.csv", index=False)

    return {
        "rows": len(starry),
        "unique_formulas": int(starry["formula"].nunique()),
        "unique_material_systems": int(starry["system"].nunique()),
        "unique_dois": int(starry_doi.replace("", pd.NA).nunique()),
        "exact_duplicate_rows": int(starry.duplicated().sum()),
        "formula_temperature_zt_duplicates": int(duplicate_keys.sum()),
        "rows_zt_gt_5": int((starry["ZT"] > 5).sum()),
        "max_zt": float(starry["ZT"].max()),
    }


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    raw_estm = pd.read_excel(args.estm, engine="openpyxl")
    raw_estm = raw_estm.loc[:, ~raw_estm.columns.astype(str).str.startswith("Unnamed")].dropna(how="all")
    estm = load_estm(args.estm)
    starry = pd.read_csv(args.starry, low_memory=False).fillna({"doi": ""})

    pd.concat([
        dtype_summary(raw_estm, "ESTM raw"),
        dtype_summary(starry, "Starry prepared"),
    ], ignore_index=True).to_csv(args.output / "schema_missing_dtypes.csv", index=False)

    metadata = {
        "estm": estm_profile(raw_estm, estm, args.output),
        "starry": starry_profile(starry, estm, args.output),
        "paths": {"estm": str(args.estm.resolve()), "starry": str(args.starry.resolve())},
        "warnings": [
            "Current Starry export is not verified identical to the paper's 2022 cleaned snapshot.",
            "The Starry input remains a text-mined mixed experimental/theoretical source.",
        ],
    }
    (args.output / "summary.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run(parser().parse_args())
