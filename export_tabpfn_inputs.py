#!/usr/bin/env python3
"""Export the exact 10-slot tables supplied to TabPFN."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from reproduce import ROOT, load_estm, tabpfn_slot_features

DATA = ROOT / "dataset" / "pre_encoding" / "estm_pre_encoding.csv"
SOURCE = ROOT / "dataset" / "pre_encoding" / "starry_pre_encoding.csv"
OUTPUT = ROOT / "results" / "tabpfn_10slot_csv"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=DATA)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--max-zt", type=float, default=5.0)
    result.add_argument("--include-fraction", action="store_true")
    return result


def load_input(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False) if path.suffix.lower() == ".csv" else load_estm(path)
    required = {"formula", "temperature", "ZT"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns in {path}: {sorted(missing)}")
    frame = frame.dropna(subset=list(required)).reset_index(drop=True).copy()
    frame["formula"] = frame["formula"].astype(str).str.replace(" ", "", regex=False)
    frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
    frame["ZT"] = pd.to_numeric(frame["ZT"], errors="coerce")
    return frame.dropna(subset=["temperature", "ZT"]).reset_index(drop=True)


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_input(args.estm)
    estm_input = tabpfn_slot_features(estm, include_fraction=args.include_fraction)
    estm_input.insert(0, "source_row_id", estm.index)
    estm_input.insert(len(estm_input.columns), "ZT", estm["ZT"].to_numpy())
    estm_input.insert(1, "original_formula", estm["formula"])
    estm_input.to_csv(args.output / "tabpfn_estm_input.csv", index=False)

    source = load_input(args.source)
    if args.max_zt > 0:
        source = source.loc[source["ZT"] <= args.max_zt].reset_index(drop=True)
    source_input = tabpfn_slot_features(source, include_fraction=args.include_fraction)
    source_input.insert(0, "source_row_id", source.index)
    source_input.insert(len(source_input.columns), "ZT", source["ZT"].to_numpy())
    source_input.insert(1, "original_formula", source["formula"])
    source_input.to_csv(args.output / "tabpfn_starry_filtered_input.csv", index=False)

    schema = {
        column: "string" if column.startswith("element_") or column == "original_formula" else "float"
        for column in estm_input.columns
    }
    schema["source_row_id"] = "int"
    schema["n_elements"] = "int"
    metadata = {
        "representation": "10-slot",
        "tabpfn_model_columns": [
            column for column in estm_input.columns if column not in {"source_row_id", "original_formula", "ZT"}
        ],
        "target_column": "ZT",
        "audit_columns": ["source_row_id", "original_formula"],
        "schema": schema,
        "element_order": "ascending atomic number",
        "missing_element": None,
        "missing_element_csv": "NaN",
        "missing_amount": 0.0,
        "include_fraction": args.include_fraction,
        "estm_rows": len(estm_input),
        "starry_rows": len(source_input),
        "starry_max_zt": args.max_zt if args.max_zt > 0 else None,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    estm_input.head(50).to_csv(args.output / "tabpfn_estm_input_preview.csv", index=False)
    source_input.head(50).to_csv(args.output / "tabpfn_starry_filtered_input_preview.csv", index=False)
    print(f"ESTM: {len(estm_input)} rows, {len(metadata['tabpfn_model_columns'])} model columns")
    print(f"Starry filtered: {len(source_input)} rows")


if __name__ == "__main__":
    run(parser().parse_args())
