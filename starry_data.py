"""Prepare documented ZT points from a Starrydata curve export.

Only directly digitized temperature(K)-ZT(-) curves are used; no properties
are inferred or curves interpolated. Results retain curve/sample/DOI provenance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from chemparse import parse_formula
from chemparse.exceptions import ParenthesesMismatchError, ClosedParenthesesBeforeOpenError
from reproduce import ELEMENT_INDEX, pristine_formula

ROOT = Path(__file__).resolve().parent


def normalize_doi(value: object) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", str(value).strip().lower()).strip()


@lru_cache(maxsize=50000)
def validated_formula(value: str) -> tuple[str, str] | None:
    """Reject non-formula text, unsupported elements and incomplete parsing."""
    value = str(value).replace(" ", "")
    if not value or not re.fullmatch(r"(?:[A-Z][a-z]?|\d+(?:\.\d+)?|\.\d+|[()\[\]])+", value):
        return None
    if not re.search(r"[A-Z]", value):
        return None
    try:
        parsed = parse_formula(value)
        if not parsed or any(e not in ELEMENT_INDEX for e in parsed):
            return None
        if any(not np.isfinite(float(v)) or float(v) < 0 for v in parsed.values()):
            return None
        parsed = {e: float(v) for e, v in parsed.items() if float(v) > 0}
        if not parsed:
            return None
        family = pristine_formula(value)
        if not family:
            return None
        total = sum(parsed.values())
        canonical = ";".join(f"{e}:{v / total:.8f}" for e, v in sorted(parsed.items()))
        return family, canonical
    except (ValueError, TypeError, IndexError, KeyError, OverflowError,
            ParenthesesMismatchError, ClosedParenthesesBeforeOpenError):
        return None


def prepare(source_dir: Path, output: Path, chunksize: int = 10000) -> dict:
    source = source_dir / "ThermoelectricMaterials_curves.csv"
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "starry_zt_clean.csv"
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}; choose a fresh directory")
    counts: Counter = Counter()
    columns = ["SID", "DOI", "composition", "sample_id", "figure_id", "figure_name", "prop_x", "prop_y", "unit_x", "unit_y", "x", "y"]
    header = True
    for chunk in pd.read_csv(source, usecols=columns, chunksize=chunksize, low_memory=False):
        counts["all_curves"] += len(chunk)
        curves = chunk[(chunk.prop_x == "Temperature") & (chunk.prop_y == "ZT") &
                       (chunk.unit_x == "K") & (chunk.unit_y == "-")]
        counts["temperature_K_zt_curves"] += len(curves)
        rows = []
        for rec in curves.itertuples(index=False):
            formula = "" if pd.isna(rec.composition) else str(rec.composition).replace(" ", "")
            identifier = validated_formula(formula)
            if identifier is None:
                counts["invalid_formula_curves"] += 1
                continue
            try:
                temp, target = json.loads(rec.x), json.loads(rec.y)
                if not isinstance(temp, list) or not isinstance(target, list) or len(temp) != len(target) or not temp:
                    raise ValueError("empty or unequal arrays")
                tx, ty = np.asarray(temp, dtype=float), np.asarray(target, dtype=float)
                if tx.ndim != 1 or ty.ndim != 1:
                    raise ValueError("not one-dimensional")
            except (TypeError, ValueError, json.JSONDecodeError):
                counts["invalid_array_curves"] += 1
                continue
            valid = np.isfinite(tx) & np.isfinite(ty) & (tx > 0) & (ty >= 0)
            counts["invalid_points"] += int((~valid).sum())
            counts["accepted_curves"] += 1
            family, canonical = identifier
            for i in np.flatnonzero(valid):
                rows.append({"formula": formula, "temperature": float(tx[i]), "ZT": float(ty[i]),
                             "system": family, "canonical": canonical, "doi": normalize_doi(rec.DOI),
                             "sid": rec.SID, "sample_id": rec.sample_id, "figure_id": rec.figure_id,
                             "figure_name": rec.figure_name, "point_index": int(i)})
            counts["accepted_points"] += int(valid.sum())
        if rows:
            pd.DataFrame(rows).to_csv(destination, mode="w" if header else "a", index=False, header=header)
            header = False
    if header:
        raise ValueError("No valid ZT points found")
    sha = hashlib.sha256()
    with source.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    report = {"source": str(source.resolve()), "sha256": sha.hexdigest(), "counts": dict(counts),
              "filters": "prop_x=Temperature, prop_y=ZT, unit_x=K, unit_y=-; finite T>0, ZT>=0; strict formula token validation; no interpolation",
              "warning": "Starry is text-mined; theoretical/experimental labels and quality not independently verified. Not guaranteed identical to the 2022 paper's cleaned snapshot."}
    (output / "source_preparation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "dataset" / "starry_full")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "expe_2_starry")
    args = parser.parse_args()
    print(json.dumps(prepare(args.source_dir, args.output), indent=2))
