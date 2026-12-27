#!/usr/bin/env python3
"""Audit literature-ready Ag/Ti candidate claims without fabricating validation data."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from reproduce import ROOT, load_estm
from starry_data import normalize_doi

EXP4 = ROOT / "results" / "expe_4"
PAPERS = ROOT / "dataset" / "starry_full" / "ThermoelectricMaterials_papers.csv"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
ESTM = ROOT / "dataset" / "estm.xlsx"
OUTPUT = ROOT / "results" / "literature_validation"
PAPER_REFERENCES = [
    {"candidate_dopant": "Ag", "paper_reference": "Lee et al. (2010), paper reference 41",
     "status": "citation_available_from_manuscript; values_not_digitized_locally"},
    {"candidate_dopant": "Ag", "paper_reference": "Cao et al. (2019), paper reference 42",
     "status": "citation_available_from_manuscript; values_not_digitized_locally"},
    {"candidate_dopant": "Ti", "paper_reference": "Feng et al. (2021), paper reference 43",
     "status": "citation_available_from_manuscript; values_not_digitized_locally"},
]


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--exp4", type=Path, default=EXP4)
    result.add_argument("--papers", type=Path, default=PAPERS)
    result.add_argument("--source", type=Path, default=SOURCE)
    result.add_argument("--estm", type=Path, default=ESTM)
    result.add_argument("--output", type=Path, default=OUTPUT)
    return result


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    predictions = pd.read_csv(args.exp4 / "virtual_dopant_predictions.csv")
    papers = pd.read_csv(args.papers, low_memory=False)
    papers["doi_norm"] = papers["DOI"].map(normalize_doi)
    source = pd.read_csv(args.source, low_memory=False).fillna({"doi": ""})
    source["doi_norm"] = source["doi"].map(normalize_doi)
    estm = load_estm(args.estm)
    estm_dois = {normalize_doi(value) for value in estm["reference"]} - {""}
    source_dois = set(source["doi_norm"]) - {""}

    candidate_rows = []
    for path in sorted(args.exp4.glob("top_100_300k_*.csv")):
        top = pd.read_csv(path)
        selected = top[top["dopant"].isin(("Ag", "Ti"))].copy()
        selected["ranking_file"] = path.name
        candidate_rows.append(selected)
    candidates = pd.concat(candidate_rows, ignore_index=True) if candidate_rows else pd.DataFrame()
    candidates = candidates.drop_duplicates(["method", "dopant", "concentration"]).copy()
    candidates["validation_status"] = "promising_candidate; independent_experimental_validation_not_supplied"
    candidates.to_csv(args.output / "candidate_literature_queue.csv", index=False)

    literature_matches = []
    for dopant in ("Ag", "Ti"):
        pattern = re.compile(rf"^Bi0(?:\.5)?Sb1(?:\.5)?Te3{dopant}", re.IGNORECASE)
        observed = source[source["formula"].astype(str).map(lambda value: bool(pattern.search(value)))].copy()
        if observed.empty:
            continue
        for doi, subset in observed.groupby("doi_norm", sort=False):
            metadata = papers[papers["doi_norm"] == doi]
            literature_matches.append({
                "candidate_dopant": dopant,
                "doi": doi,
                "title": str(metadata.iloc[0]["title"]) if len(metadata) else "",
                "publication_year": str(metadata.iloc[0]["issued"])[:20] if len(metadata) else "",
                "source_rows": len(subset),
                "unique_formulas": int(subset["formula"].nunique()),
                "temperature_min": float(subset["temperature"].min()),
                "temperature_max": float(subset["temperature"].max()),
                "observed_ZT_min": float(subset["ZT"].min()),
                "observed_ZT_max": float(subset["ZT"].max()),
                "present_in_starry_training": doi in source_dois,
                "present_in_estm": doi in estm_dois,
                "independent_validation_eligible": False,
                "reason": "Observed values originate from the current Starry source used in this project and are training/auxiliary data, not an independent holdout.",
            })
    matched = pd.DataFrame(literature_matches)
    matched.to_csv(args.output / "training_source_literature_matches.csv", index=False)
    pd.DataFrame(PAPER_REFERENCES).to_csv(args.output / "paper_reference_validation_queue.csv", index=False)

    status = []
    for method, subset in predictions[predictions["dopant"].isin(("Ag", "Ti"))].groupby("method", sort=False):
        top100 = pd.read_csv(args.exp4 / f"top_100_300k_{method.lower().replace(' ', '_').replace('.', '')}.csv")
        for dopant in ("Ag", "Ti"):
            selected = top100[top100["dopant"] == dopant]
            status.append({
                "method": method,
                "dopant": dopant,
                "top100_candidate_count": len(selected),
                "best_predicted_ZT_300K": float(selected["predicted_ZT"].max()) if len(selected) else float("nan"),
                "independent_literature_points": 0,
                "validation_status": "promising_candidate_only",
            })
    status_frame = pd.DataFrame(status)
    status_frame.to_csv(args.output / "validation_status_summary.csv", index=False)

    metadata = {
        "purpose": "Identify validation-ready candidates and prevent training-source papers from being presented as independent validation.",
        "candidate_queue_rows": len(candidates),
        "training_source_match_rows": len(matched),
        "independent_literature_points": 0,
        "warning": "No independent Ag/Ti curve values were supplied. The paper citations are queued but not converted into validation numbers.",
        "required_next_input": "A separate literature extraction CSV with DOI, host composition, dopant, concentration, temperature, experimental ZT, digitization source, and source-holdout flag.",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(status_frame.to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
