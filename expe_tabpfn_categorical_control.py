#!/usr/bin/env python3
"""Control experiment: explicit categorical slots versus TabPFN auto-detection."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from tabpfn import TabPFNRegressor

from expe_2 import family_split
from reproduce import ROOT, load_estm, tabpfn_categorical_indices, tabpfn_slot_features

WEIGHTS = ROOT / "models" / "tabpfn-v3-regressor-v3_default.ckpt"
OUTPUT = ROOT / "results" / "tabpfn_categorical_control"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--weights", type=Path, default=WEIGHTS)
    result.add_argument("--output", type=Path, default=OUTPUT)
    result.add_argument("--device", default="cuda")
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--ensemble-size", type=int, default=4)
    return result


def run(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(ROOT / "dataset" / "estm.xlsx")
    x = tabpfn_slot_features(frame, include_fraction=True, max_elements=6)
    y = frame["ZT"].to_numpy(float)
    rows = []
    for fold, (train, test) in enumerate(family_split(frame, 3, args.seed)):
        for mode in ("explicit-category", "auto-detect"):
            model_x = x.copy()
            categorical_indices = tabpfn_categorical_indices(x)
            if mode == "auto-detect":
                for column in [column for column in x if column.startswith("element_")]:
                    model_x[column] = model_x[column].astype("string")
                categorical_indices = None
            model = TabPFNRegressor(
                model_path=str(args.weights.resolve()), device=args.device,
                n_estimators=args.ensemble_size, fit_mode="fit_preprocessors",
                ignore_pretraining_limits=True, random_state=args.seed + fold,
                categorical_features_indices=categorical_indices,
                show_progress_bar=False,
            )
            model.fit(model_x.iloc[train], y[train])
            predicted = np.asarray(model.predict(model_x.iloc[test]), dtype=float)
            rows.append({
                "mode": mode, "fold": fold, "R2": r2_score(y[test], predicted),
                "MAE": mean_absolute_error(y[test], predicted),
                "prediction_std": float(np.std(predicted)),
            })
            del model
            gc.collect()
            print(mode, fold, rows[-1], flush=True)
    scores = pd.DataFrame(rows)
    scores.to_csv(args.output / "fold_metrics.csv", index=False)
    summary = scores.groupby("mode", sort=False).agg(
        R2_mean=("R2", "mean"), R2_std=("R2", lambda values: values.std(ddof=0)),
        MAE_mean=("MAE", "mean"), prediction_std_mean=("prediction_std", "mean"),
    ).reset_index()
    summary.to_csv(args.output / "comparison.csv", index=False)
    (args.output / "config.json").write_text(json.dumps({
        "checkpoint": str(args.weights.resolve()), "representation": "6-slot-fraction",
        "split": "strict material-system holdout", "n_estimators": args.ensemble_size,
    }, indent=2), encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    run(parser().parse_args())
