#!/usr/bin/env python3
"""ESTM-only xRFM HPO family extrapolation on official paper folds."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from pytabkit import XRFM_HPO_Regressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".external" / "xRFM"))
from expe_2_official_reproduction import make_dataset, paper_folds, read_rows  # noqa: E402

OFFICIAL = ROOT / ".external" / "SIMD"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=OFFICIAL / "dataset/estm.xlsx")
    result.add_argument("--source", type=Path, default=None,
                        help="Optional Starry CSV; merges it with each ESTM training fold")
    result.add_argument("--output", type=Path, default=ROOT / "results/expe_2_xrfm_hpo_estm_only")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--max-folds", type=int, default=None)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--n-hyperopt-steps", type=int, default=20)
    result.add_argument("--time-limit-s", type=float, default=None)
    return result


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = make_dataset(*read_rows(args.estm, source=False))
    source = make_dataset(*read_rows(args.source, source=True)) if args.source else None
    splits = list(paper_folds(target, args.folds, args.seed))
    if args.max_folds is not None:
        splits = splits[:args.max_folds]
    metadata = {
        "task": "ESTM-only xRFM HPO material-family extrapolation",
        "representation": "101 sparse elemental amounts plus temperature",
        "starry_used": source is not None,
        "source_rows": len(source.data) if source is not None else 0,
        "fold_rule": "official pristine material-group folds",
        "n_hyperopt_steps": args.n_hyperopt_steps,
        "time_limit_s": args.time_limit_s,
        "validation": "XRFM_HPO internal held-out validation within training fold only",
        "seed": args.seed,
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    rows, predictions = [], []
    for fold, (train, test) in enumerate(splits):
        model = XRFM_HPO_Regressor(
            device="cuda", random_state=args.seed + fold, n_cv=1, n_refit=0,
            val_fraction=0.2, n_hyperopt_steps=args.n_hyperopt_steps,
            val_metric_name="rmse", time_limit_s=args.time_limit_s,
        )
        if source is not None:
            x_train = np.vstack((np.asarray(train.x(), dtype=np.float32),
                                 np.asarray(source.x(), dtype=np.float32)))
            y_train = np.concatenate((train.y().reshape(-1), source.y().reshape(-1)))
        else:
            x_train = np.asarray(train.x(), dtype=np.float32)
            y_train = train.y().reshape(-1)
        x_test, actual = np.asarray(test.x(), dtype=np.float32), test.y().reshape(-1)
        start = time.perf_counter()
        model.fit(x_train, y_train)
        predicted = np.asarray(model.predict(x_test), dtype=float).reshape(-1)
        elapsed = time.perf_counter() - start
        mse = mean_squared_error(actual, predicted)
        values = {"R2": r2_score(actual, predicted), "MSE": mse,
                  "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}
        rows.append({"fold": fold, "n_train": len(train.data), "n_test": len(test.data),
                     "seconds": elapsed, **values})
        predictions.extend({
            "fold": fold, "formula": row.form, "temperature": row.temp,
            "actual_ZT": float(actual[index]), "predicted_ZT": float(predicted[index]),
        } for index, row in enumerate(test.data))
        pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"fold={fold} R2={values['R2']:.6f} RMSE={values['RMSE']:.6f} "
              f"MAE={values['MAE']:.6f} seconds={elapsed:.1f}", flush=True)
    summary = pd.DataFrame(rows).agg({
        metric: ["mean", lambda values: values.std(ddof=0)]
        for metric in ("R2", "MSE", "RMSE", "MAE")
    })
    summary.to_csv(args.output / "comparison.csv")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
