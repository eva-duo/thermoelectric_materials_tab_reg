#!/usr/bin/env python3
"""ESTM-only xRFM paper-fold material extrapolation."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".external" / "xRFM"))
from xrfm import xRFM  # noqa: E402

from expe_2_official_reproduction import make_dataset, paper_folds, read_rows  # noqa: E402

OFFICIAL = ROOT / ".external" / "SIMD"


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--estm", type=Path, default=OFFICIAL / "dataset/estm.xlsx")
    result.add_argument("--output", type=Path, default=ROOT / "results/expe_2_xrfm_estm_only")
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--validation-ratio", type=float, default=0.2)
    result.add_argument("--max-leaf-size", type=int, default=60000)
    result.add_argument("--iters", type=int, default=3)
    result.add_argument("--device", default="cuda")
    return result


def main() -> None:
    args = parser().parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    target = make_dataset(*read_rows(args.estm, source=False))
    metadata = {
        "task": "ESTM-only xRFM material-family extrapolation",
        "representation": "101 sparse elemental amounts plus temperature",
        "starry_used": False,
        "rows": len(target.data),
        "fold_rule": "official pristine-material family folds",
        "validation": "random row split inside each ESTM training fold only",
        "validation_ratio": args.validation_ratio,
        "folds": args.folds,
        "seed": args.seed,
        "max_leaf_size": args.max_leaf_size,
        "iters": args.iters,
        "kernel": "l2",
        "tuning_metric": "mse",
    }
    (args.output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    rfm_params = {
        "model": {
            "kernel": "l2", "bandwidth": 10.0, "exponent": 1.0,
            "norm_p": 2.0, "diag": False, "bandwidth_mode": "constant",
        },
        "fit": {
            "solver": "solve", "reg": 1e-3, "iters": args.iters,
            "early_stop_rfm": True, "verbose": False,
        },
    }
    rows = []
    predictions = []
    for fold, (train, test) in enumerate(paper_folds(target, args.folds, args.seed)):
        x_all = np.asarray(train.x(), dtype=np.float32)
        y_all = np.asarray(train.y(), dtype=np.float32).reshape(-1, 1)
        indices = np.arange(len(y_all))
        fit_indices, val_indices = train_test_split(
            indices, test_size=args.validation_ratio, random_state=args.seed + fold
        )
        scaler = StandardScaler().fit(x_all[fit_indices])
        device = torch.device(args.device)
        x_train = torch.tensor(scaler.transform(x_all[fit_indices]), dtype=torch.float32, device=device)
        y_train = torch.tensor(y_all[fit_indices], dtype=torch.float32, device=device)
        x_val = torch.tensor(scaler.transform(x_all[val_indices]), dtype=torch.float32, device=device)
        y_val = torch.tensor(y_all[val_indices], dtype=torch.float32, device=device)
        x_test = torch.tensor(scaler.transform(test.x()), dtype=torch.float32, device=device)
        actual = test.y().reshape(-1)

        model = xRFM(
            rfm_params=rfm_params,
            device=device,
            max_leaf_size=args.max_leaf_size,
            tuning_metric="mse",
            split_method="top_vector_agop_on_subset",
        )
        start = time.perf_counter()
        model.fit(x_train, y_train, x_val, y_val)
        prediction = model.predict(x_test)
        if hasattr(prediction, "detach"):
            prediction = prediction.detach().cpu()
        predicted = np.asarray(prediction).reshape(-1)
        elapsed = time.perf_counter() - start
        mse = mean_squared_error(actual, predicted)
        values = {"R2": r2_score(actual, predicted), "MSE": mse,
                  "RMSE": mse**0.5, "MAE": mean_absolute_error(actual, predicted)}
        rows.append({"fold": fold, "n_train": len(fit_indices),
                     "n_validation": len(val_indices), "n_test": len(test.data),
                     "seconds": elapsed, **values})
        predictions.extend({
            "fold": fold, "formula": row.form, "temperature": row.temp,
            "actual_ZT": float(actual[index]), "predicted_ZT": float(predicted[index]),
        } for index, row in enumerate(test.data))
        import pandas as pd
        pd.DataFrame(rows).to_csv(args.output / "fold_metrics.csv", index=False)
        pd.DataFrame(predictions).to_csv(args.output / "oof_predictions.csv", index=False)
        print(f"fold={fold} R2={values['R2']:.6f} RMSE={values['RMSE']:.6f} "
              f"MAE={values['MAE']:.6f} seconds={elapsed:.1f}", flush=True)

    import pandas as pd
    summary = pd.DataFrame(rows).agg({
        metric: ["mean", lambda values: values.std(ddof=0)]
        for metric in ("R2", "MSE", "RMSE", "MAE")
    })
    summary.to_csv(args.output / "comparison.csv")
    print(summary, flush=True)


if __name__ == "__main__":
    main()
