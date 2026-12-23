#!/usr/bin/env python3
"""Exploratory classification ablation for high-ZT screening.

This is not the protocol-compliant Experiment 3 pipeline. The primary
Experiment 3 in expe_3.py applies fixed ZT thresholds to Experiment 2
regression OOF predictions without retraining. This script is retained only to
study direct and stacked TabPFNClassifier behavior under a separate setting.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from tabpfn import TabPFNClassifier, TabPFNRegressor

from expe_2_starry_paper import paper_folds
from reproduce import load_estm, sparse_features

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "estm.xlsx"
SOURCE = ROOT / "results" / "expe_2_starry_prepared" / "starry_zt_clean.csv"
WEIGHTS = ROOT / "models" / "tabpfn_3_5" / "tabpfn-v3.5-20260909.safetensors"
OUTPUT = ROOT / "results" / "expe_3_tabpfn"

TASKS = [
    ("ZT >= 1.5", 1.5, None, None),
    ("290 <= T <= 310, ZT >= 0.5", 0.5, 290.0, 310.0),
    ("300 <= T <= 600, ZT >= 0.8", 0.8, 300.0, 600.0),
    ("T >= 600, ZT >= 1.5", 1.5, 600.0, None),
]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--source', type=Path, default=SOURCE)
    p.add_argument('--weights', type=Path, default=WEIGHTS)
    p.add_argument('--output', type=Path, default=OUTPUT)
    p.add_argument('--device', default='cuda')
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--context-limit', type=int, default=3564)
    p.add_argument('--source-limit', type=int, default=5000)
    p.add_argument('--ensemble-size', type=int, default=4)
    p.add_argument('--max-zt', type=float, default=5.0)
    return p


def balanced_indices(y: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    y = np.asarray(y, dtype=int)
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    if len(pos) == 0 or len(neg) == 0:
        if len(pos) + len(neg) <= limit:
            return np.arange(len(y))
        return rng.choice(len(y), size=limit, replace=False)
    npos = min(len(pos), limit // 2)
    nneg = min(len(neg), limit - npos)
    npos = min(npos, limit - nneg)
    selected = []
    if npos:
        selected.extend(rng.choice(pos, size=npos, replace=False).tolist())
    if nneg:
        selected.extend(rng.choice(neg, size=nneg, replace=False).tolist())
    return np.asarray(selected, dtype=int)


def build_context(estm_x, estm_y, estm_z, source_x, source_z, threshold, limit, source_limit, rng):
    estm_label = (estm_y >= threshold).astype(np.int64)
    estm_idx = balanced_indices(estm_label, min(limit, len(estm_x)), rng)
    cx = [estm_x[estm_idx]]
    cy = [estm_label[estm_idx]]
    cz = [estm_z[estm_idx]]

    if source_x is not None:
        source_label = (source_z >= threshold).astype(np.int64)
        source_idx = balanced_indices(source_label, min(source_limit, len(source_x)), rng)
        cx.append(source_x[source_idx])
        cy.append(source_label[source_idx])
        cz.append(source_z[source_idx])

    context_x = np.vstack(cx)
    context_y = np.concatenate(cy)
    context_z = np.concatenate(cz)
    if len(context_x) > limit + source_limit:
        overall = balanced_indices(context_y, limit + source_limit, rng)
        context_x = context_x[overall]
        context_y = context_y[overall]
        context_z = context_z[overall]
    return (context_x.astype(np.float32), context_y.astype(np.int64),
            context_z.astype(np.float32))


def metrics(actual, predicted):
    actual = np.asarray(actual, dtype=bool)
    predicted = np.asarray(predicted, dtype=bool)
    tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[False, True]).ravel()
    return {
        'precision': precision_score(actual, predicted, zero_division=0),
        'recall': recall_score(actual, predicted, zero_division=0),
        'f1': f1_score(actual, predicted, zero_division=0),
        'TP': int(tp), 'FP': int(fp), 'FN': int(fn), 'TN': int(tn),
    }


def fit_classifier(args, x_context, y_context, x_test, seed):
    model = TabPFNClassifier(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=args.ensemble_size, fit_mode='fit_preprocessors',
        ignore_pretraining_limits=True, random_state=seed,
        balance_probabilities=False,
        show_progress_bar=False,
    )
    model.fit(x_context, y_context)
    return np.asarray(model.predict(x_test), dtype=np.int64)


def fit_stacked(args, x_context, y_context, z_context, x_test, seed):
    regressor = TabPFNRegressor(
        model_path=str(args.weights.resolve()), device=args.device,
        n_estimators=1, fit_mode='fit_preprocessors',
        ignore_pretraining_limits=True, random_state=seed,
        show_progress_bar=False,
    )
    regressor.fit(x_context, z_context)
    context_z = np.asarray(regressor.predict(x_context), dtype=np.float32).reshape(-1)
    test_z = np.asarray(regressor.predict(x_test), dtype=np.float32).reshape(-1)
    stacked_context = np.column_stack([x_context, context_z])
    stacked_test = np.column_stack([x_test, test_z])
    prediction = fit_classifier(args, stacked_context, y_context, stacked_test, seed)
    del regressor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return prediction


def run(args):
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(args.data)
    x = sparse_features(frame).astype(np.float32)
    zt = frame.ZT.to_numpy(dtype=np.float64)
    splits = list(paper_folds(frame, args.folds, args.seed))

    source = pd.read_csv(args.source, low_memory=False)
    source = source.loc[source.ZT <= args.max_zt].reset_index(drop=True)
    sx = sparse_features(source).astype(np.float32)
    sz = source.ZT.to_numpy(dtype=np.float64)

    metadata = {
        'experiment': 'Expe_3b',
        'task': 'Direct TabPFNClassifier and TabPFN regression-to-classifier screening',
        'fold_rule': 'legacy official-style ESTM pristine-family three folds',
        'source_points': len(source),
        'source_max_zt': args.max_zt,
        'estm_context_limit': args.context_limit,
        'source_context_limit': args.source_limit,
        'classifier_n_estimators': args.ensemble_size,
        'device': args.device,
        'important': 'Direct classification predicts class labels; no thresholding of TabPFN regression predictions is used.',
    }
    (args.output/'config.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')

    oof_rows, fold_rows, pooled_rows = [], [], []
    for fold, (train, test) in enumerate(splits):
        print(f"Fold {fold}: {len(train)} ESTM train, {len(test)} ESTM test", flush=True)
        for task_name, threshold, temp_min, temp_max in TASKS:
            mask = np.ones(len(test), dtype=bool)
            temperatures = frame.iloc[test].temperature.to_numpy(dtype=float)
            if temp_min is not None:
                mask &= temperatures >= temp_min
            if temp_max is not None:
                mask &= temperatures <= temp_max
            test_indices = test[mask]
            if len(test_indices) == 0:
                continue

            truth = (zt[test_indices] >= threshold).astype(np.int64)
            start_time = time.perf_counter()

            # Direct classifier: ESTM only
            rng = np.random.default_rng(args.seed + fold)
            cx, cy, cz = build_context(x[train], zt[train], zt[train],
                                       None, None, threshold,
                                       args.context_limit, 0, rng)
            pred_direct_estm = fit_classifier(args, cx, cy, x[test_indices], args.seed + fold)

            # Stacked regressor -> classifier: ESTM only
            pred_stack_estm = fit_stacked(args, cx, cy, cz,
                                          x[test_indices], args.seed + fold)

            # Direct classifier: ESTM + Starry source subset
            rng = np.random.default_rng(args.seed + 100 + fold)
            cx_s, cy_s, cz_s = build_context(x[train], zt[train], zt[train],
                                             sx, sz, threshold,
                                             args.context_limit, args.source_limit, rng)
            pred_direct_star = fit_classifier(args, cx_s, cy_s, x[test_indices], args.seed + fold)

            # Stacked regressor -> classifier: ESTM + Starry source subset
            pred_stack_star = fit_stacked(args, cx_s, cy_s, cz_s,
                                          x[test_indices], args.seed + fold)

            elapsed = time.perf_counter() - start_time

            variants = {
                'TabPFN Classifier ESTM only': pred_direct_estm,
                'TabPFN Regressor->Classifier ESTM only': pred_stack_estm,
                'TabPFN Classifier ESTM+Starry': pred_direct_star,
                'TabPFN Regressor->Classifier ESTM+Starry': pred_stack_star,
            }

            for name, predicted in variants.items():
                metric = metrics(truth, predicted)
                fold_rows.append({'task': task_name, 'method': name, 'fold': fold,
                                  'threshold': threshold, **metric, 'seconds': elapsed})
                oof_rows.extend({'task': task_name, 'method': name, 'fold': fold,
                                 'row_id': int(index), 'actual_ZT': float(zt[index]),
                                 'actual_label': int(zt[index] >= threshold),
                                 'predicted_label': int(label)}
                                for index, label in zip(test_indices, predicted))

    pd.DataFrame(oof_rows).to_csv(args.output/'oof_predictions.csv', index=False)
    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(args.output/'fold_metrics.csv', index=False)

    pooled = []
    for (task_name, method), group in fold_frame.groupby(['task', 'method'], sort=False):
        method_oof = pd.DataFrame([r for r in oof_rows if r['task'] == task_name and r['method'] == method])
        metric = metrics(method_oof.actual_label.to_numpy(), method_oof.predicted_label.to_numpy())
        pooled.append({'task': task_name, 'method': method, **metric})
    pooled_frame = pd.DataFrame(pooled)
    pooled_frame.to_csv(args.output/'pooled_metrics.csv', index=False)

    summary = fold_frame.groupby(['task', 'method'], sort=False).agg(
        folds=('fold', 'size'), precision_mean=('precision', 'mean'), precision_std=('precision', lambda s: s.std(ddof=0)),
        recall_mean=('recall', 'mean'), recall_std=('recall', lambda s: s.std(ddof=0)),
        f1_mean=('f1', 'mean'), f1_std=('f1', lambda s: s.std(ddof=0)),
    ).reset_index()
    summary.to_csv(args.output/'fold_summary.csv', index=False)
    print(summary.to_string(index=False))


if __name__ == '__main__':
    run(parser().parse_args())
