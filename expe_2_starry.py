#!/usr/bin/env python3
"""ESTM family-holdout ZT comparison with cleaned Starry and SIMD variants.

All models are evaluated on identical ESTM folds. Source transfer excludes
held-out families, canonical compositions and held-out DOI publications.
The SIMD features use family-cross-fitting to avoid in-sample target features.
This is a strict, auditable adaptation, not the paper's exact source snapshot.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from tabpfn import TabPFNRegressor
from threadpoolctl import threadpool_limits

from expe_2 import family_split
from reproduce import ROOT, RunConfig, load_estm, models, sparse_features, tabpfn_slot_features
from simd_descriptor import FamilyDescriptor, cross_fit
from starry_data import normalize_doi, validated_formula


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=ROOT / 'dataset/estm.xlsx')
    p.add_argument('--source', type=Path, default=ROOT / 'results/expe_2_starry_prepared/starry_zt_clean.csv')
    p.add_argument('--weights', type=Path, default=ROOT / 'models/tabpfn-v3-regressor-v3_default.ckpt')
    p.add_argument('--output', type=Path, default=ROOT / 'results/expe_2_starry')
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--folds', type=int, default=3)
    p.add_argument('--simd-k', type=int, default=1)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--max-zt', type=float, default=5.0, help='Explicit source outlier cutoff (not a paper filter)')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(args.data)
    x = sparse_features(frame).astype(np.float32)
    tabpfn_x = tabpfn_slot_features(frame)
    y = frame.ZT.to_numpy(dtype=np.float64)
    groups = frame.system.to_numpy(dtype=str)
    source = pd.read_csv(args.source, dtype={'doi': str}, low_memory=False).fillna({'doi': ''})
    raw_count = len(source)
    source = source.loc[source.ZT <= args.max_zt].reset_index(drop=True)
    source_x = sparse_features(source).astype(np.float32)
    source_y = source.ZT.to_numpy(dtype=np.float64)
    source_groups = source.system.to_numpy(dtype=str)
    source_doi = source.doi.fillna('').map(normalize_doi)
    source_can = source.canonical.fillna('')
    folds = list(family_split(frame, args.folds, args.seed))
    configs = models(RunConfig(args.data, None, args.output, folds=args.folds, seed=args.seed))
    names = {'RidgeReg':'Ridge Regression', 'KNNR':'KNN', 'SVR':'SVR', 'GPR':'GPR', 'FCNN':'FCNN', 'XGB':'XGBoost'}
    config = {'experiment':'expe_2_starry', 'data':str(args.data.resolve()), 'source':str(args.source.resolve()),
              'source_points_before_max_zt':raw_count, 'source_points_after_max_zt':len(source),
              'source_max_zt':args.max_zt, 'source_filter_note':'Conservative outlier cutoff, not verified as paper preprocessing.',
              'split':'ESTM family holdout; source excludes held-out family, canonical composition and nonempty DOI',
              'seed':args.seed, 'folds':args.folds, 'simd_k':args.simd_k,
              'simd':'family-cross-fitted 101 system regression coefficients + 16 temperature-bin ZT statistics; squared-distance anchors; XGBoost squared error',
              'simd_warning':'SIMD-inspired adaptation; cross-fitting and source disjointness differ from official implementation.',
              'tabpfn':'ESTM-only; four ensemble members; full Starry context not used due to resource limits',
              'snapshot_warning':'current Starry export not verified identical to the 2022 cleaned source'}
    (args.output/'config.json').write_text(json.dumps(config,indent=2,ensure_ascii=False),encoding='utf-8')
    rows, predictions, audits, membership = [], [], [], []
    for fold, (train, test) in enumerate(folds):
        test_groups = set(groups[test])
        test_dois = {normalize_doi(v) for v in frame.iloc[test]['reference']} - {''}
        test_canonical = {item[1] for v in frame.iloc[test]['formula'] if (item := validated_formula(v)) is not None}
        family_match = source.system.isin(test_groups).to_numpy()
        doi_match = source_doi.isin(test_dois).to_numpy()
        comp_match = source_can.isin(test_canonical).to_numpy()
        keep = ~(family_match | doi_match | comp_match)
        audit = {'fold':fold,'estm_train':len(train),'estm_test':len(test),
                 'test_families':len(test_groups),'source_total':len(source),
                 'source_matches_test_family':int(family_match.sum()),'source_matches_test_doi':int(doi_match.sum()),
                 'source_matches_test_composition':int(comp_match.sum()),'source_excluded_union':int((~keep).sum()),
                 'source_used':int(keep.sum()),'missing_source_doi':int((source_doi == '').sum()),
                 'test_formulas_canonicalized':sum(validated_formula(v) is not None for v in frame.iloc[test]['formula'])}
        audits.append(audit)
        membership.extend({'fold':fold,'row_id':int(i),'split':'train' if i in train_set else 'test', 'family':groups[i]}
                          for train_set in [set(train)] for i in np.r_[train,test])
        pd.DataFrame(audits).to_csv(args.output/'source_overlap.csv',index=False)
        pd.DataFrame(membership).to_csv(args.output/'fold_membership.csv',index=False)
        print(f"Fold {fold}: ESTM {len(train)} train / {len(test)} test; Starry kept {keep.sum()} / {len(source)}",flush=True)
        sx, sy, sg = source_x[keep], source_y[keep], source_groups[keep]
        variants = [*configs.keys(), 'TabPFN', 'XGB_Starry', 'SIMD_XGB_Starry']
        for key in variants:
            if key == 'TabPFN':
                name='TabPFN 3.5 (ESTM only, 4 members)'
                model=TabPFNRegressor(model_path=str(args.weights.resolve()),device=args.device,n_estimators=4,
                                      fit_mode='fit_preprocessors',ignore_pretraining_limits=True,
                                      random_state=args.seed+fold,show_progress_bar=False)
            elif key in ('XGB_Starry','SIMD_XGB_Starry'):
                name = 'XGBoost + Starry' if key == 'XGB_Starry' else 'SIMD-XGBoost + Starry (cross-fitted)'
                model=clone(configs['XGB'])
            else:
                name=names[key]
                model=clone(configs[key])
                if key=='GPR':
                    model=make_pipeline(StandardScaler(),model.set_params(alpha=1e-6))
            start=time.perf_counter()
            if key in ('XGB_Starry','SIMD_XGB_Starry'):
                train_x=np.vstack([x[train],sx]); train_y=np.r_[y[train],sy]; train_g=np.r_[groups[train],sg]
            else:
                train_x=x[train]; train_y=y[train]; train_g=groups[train]
            test_x=x[test]
            if key == 'TabPFN':
                train_x = tabpfn_x.iloc[train]
                test_x = tabpfn_x.iloc[test]
            with threadpool_limits(limits=args.threads), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                if key=='SIMD_XGB_Starry':
                    simd_train=cross_fit(train_x,train_y,train_g,args.simd_k,args.seed+fold)
                    dictionary=FamilyDescriptor(args.simd_k).fit(train_x,train_y,train_g)
                    test_x=dictionary.transform(x[test],groups[test],use_known=False)
                    train_x=simd_train
                model.fit(train_x,train_y)
                pred=np.asarray(model.predict(test_x),dtype=float).reshape(-1)
            if not np.isfinite(pred).all():
                raise ValueError(f'Non-finite predictions for {name} fold {fold}')
            score={'method':name,'fold':fold,'n_estm_train':len(train),'n_source_train':len(sx) if key in ('XGB_Starry','SIMD_XGB_Starry') else 0,
                   'n_test':len(test),'R2':r2_score(y[test],pred),'MAE':mean_absolute_error(y[test],pred),
                   'seconds':time.perf_counter()-start,'warning_count':len(caught)}
            rows.append(score)
            predictions.extend({'method':name,'fold':fold,'row_id':int(idx),'family':groups[idx],
                                'actual_ZT':float(y[idx]),'predicted_ZT':float(value)} for idx,value in zip(test,pred))
            pd.DataFrame(rows).to_csv(args.output/'fold_metrics.csv',index=False)
            pd.DataFrame(predictions).to_csv(args.output/'oof_predictions.csv',index=False)
            print(f"  {name}: R2={score['R2']:.6f} MAE={score['MAE']:.6f}, {score['seconds']:.1f}s, warnings={len(caught)}",flush=True)
            del model
            gc.collect()
            if args.device.startswith('cuda') and torch.cuda.is_available(): torch.cuda.empty_cache()
    scores=pd.DataFrame(rows)
    summary=scores.groupby('method',sort=False,as_index=False).agg(folds=('fold','size'),
        R2_mean=('R2','mean'),R2_std=('R2',lambda a:a.std(ddof=0)),
        MAE_mean=('MAE','mean'),MAE_std=('MAE',lambda a:a.std(ddof=0)))
    summary.to_csv(args.output/'comparison.csv',index=False)
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
