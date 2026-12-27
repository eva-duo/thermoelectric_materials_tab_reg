#!/usr/bin/env python3
"""Paper-code-style ESTM family extrapolation with current Starrydata export.

This intentionally follows the public SIMD repository's protocol: legacy
random family folds, merge all cleaned Starry ZT data without held-out-family
exclusion, direct in-family target-derived descriptors for training rows, and
XGBoost reg:squaredlogerror. It is an implementation benchmark, NOT a leakage-
controlled evaluation and NOT an exact reproduction of the unavailable 2022
cleaned Starry snapshot.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import scale
from xgboost import XGBRegressor

from reproduce import ELEMENTS, ELEMENT_INDEX, load_estm, pristine_formula, sparse_features
from starry_data import normalize_doi

ROOT = Path(__file__).resolve().parent


def paper_folds(frame: pd.DataFrame, n_splits: int, seed: int):
    groups = list(dict.fromkeys(frame["system"].astype(str)))
    np.random.seed(seed)
    parts = np.array_split(np.random.permutation(len(groups)), n_splits)
    fold_ids = {groups[index]: fold for fold, part in enumerate(parts) for index in part}
    assignments = frame["system"].astype(str).map(fold_ids).to_numpy()
    for fold in range(n_splits):
        yield np.flatnonzero(assignments != fold), np.flatnonzero(assignments == fold)


def official_anchor(system: str, attributes: np.ndarray) -> np.ndarray:
    from reproduce import formula_ratios
    members = formula_ratios(system)
    numbers = np.asarray([amount for amount in members.values()], dtype=float)
    matrix = np.asarray([attributes[ELEMENT_INDEX[element] - 1] for element in members])
    return np.concatenate((np.average(matrix, axis=0, weights=numbers), matrix.std(axis=0),
                           matrix.max(axis=0), matrix.min(axis=0)))


def make_simd(train_x, train_y, train_groups, train_formulas, test_x, test_groups, test_formulas,
              dictionary_attributes, query_attributes):
    systems = list(dict.fromkeys(map(str, train_groups)))
    vectors, stats, anchors = [], [], []
    train_groups = np.asarray(train_groups).astype(str)
    for system in systems:
        indices = np.flatnonzero(train_groups == system)
        matrix, target = train_x[indices], train_y[indices]
        try:
            vector = np.linalg.lstsq(matrix, target, rcond=-1)[0]
        except np.linalg.LinAlgError:
            vector = np.zeros(matrix.shape[1])
        bins = (matrix[:, -1] < 300,
                (matrix[:, -1] >= 300) & (matrix[:, -1] < 600),
                (matrix[:, -1] >= 600) & (matrix[:, -1] < 800),
                matrix[:, -1] >= 800)
        target_stats = []
        for mask in bins:
            values = target[mask]
            target_stats.extend([values.mean(), values.std(), values.min(), values.max()] if len(values) else [0.] * 4)
        vectors.append(vector)
        stats.append(target_stats)
        anchors.append(official_anchor(system, dictionary_attributes))
    vectors = scale(np.vstack(vectors))
    descriptors = np.hstack((vectors, np.asarray(stats)))
    # Match the checked-in implementation: dictionary atom attributes are
    # standardized, whereas query-family attributes are left unscaled.
    anchor_matrix = np.vstack(anchors)
    lookup = {group: index for index, group in enumerate(systems)}

    def transform(original, groups, formulas):
        out = np.empty((len(original), 218), dtype=float)
        for i, (group, formula) in enumerate(zip(groups, formulas)):
            group = str(group)
            if group in lookup:
                descriptor = descriptors[lookup[group]]
            else:
                query = official_anchor(pristine_formula(str(formula)), query_attributes)
                # Preserve the public repo's source/query attribute-scaling asymmetry.
                dist = ((anchor_matrix - query) ** 2).sum(axis=1) + 1e-6
                nearest = int(np.argmin(dist))
                descriptor = descriptors[nearest]
            out[i] = np.concatenate((original[i], descriptor))
        return out
    return transform(train_x, train_groups, train_formulas), transform(test_x, test_groups, test_formulas), len(systems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'dataset/estm.xlsx')
    parser.add_argument('--source', type=Path, default=ROOT / 'results/expe_2_starry_prepared/starry_zt_clean.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/expe_2_starry_paper_style')
    parser.add_argument('--folds', type=int, default=3)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--max-zt', type=float, default=None,
                        help='Optional non-paper source outlier cap; default keeps all accepted Starry points')
    parser.add_argument('--xgb-estimators', type=int, default=700)
    parser.add_argument('--xgb-depth', type=int, default=7)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    estm = load_estm(args.data)
    x = sparse_features(estm)
    y = estm.ZT.to_numpy(float)
    source = pd.read_csv(args.source, low_memory=False)
    if args.max_zt is not None:
        source = source.loc[source.ZT <= args.max_zt].reset_index(drop=True)
    sx = sparse_features(source)
    sy = source.ZT.to_numpy(float)
    source_groups = source.system.astype(str).to_numpy()
    source_formulas = source.formula.astype(str).to_numpy()
    xgb_params = dict(max_depth=args.xgb_depth, n_estimators=args.xgb_estimators,
                      objective='reg:squaredlogerror', n_jobs=-1)
    # Match the official estimator's library-default learning rate, not the current baseline's 0.1.
    from reproduce import atomic_attributes
    attributes = atomic_attributes()
    dictionary_attributes = scale(attributes, axis=0)
    metadata = {'experiment':'Expe_2 paper-code-style', 'source_points':len(source),
                'source_families':int(pd.Series(source_groups).nunique()),
                'source_max_zt':args.max_zt, 'fold_rule':'legacy NumPy permutation of family encounter order',
                'source_overlap':'unrestricted Starry/ESTM family and DOI overlap, like public script',
                'simd_training':'official direct known-family descriptors, includes in-family ZT-derived features',
                'simd_features':'101 original + 101 standardized least-squares + 16 temperature-bin statistics',
                'xgb_params':xgb_params,
                'warning':'Current Starry snapshot and preprocessing differ from 2022 source; score is not a clean generalization estimate.'}
    (args.output/'config.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    rows, predictions = [], []
    for fold,(train,test) in enumerate(paper_folds(estm,args.folds,args.seed)):
        train_x=np.vstack((x[train],sx)); train_y=np.r_[y[train],sy]
        train_groups=np.r_[estm.system.iloc[train].astype(str).to_numpy(),source_groups]
        train_formulas=np.r_[estm.formula.iloc[train].astype(str).to_numpy(),source_formulas]
        test_groups=estm.system.iloc[test].astype(str).to_numpy()
        test_formulas=estm.formula.iloc[test].astype(str).to_numpy()
        variants=[('XGB ESTM only',x[train],y[train],x[test]),
                  ('XGBd Starry merged',train_x,train_y,x[test])]
        # Dictionary family anchors use scaled atomic attributes; query anchors
        # retain raw attributes as in the repository's original set_sys_info.
        ztrain,ztest,ngroups=make_simd(train_x,train_y,train_groups,train_formulas,
                          x[test],test_groups,test_formulas,
                          dictionary_attributes,attributes)
        variants.append(('SXGBd paper-code-style',ztrain,train_y,ztest))
        for name,fit_x,fit_y,predict_x in variants:
            model=XGBRegressor(**xgb_params)
            start=time.perf_counter()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                model.fit(fit_x,fit_y)
                pred=np.asarray(model.predict(predict_x),dtype=float)
            score={'method':name,'fold':fold,'n_estm_train':len(train),'n_source_train':0 if name=='XGB ESTM only' else len(source),
                   'simd_dictionary_families':ngroups if name.startswith('SXGBd') else 0,
                   'n_test':len(test),'R2':r2_score(y[test],pred),'MAE':mean_absolute_error(y[test],pred),
                   'seconds':time.perf_counter()-start,'warnings':len(caught)}
            rows.append(score)
            predictions.extend({'method':name,'fold':fold,'row_id':int(index),'family':str(estm.system.iloc[index]),
                                'actual_ZT':float(y[index]),'predicted_ZT':float(value)}
                               for index,value in zip(test,pred))
            pd.DataFrame(rows).to_csv(args.output/'fold_metrics.csv',index=False)
            pd.DataFrame(predictions).to_csv(args.output/'oof_predictions.csv',index=False)
            print(f"{name} fold={fold}: R2={score['R2']:.6f}, MAE={score['MAE']:.6f}, families={ngroups}",flush=True)
    result=pd.DataFrame(rows).groupby('method',sort=False,as_index=False).agg(
        folds=('fold','size'),R2_mean=('R2','mean'),R2_std=('R2',lambda a:a.std(ddof=0)),
        MAE_mean=('MAE','mean'),MAE_std=('MAE',lambda a:a.std(ddof=0)))
    result.to_csv(args.output/'comparison.csv',index=False)
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
