# SIMD + TabPFN Results Summary

## Scope

This report is generated only from saved computational outputs. Paper reference values are not copied into the result tables. The original-compatible and strict extrapolation protocols are reported separately because they differ in Starry overlap and SIMD target-feature handling.

## Experiment 1

| target                       | method                                            |   R2_original_mean |   MAE_original_mean |   RMSE_original_mean |
|:-----------------------------|:--------------------------------------------------|-------------------:|--------------------:|---------------------:|
| ZT                           | TabPFN 10-slot 3.5 Regression (4-member ensemble) |             0.9189 |              0.0517 |               0.0987 |
| electrical_conductivity(S/m) | CatBoost                                          |             0.6692 |          35694.7193 |          579907.6013 |
| seebeck_coefficient(μV/K)    | XGBoost                                           |             0.9493 |             21.8004 |              46.9877 |
| thermal_conductivity(W/mK)   | TabPFN 10-slot 3.5 Regression (4-member ensemble) |             0.8159 |              0.2505 |               1.3448 |

Experiment 1 uses 5,205 ESTM observations, four targets, and ten model variants. TabPFN receives ten atom-number-sorted element/amount slots, `n_elements`, and numeric temperature; traditional baselines retain the 101-dimensional paper encoding. Missing slots are explicit `__MISSING__`/0 pairs. Electrical and thermal conductivity are additionally scored on the inverse-transformed physical scale.

## Experiments 2 and 3

| protocol            |   experiment_2_best_R2 | experiment_2_best_method   |   global_screening_best_F1 | global_screening_best_F1_method   |   global_screening_best_precision |   global_screening_best_recall |   global_screening_best_F1_PR_AUC |   global_screening_best_PR_AUC | global_screening_best_PR_AUC_method   |   global_screening_best_PR_AUC_F1 |
|:--------------------|-----------------------:|:---------------------------|---------------------------:|:----------------------------------|----------------------------------:|-------------------------------:|----------------------------------:|-------------------------------:|:--------------------------------------|----------------------------------:|
| strict              |                 0.4110 | XGBoost + Starry           |                     0.0417 | LightGBM                          |                            0.2500 |                         0.0227 |                            0.0486 |                         0.1839 | SIMD-XGBoost + Starry (cross-fitted)  |                            0.0000 |
| original-compatible |                 0.7272 | XGBd Starry merged         |                     0.6471 | XGBd Starry merged                |                            0.9167 |                         0.5000 |                            0.6258 |                         0.6258 | XGBd Starry merged                    |                            0.6471 |

The strict protocol removes held-out material systems, canonical compositions, and DOI-overlapping Starry rows. Original-compatible results retain the public SIMD script's source-overlap behavior. Screening results must be interpreted with both fixed-threshold F1 and continuous-score PR-AUC: a model can rank high-ZT materials reasonably while missing a fixed physical threshold because of regression calibration.

## Experiment 4

| method                      |   candidates |   predicted_ZT_min |   predicted_ZT_max |   negative_prediction_count |   top_10_percent_size_300k | most_frequent_dopant_top_300k   |   top_300k_frequency |   ag_max_predicted_ZT |   ti_max_predicted_ZT |
|:----------------------------|-------------:|-------------------:|-------------------:|----------------------------:|---------------------------:|:--------------------------------|---------------------:|----------------------:|----------------------:|
| XGBoost ESTM only           |       110000 |             0.2046 |             1.4055 |                           0 |                       1000 | I                               |                   98 |                1.0379 |                1.0267 |
| XGBd paper-code-style       |       110000 |            -0.0005 |             1.4980 |                           3 |                       1000 | C                               |                  100 |                1.1260 |                1.1017 |
| SXGBd paper-code-style      |       110000 |            -0.1684 |             1.3211 |                         417 |                       1000 | I                               |                   99 |                1.1853 |                1.0109 |
| TabPFN 10-slot ESTM only    |       110000 |             0.0774 |             1.1279 |                           0 |                       1000 | Er                              |                  100 |                0.8099 |                0.7870 |
| TabPFN 10-slot + Starry KNN |       110000 |             0.1382 |             1.3256 |                           0 |                       1000 | Zn                              |                  100 |                1.3256 |                0.9002 |

Experiment 4 contains 10,000 nominal compositions and 110,000 material-temperature records per method. Negative predictions, model agreement, and Top-10% composition overlap are recorded because virtual-search rankings are model-conditional and do not establish synthesizeability.

## Representation Analysis

| representation    |   folds |   dimensions |   MAE_mean |   MAE_std |   RMSE_mean |   RMSE_std |   R2_mean |   R2_std |
|:------------------|--------:|-------------:|-----------:|----------:|------------:|-----------:|----------:|---------:|
| sparse            |       3 |          101 |     0.3255 |    0.0726 |      0.6250 |     0.3533 |   -3.9832 |   5.4605 |
| simd_cross_fitted |       3 |          218 |     0.2772 |    0.0555 |      0.4078 |     0.1174 |   -0.4481 |   0.5847 |
| tabpfn_slot_oof   |       3 |         1024 |     0.2126 |    0.0232 |      0.2955 |     0.0430 |    0.2597 |   0.0855 |

TabPFN embeddings are 1024-dimensional and generated with inner out-of-fold contexts for outer-training rows. PCA/UMAP and the Ridge probe are fitted only on outer-training representations. The TabPFN probe result is a representation-comparison result, not the direct TabPFN regressor score.

## Literature Validation Status

No independent Ag/Ti experimental holdout points are available in the current repository. DOI matches found in Starry are explicitly classified as training-source evidence and are ineligible as independent validation. Predicted candidates must remain labeled as promising candidates until a separate DOI-, composition-, concentration-, temperature-, and digitization-audited literature table is supplied.

## Primary Limitations

- The current Starry export is not verified identical to the paper's 2022 cleaned snapshot.
- The conservative `ZT <= 5` source filter is a local quality-control decision, not a verified author rule.
- Original-compatible and strict protocols answer different leakage and leakage-control questions and should not be merged into one headline score.
- Virtual candidates are syntactically valid but are not chemically or experimentally guaranteed to be synthesizable.
- `tabpfn-extensions 0.7.0` cannot be imported with the installed scikit-learn 1.10 internal dataframe API; the documented equivalent public `get_embeddings` OOF workflow is used.
