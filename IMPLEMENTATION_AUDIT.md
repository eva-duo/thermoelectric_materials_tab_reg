# SIMD + TabPFN Implementation Audit

Audit date: 2026-12-23

## Executive conclusion

The current repository contains valid local data, runnable TabPFN code, and complete row-level predictions for several sub-experiments. However, it is **not yet internally aligned with the full specification and is not publication-ready for SCI submission**.

The strongest parts are:

- ESTM loading and 100-dimensional stoichiometric encoding are correct and match the paper's public implementation.
- The material-system grouping rule matches the official `get_pristine_form` logic.
- Experiment 1 and strict Experiment 2 save complete OOF predictions without duplicate test assignments.
- A strict Experiment 2 protocol excludes held-out Starry material systems, canonical compositions, and DOI-overlapping rows.
- Experiment 4 generated all 110,000 requested material-temperature combinations and saved complete predictions.

The principal blockers are:

1. Experiment 1 covers only ZT rather than all four regression targets and omits required baseline/metric/output coverage.
2. Experiment 2 is consolidated across core, TabPFN-context, and extended transfer baselines: 20 strict and 15 original-compatible methods. Every TabPFN method consumes 10 atom-number-sorted element/amount slots, `n_elements`, and `temperature`, rather than either a formula string or the 101-dimensional sparse vector.
3. Experiment 3 now screens all consolidated Experiment 2 regression OOF methods, including TabPFN+Starry random/KNN/SIMD variants, without retraining classifiers.
4. Experiment 4 now includes XGBoost, XGBd, SXGBd, TabPFN ESTM-only, and Experiment 2-validated TabPFN+Starry KNN 4k. Literature holdout/validation remains unavailable and is not claimed.
5. Representation analysis uses the public `get_embeddings` OOF workflow, 1024-D vectors, train-fitted PCA/UMAP, and quantitative probes.
6. Remaining publication blockers are literature validation, unified modular configuration, and stronger environment/fixture tests.
6. Representation analysis is absent.
7. The project lacks unified configuration, modular experiment structure, resume behavior, and complete reporting/visualization outputs.

## 1. Dataset audit

### 1.1 ESTM

Verified from `dataset/estm.xlsx` and `reproduce.load_estm`:

| Property | Observed | Expected from specification | Status |
| --- | ---: | ---: | --- |
| Rows | 5,205 | 5,205 | Pass |
| Unique compositions | 880 | 880 | Pass |
| Unique material systems | 247 | Not specified; must be non-overlapping | Pass, derived |
| Elements present | 65 | 65 | Pass |
| Temperature range | 10-1,275 K | 10-1,275 K | Pass |
| ZT range | ~0-2.278 | Not specified | Pass |
| `ZT >= 1.5` | 44 / 5,205 = 0.8453% | 44 / 5,205 | Pass |
| Missing values in eight raw columns | 0 | Needs checking | Pass |
| Exact duplicate raw rows | 0 | Needs checking | Pass |
| Duplicate `(Formula, temperature, ZT)` rows | 0 | Needs checking | Pass |

Columns are:

- `Formula`
- `temperature(K)`
- `seebeck_coefficient(μV/K)`
- `electrical_conductivity(S/m)`
- `thermal_conductivity(W/mK)`
- `power_factor(W/mK2)`
- `ZT`
- `reference`

The loader in `reproduce.py` normalizes the columns used for modeling. `data_audit.py` now generates the required schema, missingness, distribution, element-frequency, system/composition, ZT-bin, and source-overlap tables/figures under `results/data_audit/`.

### 1.2 Starry

The local prepared file is `results/expe_2_starry_prepared/starry_zt_clean.csv`.

| Property | Observed |
| --- | ---: |
| Accepted rows before ZT cutoff | 284,532 |
| Rows at `ZT > 5` | 148 |
| Rows at `ZT > 10` | 145 |
| Maximum ZT | 13,054 |
| Unique formulas | 13,480 |
| Unique material systems | 2,664 |
| Unique non-empty DOI values | 4,082 |
| Exact duplicate rows | 0 |
| Duplicate `(formula, temperature, ZT)` | 386 |

This dataset is not the paper's 2022 cleaned snapshot. The paper refers to 215,683 source observations. The current export and preparation path must therefore be labeled as a current Starry snapshot reproduction, not an exact paper dataset reproduction.

The `ZT > 5` cutoff used in several experiments removes 148 rows. It is a defensible local quality control rule, but it is not verified as an author's preprocessing rule.

### 1.3 Starry-ESTM overlap and leakage

Before fold-specific filtering, overlap is substantial:

- 132,436 Starry rows belong to material systems also present in ESTM: 157 shared systems.
- 29,904 Starry rows have canonical compositions present in ESTM: 354 shared compositions.
- 4,832 Starry rows share 69 ESTM DOI values.

The strict protocol in `expe_2_starry.py` removes the union of held-out-family, composition, and DOI matches per fold. The audit rows show:

| Fold | Source retained | Source excluded |
| ---: | ---: | ---: |
| 0 | 237,584 | 46,800 |
| 1 | 253,032 | 31,352 |
| 2 | 227,838 | 56,546 |

The original-compatible paper-style protocol intentionally does not apply these exclusions. Both protocols can coexist, but they must never be combined in one headline table without the protocol label.

## 2. Representation and grouping audit

### 2.1 Sparse representation

`reproduce.sparse_features` implements:

- 100 elemental dimensions for H-Fm
- raw stoichiometric coefficients
- temperature appended as feature 101
- no normalization of chemical ratios
- no use of DOI or target properties

This matches the public paper code's `get_form_vec_sparse` and the stated requirement. The local `ELEMENTS`/atomic-number mapping also matches the official H-Fm mapping.

### 2.2 Material-system identification

`reproduce.pristine_formula` keeps elements with a coefficient at least 0.5, rounds the coefficient, sorts elements, and omits dopants below 0.5. This matches the public `get_pristine_form` implementation.

The rule is unusual but paper-compatible. It should continue to be named a pristine-material-system rule, not a general chemical-family algorithm.

### 2.3 SIMD

Two distinct SIMD implementations exist and should remain explicitly separate:

- `expe_2_starry_paper.py::make_simd` follows the official direct implementation: known-family descriptors may contain that family's target-derived coefficients/statistics, and all merged training/source data are used.
- `simd_descriptor.py` cross-fits descriptors and does not use a held-out family's own target values.

These are not equivalent. The first is original-compatible; the second is strict and safer for leakage control.

A current limitation is that neither output includes a numeric feature-equivalence test against the public implementation. A small fixture-based unit test should compare 101/218 feature shapes, family vectors, 16-bin statistics, and nearest-anchor weights.

## 3. Experiment 1 audit

### 3.1 What is valid

`expe_1.py` and `tabpfgen/compare_all_zt_baselines.py` generate identical shuffled row folds for all included models. The saved fold sizes are:

- Train: 3,470
- Test: 1,735

Every model has exactly 5,205 unique OOF rows, with no duplicated `row_id` values.

The implementation exactly covers KFold(3, shuffle=True, random_state=0). The user's approximate 3,435/1,770 paper values are not equal to a conventional 2/3-1/3 split of 5,205; the current split should be reported as a deterministic reconstruction, unless an original split file is found.

### 3.2 Missing requirements

Experiment 1 has now been expanded to all four targets and all requested baseline families. It records transformed and inverse-transformed MAE/RMSE/R2, complete 208,200-row OOF predictions, Random Forest/LightGBM/CatBoost, and 40 PNG/PDF prediction-residual figure pairs. This stage is complete, with the caveat that the split remains a deterministic KFold reconstruction rather than an author-provided split file.

The implementation records model descriptions and package/GPU versions for the methods actually run, which is good, but there is no unified config schema or checkpoint hash.

### 3.3 OOF result consistency

The 10-slot ZT OOF predictions and summary are internally consistent. TabPFN 10-slot achieves R2 about 0.919 versus XGBoost R2 0.916. Experiment 1 is complete for all four targets; the slot model is more compact than the 101-dimensional paper encoding but does not improve ZT over XGBoost in this run.

## 4. Experiment 2 audit

### 4.1 Split consistency

The strict `family_split` is reproducible and has zero train/test family overlap in every fold. The paper-style `paper_folds` follows the official family-encounter-order plus NumPy permutation behavior.

Saved strict folds are unequal in row count because they split material systems, as expected. Every ESTM row appears exactly once in a test fold.

### 4.2 Current model coverage

The consolidated strict output contains 20 methods and the original-compatible output contains 15 methods. Traditional models retain paper sparse/SIMD inputs; TabPFN uses 10 categorical element slots plus 10 numeric amount slots, `n_elements`, and temperature. Coverage includes slot ESTM-only and slot+Starry random/KNN contexts at 1k/2k/4k.

The consolidated outputs provide MAE, RMSE, R2, high-ZT errors, family-level errors, scatter/residual plots, and complete OOF predictions. The remaining consolidation item is a polished interpolation-to-extrapolation degradation table for final manuscript formatting.

### 4.3 Result interpretation

Current headline scores are protocol-specific:

| Protocol | XGBoost ESTM | XGBd / XGBoost+Starry | SXGBd |
| --- | ---: | ---: | ---: |
| Original-compatible | 0.1730 | 0.7272 | 0.6433 |
| Strict | 0.2464 | 0.4110 | 0.0772 |

The strict SIMD score is much lower than the original-compatible score. The difference is consistent with the stricter implementation removing direct target-derived descriptors and test-family/DOI/source overlap. It does not by itself prove SIMD is ineffective; it shows that leakage control and source snapshot materially affect the conclusion.

### 4.4 Source-context issue

`expe_2_tabpfn_context.py` evaluates 10-slot TabPFN with fixed random samples and input-feature KNN retrieval at 1k/2k/4k. The 101-dimensional sparse encoding is used only to select nearby Starry rows; it is not passed to TabPFN. The strict 10-slot best variant is random 4k at approximately `R2=0.386`, so the compact slot representation is promising but still below XGBoost+Starry.

Family/curve/DOI-balanced diversity sampling remains an optional future ablation rather than a current blocker.

## 5. Experiment 3 audit

### 5.1 Required protocol versus current implementation

`expe_3.py` correctly uses Experiment 2 OOF regression predictions and applies thresholding. Its default source is the original-compatible OOF file.

`expe_3.py` was corrected to follow the required protocol. Its primary outputs are now generated separately under:

- `results/expe_3/original-compatible/`
- `results/expe_3/strict/`

Both apply fixed thresholds directly to Experiment 2 regression OOF predictions and do not retrain classification models.

`expe_3_tabpfn.py` is retained only as an exploratory ablation. It retrains `TabPFNClassifier` and a regression-to-classifier stack, so `results/expe_3_tabpfn/` and `results/expe_3_tabpfn_v2/` must not be interpreted as the primary protocol-compliant Experiment 3 result.

### 5.2 Complete consolidated TabPFN screening

The consolidated screening outputs now evaluate every Experiment 2 method. `results/expe_3/consolidated-strict/` contains 80 task/method combinations across 20 methods, and `results/expe_3/consolidated-original-compatible/` contains 60 combinations across 15 methods. TabPFN variants use the 10-slot element/amount representation with random/KNN contexts at 1k/2k/4k.

The valid primary TabPFN screening path now does the following:

1. reads an Experiment 2 regression OOF file;
2. verifies that every method covers all 5,205 ESTM rows exactly once and that `actual_ZT` matches ESTM;
3. thresholds `predicted_ZT` at each task threshold;
4. calculates threshold and continuous-ranking metrics without refitting.

A recomputation from the strict TabPFN OOF is very weak at the fixed thresholds. In the global `ZT >= 1.5` task it predicts no positive samples, although continuous-score ROC-AUC is about 0.84. This is not a contradiction: ranking quality and absolute threshold calibration are separate problems and must both be reported.

### 5.3 Missing metrics and files

A strict 10-slot class-balance ablation is saved in `results/expe_3_tabpfn_balanced/`. It uses `positive=1` for desirable high-ZT target samples and `negative=0` for ordinary samples, retaining all available positive samples subject to the configured context cap and downsampling negatives to 1:1. Natural-distribution controls are kept alongside balanced contexts. Results show the expected recall gain but substantial false-positive inflation in several tasks, so balanced sampling is an ablation rather than the primary Experiment 3 estimator.

The corrected Experiment 3 now saves:

- Accuracy, precision, recall, F1, PR-AUC, ROC-AUC, and Precision@K
- fold and pooled metrics
- ROC and precision-recall figures in PNG/PDF plus plotting CSVs
- threshold sweeps and corresponding figures
- FP/FN material lists
- per-method selected-candidate CSVs and all screening predictions
- scenario sample/positive/negative counts and imbalance statistics

The current accuracy is easy to misinterpret because 94%-99% of samples are negative in some tasks. PR-AUC and FP counts are the important metrics.

### 5.4 Metric recomputation

Direct recomputation confirms that the consolidated TP/FP/FN/TN totals, threshold metrics, AUC values, and per-task sample counts are internally consistent with the Experiment 2 OOF files. All official-compatible and strict consolidated plots are paired as PNG/PDF.

## 6. Experiment 4 audit

### 6.1 Candidate generation

`expe_4.py` correctly creates:

- 100 dopants H-Fm
- 100 concentrations from 0.001 to 0.100
- 11 temperatures from 300 to 800 K
- 10,000 nominal compositions at each? At 300 K there are 10,000 composition candidates
- 110,000 total material-temperature records per method

The final saved result has 550,000 rows for five methods and no duplicate `(method, dopant, concentration, temperature)` keys. The 110,000 unique candidate records are parser-valid and `candidate_feasibility_audit.csv` records formula validity and duplicate-formula flags. This is a syntactic/structural audit, not a guarantee of synthetic feasibility or synthesizeability.

### 6.2 Model coverage

The final result covers:

- XGBoost ESTM-only
- XGBd paper-style
- SXGBd paper-style
- TabPFN 3.5 ESTM-only
- TabPFN + Starry KNN 4k, using the strategy validated in original-compatible Experiment 2

The method names and context sizes are now explicit in configuration and timings metadata.

### 6.3 Final training and literature holdout

Final virtual exploration uses all ESTM and filtered Starry rows for conventional final training. TabPFN uses either 3,564 sampled ESTM rows only or those ESTM rows plus 4,000 KNN-retrieved Starry rows. No external literature validation records are held out because no literature-validation dataset has been supplied yet.

Consequently, the repository must not claim Ag/Ti prediction accuracy against literature at this point. It may report that literature is a planned independent check, but the required DOI, composition, concentration, temperature, and contamination audit is missing.

### 6.4 Missing Experiment 4 outputs

Experiment 4 now includes all-prediction CSV, Top 100, Top 10%, element frequencies, dopant-concentration-ZT heatmaps, Ag/Ti envelope curves, feasibility audit, negative-prediction counts, method agreement, exact TabPFN ESTM/Starry context row membership, and checkpoint SHA-256. The substantive missing outputs are the independent literature-validation CSV and matched experimental curves.

### 6.5 Current numerical observations

After the `ZT <= 5` source filter, the five-model run is plausible on most candidates but XGBd and SXGBd still produce 3 and 417 negative predictions, respectively. Both TabPFN variants produce no negative values. Ranking agreement remains model-dependent: XGBd/SXGBd Spearman is 0.501, whereas both TabPFN variants show a separate ranking structure and correlate strongly with each other (Spearman about 0.744, Top-10% Jaccard about 0.499).

This is a valid result and supports treating candidates as model-conditional recommendations. It does not support selecting a single model's highest prediction as a validated discovery.

## 7. Reproducibility and project structure audit

### 7.1 Present

- fixed seeds in most experiment scripts
- CPU/CUDA arguments
- package versions in Experiment 1 metadata
- checkpoint path recorded in several configs
- per-row OOF predictions for Experiments 1 and 2
- fold membership files for Experiments 1 and strict 2
- qualitative provenance notes and warnings

### 7.2 Missing

- unified YAML/JSON experiment configuration consumed by all stages
- stable split files shared by all Experiments 1-3 model variants
- package lock or fully pinned environment
- model checkpoint checksum
- command logs / hardware memory measurements
- resume or skip-completed behavior
- one-click rerun from raw data
- 11 automated saved-result and leakage guard tests for ESTM counts, encoding, material-system isolation, OOF coverage, screening conservation, virtual candidates, and embeddings
- a single machine-readable config schema consumed by every stage
- a fully pinned environment lockfile
- automated unit tests for the remaining engineering boundaries
- refactored `src/` and `experiments/` layout for long-term maintenance

The current flat-script organization now supports the complete computational workflow and audited outputs, but the requested modular `src/experiments` refactor and typed unified configuration remain engineering work. The only scientific-data blocker is an independently digitized literature holdout not present in ESTM or Starry.

## 8. Representation analysis audit

`representation_analysis.py` is complete and uses the documented public API `TabPFNRegressor.get_embeddings(X, data_source='test')`. The v3.5 checkpoint returns `(n_estimators, n_samples, 1024)` in this environment; the implementation averages the estimator axis after extraction and records the final `(n_samples, 1024)` shape in NPZ metadata/results.

Training embeddings are OOF across an inner three-fold `KFold`: each embedded training row is excluded from the model context. Test embeddings are produced by a model fit on all outer-training rows, and test labels are never supplied. The official `tabpfn-extensions 0.7.0` package-level transformer cannot be imported with the installed scikit-learn 1.10 internal dataframe API, so the documented equivalent workflow is implemented directly with the stable core API rather than changing the working project-wide sklearn stack.

PCA and UMAP are fit only on outer-training representations and then applied to held-out test rows. A shared train-fitted PCA-64 + Ridge probe provides quantitative comparison. The resulting mean strict-extrapolation R2 is approximately 0.260 for 10-slot TabPFN OOF embeddings, -0.448 for cross-fitted SIMD, and -3.983 for sparse representation. These values are probe-specific and support relative comparison, not a claim that visualization alone establishes representational superiority.

## 9. Priority remediation plan

### P0: correctness and protocol alignment

1. Completed: Experiment 3 derives solely from Experiment 2 regression OOF predictions.
2. Completed: original-compatible and strict Experiment 3 outputs are separate.
3. Completed: accuracy, PR-AUC, ROC-AUC, Precision@K, curves, FP/FN lists, and candidates are saved.
4. Completed: Experiment 2 includes TabPFN+Starry, SIMD, random/KNN retrieval, and 1k/2k/4k contexts.
5. Completed: Experiment 4 uses the 4k KNN strategy that was evaluated in original-compatible Experiment 2.

### P1: complete required experiment matrix

1. Completed: all four Experiment 1 targets and log transforms are evaluated.
2. Completed: RMSE, inverse-scale metrics, RF/LightGBM/CatBoost, and PNG/PDF plots are saved.
3. Completed: FCNNf/FCNNd and TabPFN random/KNN/SIMD ablations are saved under both protocols.
4. Completed: 1k/2k/4k source contexts and input-only KNN retrieval are evaluated without target-label retrieval.
5. Completed: Experiment 4 includes XGBoost and TabPFN ESTM-only variants.

### P2: publication-quality outputs

1. Completed: dataset profile tables and PNG/PDF figures are generated.
2. Completed: per-family and high-ZT error analyses are generated.
3. Completed: Top 100, heatmaps, frequency plots, and syntax feasibility flags are generated.
4. Remaining: build a DOI-level independent literature validation table without contaminating training data.
5. Completed: 1024-D OOF embedding extraction, PCA/UMAP, and Ridge probes are generated.

### P3: engineering hardening

1. Add typed configuration files and shared split loader.
2. Add unit tests for parser, encoder, pristine-system grouping, SIMD equivalence, and source exclusion.
3. Partially complete: checkpoint SHA-256, runtime/memory metadata, and Experiment 1 resume are saved; a fully pinned environment lock and universal resume remain.
4. Completed: generated plots are paired as PNG/PDF from saved predictions/coordinates.
5. Completed: the root README and audit document map commands, protocols, and result directories.

## 10. Result directory labels recommended for future runs

Use protocol-explicit names to prevent accidental merging:

- `results/exp1_interpolation/`
- `results/exp2_original_compatible/`
- `results/exp2_strict/`
- `results/exp3_original_compatible/`
- `results/exp3_strict/`
- `results/exp4_original_compatible/`
- `results/exp4_strict_context/`
- `results/representation/`

Each directory should contain a machine-readable `config.json`, fold membership, per-row predictions, aggregate metrics, figures, and logs.

## 11. Final status by implementation stage

| Stage | Status |
| --- | --- |
| Step 1: inspect current project and datasets | Complete; results and figures generated under `results/data_audit/` |
| Step 2: analyze author code | Substantially complete; fixture equivalence tests not implemented |
| Step 3: reusable preprocessing/splitting | Partially complete; not modular/unified yet |
| Step 4: Experiment 1 | Complete for four targets, ten method variants, all primary metrics, OOF predictions, and PNG/PDF plots |
| Step 5: Experiment 2 | Complete and consolidated: 20 strict methods, 15 original-compatible methods; every TabPFN fit uses 10 element/amount slots plus temperature |
| Step 6: Experiment 3 | Complete on consolidated 10-slot OOF: 80 strict and 60 original-compatible task/method results |
| Step 7: Experiment 4 | Five-model 110,000-candidate run complete; predictions/rankings/heatmaps generated; literature validation pending |
| Step 8: representation/ablation/summary | Complete computational package: 1024-D OOF embeddings, PCA/UMAP, probes, project-wide Markdown summary, artifact manifest, 11 integrity tests, and non-fabricating literature audit; independent literature holdout remains external input |
