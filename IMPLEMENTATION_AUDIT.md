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
2. Experiment 2 does not provide the full original-compatible TabPFN or strict TabPFN + Starry method matrix.
3. The strict Experiment 2 matrix currently supplies only TabPFN ESTM-only, so the compliant Experiment 3 TabPFN screening does not yet include TabPFN+Starry or context-retrieval variants.
4. Experiment 4 lacks several required model variants and literature validation, and uses a context sampling strategy that is only a pilot random sample.
5. The primary Experiment 3 path is now protocol-compliant; legacy classifier results remain separate exploratory ablations.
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

The loader in `reproduce.py` normalizes the columns used for modeling but currently does not generate the required data-profiling tables and figures.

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

The current Experiment 1 has only one target: ZT.

Missing tasks:

- Seebeck coefficient
- Electrical conductivity, with log transform
- Thermal conductivity, with log transform

Missing models:

- Random Forest
- LightGBM
- CatBoost

Missing metrics/outputs:

- RMSE and RMSE standard deviation
- inverse-transformed physical-scale error for log targets
- prediction-vs-actual plots
- residual plots
- PNG/PDF or SVG pair output
- per-target result tables

The implementation records model descriptions and package/GPU versions for the methods actually run, which is good, but there is no unified config schema or checkpoint hash.

### 3.3 OOF result consistency

The current ZT OOF predictions and summary are internally consistent. TabPFN R2 0.94275 versus XGBoost R2 0.91632 is a real result from the saved run, not evidence that the full four-target Experiment 1 is complete.

## 4. Experiment 2 audit

### 4.1 Split consistency

The strict `family_split` is reproducible and has zero train/test family overlap in every fold. The paper-style `paper_folds` follows the official family-encounter-order plus NumPy permutation behavior.

Saved strict folds are unequal in row count because they split material systems, as expected. Every ESTM row appears exactly once in a test fold.

### 4.2 Current model coverage

Strict output currently includes:

- Ridge, KNN, SVR, GPR, FCNN, XGBoost
- TabPFN ESTM only
- XGBoost + Starry
- SIMD-XGBoost + Starry with cross-fitting

Missing required methods/protocols:

- Random Forest and CatBoost for Setting A
- FCNNf pretrain/fine-tune
- FCNNd strict and original-compatible
- TabPFN + Starry
- TabPFN + SIMD
- TabPFN + Starry + SIMD, if selected
- original-compatible TabPFN ESTM-only
- context retrieval and context-size ablation
- RMSE
- high-ZT-region MAE/RMSE
- per-family error report and scatter plots
- interpolation-to-extrapolation degradation table

### 4.3 Result interpretation

Current headline scores are protocol-specific:

| Protocol | XGBoost ESTM | XGBd / XGBoost+Starry | SXGBd |
| --- | ---: | ---: | ---: |
| Original-compatible | 0.1730 | 0.7272 | 0.6433 |
| Strict | 0.2464 | 0.4110 | 0.0772 |

The strict SIMD score is much lower than the original-compatible score. The difference is consistent with the stricter implementation removing direct target-derived descriptors and test-family/DOI/source overlap. It does not by itself prove SIMD is ineffective; it shows that leakage control and source snapshot materially affect the conclusion.

### 4.4 Source-context issue

`expe_3_tabpfn.py` and `expe_4.py` use random Starry row samples, but these samples are not yet derived from the validated Experiment 2 model matrix. Random context sampling is a valid pilot setting, but the required paper should also evaluate:

- feature-nearest context retrieval without target information
- family/curve/DOI diversity sampling
- context-size sensitivity

The current sampling policy is therefore not a complete TabPFN context-learning experiment.

## 5. Experiment 3 audit

### 5.1 Required protocol versus current implementation

`expe_3.py` correctly uses Experiment 2 OOF regression predictions and applies thresholding. Its default source is the original-compatible OOF file.

`expe_3.py` was corrected to follow the required protocol. Its primary outputs are now generated separately under:

- `results/expe_3/original-compatible/`
- `results/expe_3/strict/`

Both apply fixed thresholds directly to Experiment 2 regression OOF predictions and do not retrain classification models.

`expe_3_tabpfn.py` is retained only as an exploratory ablation. It retrains `TabPFNClassifier` and a regression-to-classifier stack, so `results/expe_3_tabpfn/` and `results/expe_3_tabpfn_v2/` must not be interpreted as the primary protocol-compliant Experiment 3 result.

### 5.2 Required TabPFN screening is not saved

The strict Experiment 2 file includes TabPFN ESTM-only OOF predictions, and `results/expe_3/strict/` now evaluates this variant under all four tasks with the full primary metric set. The remaining method gap is upstream: Experiment 2 does not yet contain validated TabPFN+Starry, retrieval, or SIMD context variants.

The valid primary TabPFN screening path now does the following:

1. reads an Experiment 2 regression OOF file;
2. verifies that every method covers all 5,205 ESTM rows exactly once and that `actual_ZT` matches ESTM;
3. thresholds `predicted_ZT` at each task threshold;
4. calculates threshold and continuous-ranking metrics without refitting.

A recomputation from the strict TabPFN OOF is very weak at the fixed thresholds. In the global `ZT >= 1.5` task it predicts no positive samples, although continuous-score ROC-AUC is about 0.84. This is not a contradiction: ranking quality and absolute threshold calibration are separate problems and must both be reported.

### 5.3 Missing metrics and files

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

A direct recomputation from current OOF predictions showed that saved TP/FP/FN/TN, precision, recall, and F1 values in `results/expe_3/` are consistent with the prediction file.

Therefore the existing paper-style numbers are computationally correct, but incomplete and protocol-limited.

## 6. Experiment 4 audit

### 6.1 Candidate generation

`expe_4.py` correctly creates:

- 100 dopants H-Fm
- 100 concentrations from 0.001 to 0.100
- 11 temperatures from 300 to 800 K
- 10,000 nominal compositions at each? At 300 K there are 10,000 composition candidates
- 110,000 total material-temperature records per method

The saved result has 330,000 rows for three methods and no duplicate `(method, dopant, concentration, temperature)` keys. The code does not explicitly flag chemically invalid or physically implausible candidates, although no duplicate formulas are present in the generated result.

### 6.2 Model coverage

Current result covers:

- XGBd paper-style
- SXGBd paper-style
- TabPFN 3.5 with a random ESTM+Starry context

Missing required models:

- XGBoost trained only on ESTM, using Experiment 2's validated final setting
- TabPFN trained/contextualized only on ESTM
- explicit version labels for TabPFN+Starry
- KNN-retrieved TabPFN context ablation

The method currently named `TabPFN 3.5 Regression` is misleading because its context contains 2,000 Starry rows. It should be named `TabPFN + Starry (random context)` unless additional variants are added.

### 6.3 Final training and literature holdout

Final virtual exploration uses all ESTM and filtered Starry rows, except for the random subset passed to TabPFN. No external literature validation records are held out because no literature-validation workflow exists yet.

Consequently, the repository must not claim Ag/Ti prediction accuracy against literature at this point. It may report that literature is a planned independent check, but the required DOI, composition, concentration, temperature, and contamination audit is missing.

### 6.4 Missing Experiment 4 outputs

Missing or incomplete:

- explicit Top 100 CSV; only Top 10% files exist
- dopant-frequency plot
- dopant-concentration-ZT heatmaps
- concentration effect tables/plots
- temperature-specific aggregate curves
- physical/chemical feasibility flags
- literature-validation CSV
- matched experimental-versus-predicted curves
- XGBoost and ESTM-only TabPFN variants
- persisted model/config hashes and source-context membership

### 6.5 Current numerical observations

After the `ZT <= 5` source filter, the three completed methods produce relatively plausible extrema compared with the unfiltered run, but XGBd/SXGBd can still produce negative values.

The ranking disagreement is large:

- XGBd vs SXGBd Spearman: 0.501
- XGBd vs TabPFN+Starry Spearman: 0.056
- SXGBd vs TabPFN+Starry Spearman: -0.034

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
- automated unit tests for parsing, encoding, grouping, and leakage exclusion
- non-empty root README with commands and protocol matrix
- PDF/SVG figure requirement: most generated figures are PNG only
- modular `src/` and `experiments/` layout recommended in the specification

The current flat-script organization is usable for exploratory work but not yet aligned with the requested publication framework.

## 8. Representation analysis audit

No implementation or result exists for the requested representation analysis.

The TabPFN model version must first be checked for a stable, public embedding extraction interface. The project currently calls only `fit` and `predict`, so no assumption can be made that contextual embeddings are available.

Required before publication claims:

- identify extraction layer and tensor shape
- record pooling and context dependence
- guarantee no use of test labels during embedding extraction
- fit PCA/UMAP/t-SNE and downstream probe only on training folds
- report quantitative probe performance, not visualization alone

## 9. Priority remediation plan

### P0: correctness and protocol alignment

1. Completed: Experiment 3 derives solely from Experiment 2 regression OOF predictions.
2. Completed: original-compatible and strict Experiment 3 outputs are separate.
3. Completed: accuracy, PR-AUC, ROC-AUC, Precision@K, curves, FP/FN lists, and candidates are saved.
4. Add TabPFN+Starry, SIMD/retrieval context variants upstream in Experiment 2.
5. Verify that a model/context strategy used for Experiment 4 was first evaluated in Experiment 2.

### P1: complete required experiment matrix

1. Add all four Experiment 1 targets and log transforms.
2. Add RMSE, inverse-scale metrics, RF/LightGBM/CatBoost, and plots.
3. Add FCNNf/FCNNd and full TabPFN context/SIMD ablations for Experiment 2.
4. Add context-size and retrieval experiments with no target-label retrieval leakage.
5. Add XGBoost ESTM-only and TabPFN ESTM-only to Experiment 4.

### P2: publication-quality outputs

1. Generate dataset profile tables and figures.
2. Add per-family/high-ZT error analyses.
3. Add Top 100, heatmaps, frequency plots, and feasibility flags.
4. Build a DOI-level literature validation table without contaminating training data.
5. Implement representation analysis once embedding access is verified.

### P3: engineering hardening

1. Add typed configuration files and shared split loader.
2. Add unit tests for parser, encoder, pristine-system grouping, SIMD equivalence, and source exclusion.
3. Add checkpoint SHA-256, environment lock, runtime/memory metadata, and resume state.
4. Produce PNG plus PDF/SVG figures from saved CSV data.
5. Write the root README and publish one protocol matrix that maps each result directory to a named dataset/split/model configuration.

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
| Step 1: inspect current project and datasets | Substantially complete; required plots/profile outputs not generated |
| Step 2: analyze author code | Substantially complete; fixture equivalence tests not implemented |
| Step 3: reusable preprocessing/splitting | Partially complete; not modular/unified yet |
| Step 4: Experiment 1 | ZT-only pilot complete; full requirement incomplete |
| Step 5: Experiment 2 | Core strict/original-compatible runs complete; method/context matrix incomplete |
| Step 6: Experiment 3 | P0 complete for original-compatible and strict regression-OOF screening; upstream TabPFN+Starry variants still missing |
| Step 7: Experiment 4 | Candidate-space pilot complete for three variants; model/literature/output matrix incomplete |
| Step 8: representation/ablation/summary | Not implemented |
