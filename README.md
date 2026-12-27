# SIMD + TabPFN Thermoelectric Experiments

Reproducible experiments for the ESTM thermoelectric dataset, Starry transfer learning, SIMD, and TabPFN v3. The paper is Na and Chang, npj Computational Materials (2022), DOI: 10.1038/s41524-022-00897-2.

TabPFN v3 is the default for new runs. Its default regressor checkpoint is `models/tabpfn-v3-regressor-v3_default.ckpt`; classification experiments use `models/tabpfn-v3-classifier-v3_default.ckpt`. TabPFN v3.5 outputs remain under the existing comparison directories as historical ablation results.

## Important Protocols

Results that use `original-compatible` preserve the public SIMD code's unrestricted Starry overlap and direct target-derived descriptors. Results under `strict` remove held-out ESTM material systems, canonical compositions, and DOI matches from Starry and cross-fit SIMD descriptors.

The current Starry export contains 284,532 rows and is not verified identical to the paper's 2022 snapshot. Runs that filter `ZT > 5` explicitly record this conservative outlier rule in configuration metadata.

## Environment

```bash
pip install -r requirements.txt
```

The TabPFN checkpoint is configured by each script under `models/tabpfn_3_5/`. Device selection supports `--device cuda` or `--device cpu`.

## Main Experiments

### Data audit

```bash
python data_audit.py
```

Outputs: `results/data_audit/`. Includes schema, missingness, ESTM/Starry distributions, element frequencies, material-system counts, composition-temperature counts, ZT ranges, anomalies, duplicates, and source overlap.

### Experiment 1: Four-target interpolation

```bash
python tabpfgen/compare_all_zt_baselines.py --output results/expe_1
```

Targets are Seebeck coefficient, electrical conductivity, thermal conductivity, and ZT. Electrical and thermal conductivity are modeled in log space. The run includes Ridge, KNN, SVR, GPR, FCNN, Random Forest, XGBoost, LightGBM, CatBoost, and TabPFN. TabPFN receives ten sorted `element_i` categorical columns, ten `amount_i` numeric columns, `n_elements`, and numeric `temperature`; traditional baselines retain the paper's 101-dimensional sparse encoding.

Resume completed target/method/fold runs with `--resume`.

### Experiment 2: Unseen material systems

Existing core runs:

```bash
python expe_2_starry.py
python expe_2_starry_paper.py
```

TabPFN 10-slot categorical/numeric random/KNN context ablations:

```bash
python expe_2_tabpfn_context.py
```

Extended FCNN transfer and tree baselines:

```bash
python expe_2_transfer_extended.py
```

Consolidate all Experiment 2 OOF predictions:

```bash
python consolidate_expe_2.py
```

Consolidated outputs are `results/expe_2_consolidated/{strict,original-compatible}/` with 20 and 15 methods respectively. All TabPFN variants consume 10 element/amount slots plus temperature; the 101-dimensional sparse encoding is retained only for retrieval and traditional baselines.

### Experiment 3: High-throughput screening

```bash
python expe_3.py
```

This evaluates the paper-style and strict core Experiment 2 OOF files. To evaluate the complete consolidated method matrix:

```bash
python expe_3.py --oof results/expe_2_consolidated/original-compatible/oof_predictions.csv --output results/expe_3/consolidated-original-compatible
python expe_3.py --oof results/expe_2_consolidated/strict/oof_predictions.csv --output results/expe_3/consolidated-strict
```

Screening uses fixed ZT thresholds on regression OOF predictions only. It reports Accuracy, Precision, Recall, F1, PR-AUC, ROC-AUC, Precision@K, confusion counts, threshold sweeps, candidate CSVs, and FP/FN material lists.

`expe_3_tabpfn.py` is a legacy exploratory classifier ablation and is not the primary Experiment 3 protocol. A strict 10-slot class-balance ablation is available with:

```bash
python expe_3_tabpfn_balanced.py
```

It compares natural contexts with 1:1 contexts that retain the rare high-ZT positive class and randomly downsample the ordinary negative class. Both `TabPFNClassifier` and `TabPFNRegressor`-then-threshold variants are evaluated; outputs are stored in `results/expe_3_tabpfn_balanced/`.

### Experiment 4: Virtual material discovery

```bash
python expe_4.py
```

The run generates 10,000 nominal `Bi0.5Sb1.5Te3`-doped compositions at 100 concentrations and 110,000 material-temperature records. It compares XGBoost ESTM-only, XGBd, SXGBd, TabPFN ESTM-only, and TabPFN+Starry with KNN-retrieved 4k context.

Outputs include all predictions, Top 100, Top 10%, element frequencies, concentration-ZT heatmaps, Ag/Ti curves, method agreement, and candidate validity checks under `results/expe_4/`.

No external literature validation claims are made in the current repository. A DOI, composition, concentration, temperature, and contamination audit must be completed before stating that a prediction is experimentally validated.

### Representation Analysis

```bash
python representation_analysis.py
```

This compares raw sparse, cross-fitted SIMD, and TabPFN contextual representations under pristine-material-system holdout. TabPFN training vectors are produced with the public `get_embeddings(..., data_source='test')` inner-KFold workflow described in [Prior Labs Embeddings](https://docs.priorlabs.ai/capabilities/embeddings), equivalent to the recommended OOF embedding procedure. Each training row is excluded from the model context that embeds it; outer-test labels are never supplied.

The TabPFN 3.5 embeddings are 1024-dimensional and are averaged over the estimator axis. PCA and UMAP are fit only on outer-training representations and transformed to test rows. A shared train-fitted PCA-64 plus Ridge probe provides quantitative comparison.

### Export TabPFN inputs

```bash
python export_tabpfn_inputs.py
```

This exports the exact 10-slot TabPFN feature tables to `results/tabpfn_inputs/`, plus 50-row previews and `config.json`. The `source_row_id` and `original_formula` columns are audit-only; the model input columns are listed explicitly in the config.

### TabPFN representation optimization

```bash
python expe_tabpfn_slot_ablation.py
python expe_tabpfn_categorical_control.py
```

These compare 10-slot, 6-slot, 6-slot+fraction, and explicit categorical handling under identical folds. See `results/tabpfn_representation_optimization_report.md`.

### Cross-experiment and literature audits

```bash
python summarize_project.py
python literature_validation_audit.py
```

`results/project_summary/` contains interpolation-to-extrapolation degradation, best-model summaries, a `report.md` manuscript draft, and `artifact_manifest.csv`. `results/literature_validation/` contains candidate validation queues and DOI contamination checks. It reports zero independent experimental points until a separately digitized literature holdout is supplied; Starry/ESTM papers are never relabeled as independent validation.

Run the saved-result integrity suite with:

```bash
python -m pytest -q tests/test_reproducibility.py
```

## Reproducibility Artifacts

Primary result directories:

- `results/data_audit/`
- `results/expe_1/`
- `results/expe_2_consolidated/`
- `results/expe_3/consolidated-{strict,original-compatible}/`
- `results/expe_4/`
- `results/representation/`

CSV source data accompany plots, and publication figures are saved as PNG and PDF. Fold membership, out-of-fold predictions, model settings, seeds, checkpoint paths, and package/environment metadata are saved where applicable.

See `IMPLEMENTATION_AUDIT.md` for protocol findings, completed stages, assumptions, and remaining publication blockers.
