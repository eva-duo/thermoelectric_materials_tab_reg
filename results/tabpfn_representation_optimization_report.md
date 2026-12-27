# TabPFN Representation Optimization Report

## Controlled Setup

- Checkpoint: TabPFN v3 regressor
- Outer protocol: strict material-system holdout
- TabPFN representation: categorical element slots plus numeric stoichiometry
- Same folds and seed across representations
- Strict extrapolation source: random 4k context from overlap-filtered Starry
- No test labels used for retrieval or preprocessing

## Representation Results

| Representation | Features | Interpolation R2 | Strict extrapolation R2 | Strict MAE | Strict prediction std |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10-slot | 22 | 0.9180 | 0.3261 | 0.1867 | 0.2339 |
| 6-slot | 14 | 0.9189 | 0.3024 | 0.1925 | 0.2406 |
| 6-slot + normalized fractions | 20 | 0.9221 | 0.3324 | 0.1913 | 0.2390 |

## Interpretation

- `6-slot + fraction` gives the best interpolation mean: R2 0.9221 and MAE 0.0475.
- The interpolation gain over 10-slot is small: +0.0041 R2 and -0.0038 MAE.
- `6-slot + fraction` gives the highest strict-extrapolation mean by +0.0063 R2, but its fold standard deviation is 0.0464 versus 0.0073 for 10-slot.
- Strict 10-slot is therefore the more stable default.
- Plain 6-slot loses strict extrapolation performance by -0.0237 R2 because it excludes complex Starry formulas with 7-10 elements.
- Normalized fractions slightly reduce prediction bias in strict extrapolation, but MAE is slightly worse than 10-slot.

## Explicit Categorical Control

A strict 6-slot+fraction ESTM-only control compared explicit `categorical_features_indices` with auto detection:

| Mode | R2 mean |
| --- | ---: |
| Explicit category | 0.2551 |
| Auto detect | 0.2495 |

The gain is only +0.0056 R2 and is fold-dependent. Therefore, category misclassification is not the primary reason for poor strict extrapolation. Explicit categorical indices should remain as a correctness choice, but this alone does not solve the gap.

## Verified Bottlenecks

1. Prediction variance is compressed in strict extrapolation. Actual ZT std is about 0.347, while v3 random-4k predictions have std around 0.232-0.234.
2. Predictions are systematically low by about 0.04-0.06 ZT, which explains poor fixed-threshold detection at 1.5.
3. KNN context selection is inconsistent with the TabPFN slot representation and performs worse than random 4k context.
4. 4k random strict context improves generalization, but the gain is still below XGBoost+Starry R2 0.411.
5. Starry contains formulas with up to 10 elements; a 6-slot scheme requires explicit filtering or a separate missing-feature policy.

## Next Priorities

### 1. Calibration

Fit inner-fold linear or isotonic calibration from OOF prediction to true ZT, using no outer-test labels. This addresses compressed scale and negative bias.

### 2. Same-representation XGBoost control

Encode element slots ordinally or with deterministic category codes and train XGBoost on the exact same slot table. This isolates model effect from representation effect.

### 3. Atomic-property augmentation

For each used slot, add static properties such as atomic number, group, period, atomic weight, electronegativity, and atomic volume. Compare 6-slot+fraction against 6-slot+fraction+atomic properties.

### 4. Family-balanced random context

Replace unrestricted random 4k with a family/curve-balanced random subset. Preserve the random strategy as control because KNN has already underperformed.

### 5. Ensemble and target transforms

Test 4 vs 8 TabPFN ensemble members and monotonic/quantile transformations for high-ZT tails. The response metric must include high-ZT MAE and tail prediction variance, not only average R2.

## Recommendation

Keep 10-slot as the stable default until a larger multi-seed run confirms the 6-slot+fraction strict-extrapolation gain. The immediate priority is calibration and matched-input XGBoost, not another checkpoint switch.
