# A Public Database of Thermoelectric Materials and System-Identified Material Representation for Data-Driven Discovery
Thermoelectric materials have received much attention for energy harvesting devices and power generators. However, discovering novel high-performance thermoelectric materials is a challenging task due to the diversity and the structural complexities of the thermoelectric materials containing alloys and dopants. For efficient data-driven discovery of novel thermoelectric materials, we constructed a public dataset that contains experimentally synthesized thermoelectric materials and their experimental thermoelectric properties. In our dataset, we achieved $R^2$-scores greater than 0.9 in the regression problems for predicting experimentally measured thermoelectric properties of the materials from their chemical compositions. Furthermore, we devised a material descriptor for the chemical compositions of the materials to improve extrapolation capabilities of machine learning methods. Based on transfer learning with the proposed material descriptor, we greatly improved $R^2$-score from 0.13 to 0.71 in predicting experimental ZTs of the materials from completely unseen material groups.

Reference: https://doi.org/10.1038/s41524-022-00897-2

## Reproduce the paper experiments

Install the dependencies and run the consolidated experiment driver:

1. `pip install -r requirements.txt`
2. `python reproduce.py --quick` for a reduced end-to-end smoke test.
3. `python reproduce.py` for the paper-scale ESTM grid.
4. Add `--source path/to/starry.xlsx` to enable `XGBd`, `SXGBd`, `FCNNd`, and `FCNNf` transfer-learning experiments.

The driver writes numerical tables, out-of-fold predictions, screening confusion metrics, virtual-dopant predictions, K-sensitivity data, PCA coordinates, and PNG figures under `results/reproduction`.

Run one part at a time with `--experiment interpolation`, `extrapolation`, `virtual-doping`, `k-sensitivity`, or `chemical-space`.

The XGBoost depth and estimator count are taken from the original `exec.py`. Hyperparameters not disclosed in the supplied paper are explicit baselines in `reproduce.py` and can be changed centrally in `models()`. The supplied repository contains only a 100-row Starry example rather than the 215,683-row source dataset used in the paper; `dataset/example_src_dataset.xlsx` is therefore suitable only for a transfer-learning smoke test, not exact Table 3 reproduction.

## Original focused experiment

`exec.py` remains the original focused implementation of Section 2.4.1 and can be used as a reference. `reproduce.py` is the recommended entry point for all experiments.

## Datasets

- **ESTM dataset:** `dataset/estm.xlsx` contains 5,205 observations of 880 unique materials and five thermoelectric properties.
- **Starry dataset:** The full source is required for exact transfer learning and was not redistributed with this repository. The included `example_src_dataset.xlsx` demonstrates the accepted format.

## Generated analyses

- Table 2-style interpolation for Ridge, KNN, SVR, GPR, FCNN, and XGB.
- Three-fold material-group extrapolation (Table 3).
- ZT screening at the three paper thresholds and temperature ranges (Figures 4–5).
- Bi0.5Sb1.5Te3 virtual dopant exploration, including Ag and Ti curves (Figure 6).
- SIMD nearest-cluster/data-size sensitivity (Figure 7).
- Sparse-encoding PCA chemical-space visualization (Figure 8).
