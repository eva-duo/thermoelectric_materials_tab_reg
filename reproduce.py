"""Reproduce the machine-learning experiments in Na & Chang (2022).

The ESTM workbook is sufficient for interpolation and group-holdout experiments.
The paper's full Starry dataset is not redistributed here; pass it with --source
for the exact transfer-learning experiments. The repository example subset is
accepted as a format-compatible smoke test, but is not the paper-scale source.
"""
from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from chemparse import parse_formula
from mendeleev.fetch import fetch_table
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import DotProduct, WhiteKernel
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "dataset" / "estm.xlsx"
DEFAULT_OUT = ROOT / "results" / "reproduction"
SEED = 0
TARGETS = [
    "seebeck_coefficient(μV/K)",
    "electrical_conductivity(S/m)",
    "thermal_conductivity(W/mK)",
    "ZT",
]
DISPLAY_TARGETS = ["Seebeck coefficient", "Electrical conductivity", "Thermal conductivity", "ZT"]
ELEMENTS = """H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm""".split()
ELEMENT_INDEX = {element: i + 1 for i, element in enumerate(ELEMENTS)}


@dataclass
class RunConfig:
    data: Path
    source: Path | None
    output: Path
    folds: int = 3
    seed: int = SEED
    quick: bool = False
    xgb_estimators: int = 700
    xgb_depth: int = 7
    simd_k: int = 1


def read_excel(path: Path) -> pd.DataFrame:
    """Read the supplied workbooks while tolerating duplicate/blank formatting rows."""
    frame = pd.read_excel(path, engine="openpyxl")
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed")]
    return frame.dropna(how="all").copy()


def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    aliases = {str(c).strip().lower(): c for c in frame.columns}
    formula = aliases.get("formula") or aliases.get("composition") or aliases.get("chemical composition")
    temperature = aliases.get("temperature(k)") or aliases.get("temperature")
    if formula is None or temperature is None:
        raise ValueError(f"Cannot find formula/temperature columns in {list(frame.columns)}")
    result = frame.rename(columns={formula: "formula", temperature: "temperature"}).copy()
    result["formula"] = result["formula"].astype(str).str.replace(" ", "", regex=False)
    result["temperature"] = pd.to_numeric(result["temperature"], errors="coerce")
    return result


def load_estm(path: Path) -> pd.DataFrame:
    frame = normalize_columns(read_excel(path))
    missing = [column for column in TARGETS if column not in frame.columns]
    if missing:
        raise ValueError(f"ESTM target columns missing: {missing}; found {list(frame.columns)}")
    for column in TARGETS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=["formula", "temperature", *TARGETS])
    frame["system"] = frame["formula"].map(pristine_formula)
    frame = frame[frame["system"] != ""].reset_index(drop=True)
    return frame


def load_source(path: Path) -> pd.DataFrame:
    frame = normalize_columns(read_excel(path))
    zt_column = next((c for c in frame.columns if str(c).strip().lower() in {"zt", "zt_"}), None)
    if zt_column is None:
        raise ValueError(f"Source data must have a ZT column; found {list(frame.columns)}")
    result = frame.rename(columns={zt_column: "ZT"})[["formula", "temperature", "ZT"]].copy()
    result["ZT"] = pd.to_numeric(result["ZT"], errors="coerce")
    result = result.dropna()
    result["system"] = result["formula"].map(pristine_formula)
    return result[result["system"] != ""].reset_index(drop=True)


def formula_ratios(formula: str) -> dict[str, float]:
    parsed = parse_formula(str(formula))
    return {element: float(value) for element, value in parsed.items() if element in ELEMENT_INDEX}


def pristine_formula(formula: str) -> str:
    try:
        kept = [(element, round(value)) for element, value in formula_ratios(formula).items() if value >= 0.5]
        return "".join(f"{element}{count}" for element, count in sorted(kept) if count > 0)
    except Exception:
        return ""


def sparse_features(frame: pd.DataFrame) -> np.ndarray:
    vectors = np.zeros((len(frame), 101), dtype=float)
    for row, formula in enumerate(frame["formula"]):
        for element, ratio in formula_ratios(formula).items():
            vectors[row, ELEMENT_INDEX[element] - 1] = ratio
    vectors[:, 100] = frame["temperature"].to_numpy(float)
    return vectors


def tabpfn_slot_features(frame: pd.DataFrame, include_fraction: bool = False, max_elements: int = 10) -> pd.DataFrame:
    """Encode compositions into fixed element/amount slots for TabPFN."""
    rows = []
    for formula in frame["formula"]:
        parsed = sorted(formula_ratios(str(formula)).items(), key=lambda item: ELEMENT_INDEX[item[0]])
        if len(parsed) > max_elements:
            raise ValueError(f"Formula {formula!r} has {len(parsed)} elements; max_elements={max_elements}")
        total = sum(amount for _, amount in parsed)
        row = {"n_elements": len(parsed)}
        for slot in range(max_elements):
            if slot < len(parsed):
                element, amount = parsed[slot]
                row[f"element_{slot + 1}"] = element
                row[f"amount_{slot + 1}"] = float(amount)
                if include_fraction:
                    row[f"fraction_{slot + 1}"] = float(amount / total) if total else 0.0
            else:
                row[f"element_{slot + 1}"] = np.nan
                row[f"amount_{slot + 1}"] = 0.0
                if include_fraction:
                    row[f"fraction_{slot + 1}"] = 0.0
        rows.append(row)
    result = pd.DataFrame(rows, index=frame.index)
    element_columns = [f"element_{slot}" for slot in range(1, max_elements + 1)]
    for column in element_columns:
        result[column] = result[column].astype("category")
    result["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce").astype(float).to_numpy()
    return result


def tabpfn_categorical_indices(frame: pd.DataFrame) -> list[int]:
    """Return positional indices of TabPFN element-slot categorical columns."""
    return [index for index, column in enumerate(frame.columns) if column.startswith("element_")]


def atomic_attributes() -> np.ndarray:
    table = fetch_table("elements")
    volume_column = "atomic_volume" if "atomic_volume" in table.columns else (
        "miedema_molar_volume" if "miedema_molar_volume" in table.columns else "density"
    )
    columns = ["atomic_number", volume_column, "atomic_weight"]
    values = np.nan_to_num(np.asarray(table[columns], dtype=float), nan=0.0)
    if len(values) < len(ELEMENTS):
        raise RuntimeError("mendeleev element table is incomplete")
    return values[: len(ELEMENTS)]


def anchor_vector(formula: str, attrs: np.ndarray) -> np.ndarray:
    members = formula_ratios(formula)
    matrix = np.asarray([attrs[ELEMENT_INDEX[element] - 1] for element in members])
    weights = np.asarray([amount for amount in members.values()])
    weighted = np.average(matrix, axis=0, weights=weights)
    return np.concatenate((weighted, matrix.std(axis=0), matrix.min(axis=0), matrix.max(axis=0)))


def transformed_target(values: np.ndarray, target: str, inverse: bool = False) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    logarithmic = target in {"electrical_conductivity(S/m)", "thermal_conductivity(W/mK)"}
    if not logarithmic:
        return values
    return np.exp(values) - 1e-6 if inverse else np.log(np.maximum(values, 0.0) + 1e-6)


def models(config: RunConfig) -> dict[str, object]:
    # Hyperparameters not specified in the main article are explicit baselines.
    return {
        "RidgeReg": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "KNNR": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5)),
        "SVR": make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1)),
        "GPR": GaussianProcessRegressor(kernel=DotProduct() + WhiteKernel(), random_state=config.seed),
        "FCNN": make_pipeline(
            StandardScaler(),
            MLPRegressor(hidden_layer_sizes=(128, 64), max_iter=300, random_state=config.seed, early_stopping=True),
        ),
        "XGB": XGBRegressor(
            max_depth=config.xgb_depth,
            n_estimators=100 if config.quick else config.xgb_estimators,
            learning_rate=0.1,
            objective="reg:squarederror",
            n_jobs=-1,
            random_state=config.seed,
        ),
    }


def fit_predict(model: object, x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray) -> np.ndarray:
    fitted = clone(model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted.fit(x_train, y_train)
    return np.asarray(fitted.predict(x_test), dtype=float)


def simd_transform(
    x_train: np.ndarray,
    y_train: np.ndarray,
    systems_train: np.ndarray,
    x_test: np.ndarray,
    systems_test: np.ndarray,
    formulas_test: Iterable[str],
    k: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, list[float]]]:
    """Generate Eq. (6) SIMD features from training/source material clusters."""
    attrs = atomic_attributes()
    clusters: dict[str, dict[str, object]] = {}
    for system in sorted(set(systems_train)):
        mask = systems_train == system
        cx, cy = x_train[mask], y_train[mask]
        try:
            system_vector = np.linalg.lstsq(cx, cy, rcond=-1)[0]
        except np.linalg.LinAlgError:
            system_vector = np.zeros(cx.shape[1])
        stats = np.array([cy.mean(), cy.std(), cy.min(), cy.max()])
        clusters[str(system)] = {
            "vector": system_vector,
            "stats": stats,
            "anchor": anchor_vector(str(system), attrs),
        }
    system_ids = list(clusters)
    raw_vectors = np.vstack([clusters[s]["vector"] for s in system_ids])
    if raw_vectors.shape[0] > 1:
        raw_vectors = StandardScaler().fit_transform(raw_vectors)
    for index, system in enumerate(system_ids):
        clusters[system]["vector"] = raw_vectors[index]
    anchors = np.vstack([clusters[s]["anchor"] for s in system_ids])

    def one(system: str, formula: str, original: np.ndarray) -> np.ndarray:
        if system in clusters:
            selected = [clusters[system]]
            weights = np.ones(1)
        else:
            query = anchor_vector(formula, attrs)
            distances = np.sum((anchors - query) ** 2, axis=1) + 1e-9
            indices = np.argsort(distances)[: min(k, len(distances))]
            weights = 1.0 / distances[indices]
            weights /= weights.sum()
            selected = [clusters[system_ids[index]] for index in indices]
        system_vector = sum(w * item["vector"] for w, item in zip(weights, selected))
        stats = sum(w * item["stats"] for w, item in zip(weights, selected))
        return np.concatenate((original, system_vector, stats))

    train_z = np.vstack([
        one(str(system), str(system), x_train[index]) for index, system in enumerate(systems_train)
    ])
    test_z = np.vstack([
        one(str(system), formula, x_test[index])
        for index, (system, formula) in enumerate(zip(systems_test, formulas_test))
    ])
    metadata = {system: np.asarray(value["stats"]).tolist() for system, value in clusters.items()}
    return train_z, test_z, metadata


def save_scores(rows: list[dict], output: Path, filename: str) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame.to_csv(output / filename, index=False)
    frame.to_excel(output / filename.replace(".csv", ".xlsx"), index=False)
    return frame


def interpolation(frame: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    output = config.output / "interpolation"
    output.mkdir(parents=True, exist_ok=True)
    x = sparse_features(frame)
    folds = list(KFold(n_splits=config.folds, shuffle=True, random_state=config.seed).split(x))
    prediction_rows, score_rows = [], []
    model_set = models(config)
    if config.quick:
        model_set = {name: model_set[name] for name in ("RidgeReg", "KNNR", "XGB")}
    for target_index, target in enumerate(TARGETS):
        y = transformed_target(frame[target].to_numpy(float), target)
        for model_name, model in model_set.items():
            fold_scores = []
            for fold, (train, test) in enumerate(folds):
                # GPR is O(n^3); use a deterministic 1k subset in quick-like baseline mode.
                train_fit = train
                if model_name == "GPR" and len(train_fit) > 1000:
                    train_fit = train_fit[:1000]
                prediction = fit_predict(model, x[train_fit], y[train_fit], x[test])
                mae, score = mean_absolute_error(y[test], prediction), r2_score(y[test], prediction)
                fold_scores.append((mae, score))
                for i, predicted in zip(test, prediction):
                    prediction_rows.append({
                        "target": DISPLAY_TARGETS[target_index], "model": model_name, "fold": fold,
                        "formula": frame.iloc[i]["formula"], "temperature": frame.iloc[i]["temperature"],
                        "actual": transformed_target([y[i]], target, True)[0],
                        "predicted": transformed_target([predicted], target, True)[0],
                    })
            score_rows.append({
                "target": DISPLAY_TARGETS[target_index], "model": model_name,
                "MAE_mean": np.mean([item[0] for item in fold_scores]),
                "MAE_std": np.std([item[0] for item in fold_scores]),
                "R2_mean": np.mean([item[1] for item in fold_scores]),
                "R2_std": np.std([item[1] for item in fold_scores]),
            })
    scores = save_scores(score_rows, output, "table2_reproduction.csv")
    pd.DataFrame(prediction_rows).to_csv(output / "oof_predictions.csv", index=False)
    plot_regression(pd.DataFrame(prediction_rows), output / "figure1.png")
    return scores


def split_groups(frame: pd.DataFrame, folds: int, seed: int):
    systems = np.asarray(sorted(frame["system"].unique()))
    np.random.default_rng(seed).shuffle(systems)
    assignments = {system: i % folds for i, system in enumerate(systems)}
    fold_ids = frame["system"].map(assignments).to_numpy()
    for fold in range(folds):
        test = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero(fold_ids != fold)
        yield train, test


def extrapolation(frame: pd.DataFrame, config: RunConfig) -> pd.DataFrame:
    output = config.output / "extrapolation"
    output.mkdir(parents=True, exist_ok=True)
    source = load_source(config.source) if config.source else None
    x = sparse_features(frame)
    y = frame["ZT"].to_numpy(float)
    source_x = sparse_features(source) if source is not None else None
    source_y = source["ZT"].to_numpy(float) if source is not None else None
    rows, all_oof = [], []
    variants = ["FCNN", "XGB"] if config.quick else ["FCNN", "XGB"]
    for fold, (train, test) in enumerate(split_groups(frame, config.folds, config.seed)):
        x_train, y_train = x[train], y[train]
        systems_train = frame.iloc[train]["system"].to_numpy()
        if source is not None:
            x_train = np.vstack((x_train, source_x))
            y_train = np.concatenate((y_train, source_y))
            systems_train = np.concatenate((systems_train, source["system"].to_numpy()))
        for variant in variants:
            base = models(config)[variant]
            baseline = fit_predict(base, x[train], y[train], x[test])
            all_oof.append((fold, "baseline_" + variant, test, baseline))
            if source is not None:
                merged = fit_predict(base, x_train, y_train, x[test])
                all_oof.append((fold, variant + "d", test, merged))
                if variant == "FCNN":
                    pre = clone(base)
                    pre.fit(source_x, source_y)
                    pre_pred = np.asarray(pre.fit(x[train], y[train]).predict(x[test]))
                    all_oof.append((fold, "FCNNf", test, pre_pred))
        if source is not None:
            train_z, test_z, _ = simd_transform(
                x_train, y_train, systems_train, x[test],
                frame.iloc[test]["system"].to_numpy(), frame.iloc[test]["formula"], config.simd_k,
            )
            simd_pred = fit_predict(models(config)["XGB"], train_z, y_train, test_z)
            all_oof.append((fold, "SXGBd", test, simd_pred))
    methods = sorted({item[1] for item in all_oof})
    for method in methods:
        observed = []
        predicted = []
        fold_values = []
        for fold, name, test, pred in all_oof:
            if name != method:
                continue
            score = r2_score(y[test], pred)
            fold_values.append(score)
            observed.extend(y[test])
            predicted.extend(pred)
        rows.append({"method": method, "R2_mean": np.mean(fold_values), "R2_std": np.std(fold_values),
                     "MAE": mean_absolute_error(observed, predicted)})
        for index, (actual, pred) in enumerate(zip(observed, predicted)):
            # Detailed row/fold identity is retained in the OOF file below.
            pass
    scores = save_scores(rows, output, "table3_reproduction.csv")
    detail = []
    for fold, method, test, pred in all_oof:
        for index, value in zip(test, pred):
            detail.append({"fold": fold, "method": method, "formula": frame.iloc[index]["formula"],
                           "temperature": frame.iloc[index]["temperature"], "system": frame.iloc[index]["system"],
                           "actual": y[index], "predicted": value, "absolute_error": abs(y[index] - value)})
    details = pd.DataFrame(detail)
    details.to_csv(output / "oof_predictions.csv", index=False)
    plot_screening(details, output)
    return scores


def plot_regression(predictions: pd.DataFrame, path: Path) -> None:
    xgb = predictions[predictions["model"] == "XGB"]
    if xgb.empty:
        return
    figure, axes = plt.subplots(2, 2, figsize=(10, 9))
    for axis, target in zip(axes.flat, DISPLAY_TARGETS):
        subset = xgb[xgb["target"] == target]
        if subset.empty:
            continue
        axis.scatter(subset["actual"], subset["predicted"], s=8, alpha=0.35)
        lo, hi = min(subset["actual"].min(), subset["predicted"].min()), max(subset["actual"].max(), subset["predicted"].max())
        axis.plot([lo, hi], [lo, hi], "k--", lw=1)
        axis.set(xlabel=f"Experimental {target}", ylabel=f"Predicted {target}", title=target)
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def plot_screening(details: pd.DataFrame, output: Path) -> None:
    methods = [m for m in ("XGBd", "SXGBd") if m in set(details["method"])]
    tasks = [("ZT >= 1.5", details),
             ("290 <= T <= 310, ZT >= 0.5", details[details.temperature.between(290, 310)]),
             ("300 <= T <= 600, ZT >= 0.8", details[details.temperature.between(300, 600)]),
             ("T >= 600, ZT >= 1.5", details[details.temperature >= 600])]
    records = []
    for label, rows in tasks:
        threshold = 0.5 if label.startswith("290") else 0.8 if label.startswith("300") else 1.5
        for method in methods:
            subset = rows[rows.method == method]
            if subset.empty:
                continue
            truth, pred = subset.actual >= threshold, subset.predicted >= threshold
            records.append({"task": label, "method": method, "f1": f1_score(truth, pred),
                            "TN": int(((~truth) & (~pred)).sum()), "FP": int(((~truth) & pred).sum()),
                            "FN": int((truth & (~pred)).sum()), "TP": int((truth & pred).sum())})
            if label == "ZT >= 1.5":
                figure, axis = plt.subplots()
                ConfusionMatrixDisplay.from_predictions(truth, pred, ax=axis, colorbar=False)
                axis.set_title(f"{method}, F1={f1_score(truth, pred):.2f}")
                figure.tight_layout()
                figure.savefig(output / f"figure4_{method}.png", dpi=180)
                plt.close(figure)
    pd.DataFrame(records).to_csv(output / "screening_metrics.csv", index=False)


def virtual_doping(frame: pd.DataFrame, config: RunConfig) -> None:
    output = config.output / "virtual_doping"
    output.mkdir(parents=True, exist_ok=True)
    if config.source:
        source = load_source(config.source)
        training = pd.concat([frame[["formula", "temperature", "ZT", "system"]], source], ignore_index=True)
    else:
        training = frame[["formula", "temperature", "ZT", "system"]]
    host = "Bi0.5Sb1.5Te3"
    dopants = ELEMENTS[:100]
    concentrations = [0.001, 0.01, 0.1] if config.quick else np.arange(0.001, 0.101, 0.001)
    temperatures = [300, 400, 600, 800] if config.quick else list(range(300, 801, 50))
    candidates = pd.DataFrame([
        {"formula": f"{host}{element}{concentration:g}", "temperature": temp}
        for element in dopants for concentration in concentrations for temp in temperatures
    ])
    candidates["system"] = candidates.formula.map(pristine_formula)
    train_x, candidate_x = sparse_features(training), sparse_features(candidates)
    train_y = training.ZT.to_numpy(float)
    train_z, candidate_z, _ = simd_transform(
        train_x, train_y, training.system.to_numpy(), candidate_x,
        candidates.system.to_numpy(), candidates.formula, config.simd_k,
    )
    candidates["predicted_ZT"] = fit_predict(models(config)["XGB"], train_z, train_y, candidate_z)
    top = candidates.sort_values(["temperature", "predicted_ZT"], ascending=[True, False]).groupby("temperature").head(max(1, len(dopants) * len(concentrations) // 10))
    candidates.to_csv(output / "virtual_dopant_predictions.csv", index=False)
    top.to_csv(output / "top_10_percent.csv", index=False)
    for dopant in ("Ag", "Ti"):
        selected = candidates[candidates.formula.str.contains(dopant)].copy()
        if selected.empty:
            continue
        curve = selected.groupby("temperature").predicted_ZT.agg(["min", "max"])
        figure, axis = plt.subplots()
        axis.plot(curve.index, curve["max"], label=f"highest {dopant}")
        axis.plot(curve.index, curve["min"], label=f"lowest {dopant}")
        axis.set(xlabel="Temperature (K)", ylabel="Predicted ZT")
        axis.legend()
        figure.tight_layout()
        figure.savefig(output / f"figure6_{dopant}.png", dpi=180)
        plt.close(figure)


def k_sensitivity(frame: pd.DataFrame, config: RunConfig) -> None:
    output = config.output / "k_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    source = load_source(config.source) if config.source else None
    if source is None:
        warnings.warn("--source was not supplied: K sensitivity uses ESTM only, not the 2,201 Starry clusters.")
    train_pool = pd.concat([frame[["formula", "temperature", "ZT", "system"]], source], ignore_index=True) if source is not None else frame
    ks = ([1, 2, 4] if config.quick else list(range(1, 9)) + [16, 32, 64, 128, 256, 512, 1024, 2048])
    rows = []
    for fold, (train, test) in enumerate(split_groups(frame, config.folds, config.seed)):
        base = frame.iloc[train]
        for m in ([128] if config.quick else [128, 256, 512]):
            if source is not None:
                source_groups = source[source.system.isin(pd.Series(source.system.unique()).sample(n=min(m, source.system.nunique()), random_state=config.seed))]
                merged = pd.concat([base, source_groups], ignore_index=True)
            else:
                merged = base[base.system.isin(pd.Series(base.system.unique()).sample(n=min(m, base.system.nunique()), random_state=config.seed))]
            x_train, x_test = sparse_features(merged), sparse_features(frame.iloc[test])
            y_train = merged.ZT.to_numpy(float)
            for k in ks:
                z_train, z_test, _ = simd_transform(
                    x_train, y_train, merged.system.to_numpy(), x_test,
                    frame.iloc[test].system.to_numpy(), frame.iloc[test].formula, k,
                )
                pred = fit_predict(models(config)["XGB"], z_train, y_train, z_test)
                rows.append({"fold": fold, "systems": merged.system.nunique(), "K": k,
                             "R2": r2_score(frame.iloc[test].ZT, pred)})
    summary = pd.DataFrame(rows).groupby(["systems", "K"], as_index=False).R2.mean()
    summary.to_csv(output / "figure7_data.csv", index=False)
    figure, axis = plt.subplots()
    for systems, subset in summary.groupby("systems"):
        axis.plot(subset.K, subset.R2, marker="o", label=f"m={systems}")
    axis.set(xscale="log", xlabel="Number of nearest material clusters (K)", ylabel="R2")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output / "figure7.png", dpi=180)
    plt.close(figure)


def chemical_space(frame: pd.DataFrame, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    x = sparse_features(frame)[:, :100]
    coordinates = PCA(n_components=2, random_state=SEED).fit_transform(x)
    figure, axis = plt.subplots(figsize=(8, 7))
    points = axis.scatter(coordinates[:, 0], coordinates[:, 1], c=frame.ZT, cmap="viridis", s=8)
    figure.colorbar(points, ax=axis, label="Experimental ZT")
    selected = frame.system.str.contains("Mg1.*Si|Mg1.*Ge", regex=True)
    if selected.any():
        axis.scatter(coordinates[selected, 0], coordinates[selected, 1], facecolors="none", edgecolors="red", s=25, label="Mg/Ge/Si systems")
        axis.legend()
    axis.set(xlabel="Sparse-encoding PC1", ylabel="Sparse-encoding PC2", title="Figure 8-style chemical space")
    figure.tight_layout()
    figure.savefig(output / "figure8.png", dpi=180)
    plt.close(figure)
    pd.DataFrame({"PC1": coordinates[:, 0], "PC2": coordinates[:, 1], "formula": frame.formula,
                  "system": frame.system, "ZT": frame.ZT}).to_csv(output / "figure8_coordinates.csv", index=False)


def run(args: argparse.Namespace) -> None:
    config = RunConfig(
        data=Path(args.data).resolve(), source=Path(args.source).resolve() if args.source else None,
        output=Path(args.output).resolve(), folds=args.folds, seed=args.seed, quick=args.quick,
        xgb_estimators=args.xgb_estimators, xgb_depth=args.xgb_depth, simd_k=args.simd_k,
    )
    config.output.mkdir(parents=True, exist_ok=True)
    frame = load_estm(config.data)
    (config.output / "dataset_summary.json").write_text(json.dumps({
        "rows": len(frame), "unique_materials": frame.formula.nunique(),
        "material_systems": frame.system.nunique(), "temperature_min": float(frame.temperature.min()),
        "temperature_max": float(frame.temperature.max()), "source": str(config.source) if config.source else None,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    requested = {args.experiment} if args.experiment != "all" else {
        "interpolation", "extrapolation", "virtual-doping", "k-sensitivity", "chemical-space"
    }
    if "interpolation" in requested:
        interpolation(frame, config)
    if "extrapolation" in requested:
        extrapolation(frame, config)
    if "virtual-doping" in requested:
        virtual_doping(frame, config)
    if "k-sensitivity" in requested:
        k_sensitivity(frame, config)
    if "chemical-space" in requested:
        chemical_space(frame, config.output / "chemical_space")
    print(f"Completed {', '.join(sorted(requested))}. Results: {config.output}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--experiment", default="all", choices=["all", "interpolation", "extrapolation", "virtual-doping", "k-sensitivity", "chemical-space"])
    result.add_argument("--data", default=str(DEFAULT_DATA))
    result.add_argument("--source", default=None, help="Full Starry workbook, or the supplied example source for a smoke test")
    result.add_argument("--output", default=str(DEFAULT_OUT))
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=SEED)
    result.add_argument("--quick", action="store_true", help="Reduced model/K grid for validation rather than paper-scale execution")
    result.add_argument("--simd-k", type=int, default=1)
    result.add_argument("--xgb-estimators", type=int, default=700)
    result.add_argument("--xgb-depth", type=int, default=7)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
