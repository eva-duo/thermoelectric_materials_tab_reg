"""TabPFGen core experiments on the ESTM thermoelectric dataset.

This script compares XGB on original chemistry-system holdouts with XGB trained
on the original data augmented by candidates generated with local TabPFN v3.5.
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from chemparse import parse_formula
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from tabpfgen import ELEMENTS, TabPFGen, TabPFGenConfig

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "dataset" / "estm.xlsx"
DEFAULT_WEIGHTS = Path(
    r"C:\Users\15728\.cache\huggingface\hub\models--Prior-Labs--tabpfn_3_5"
    r"\snapshots\06bf2ba35c80a92a3b9abb436b99cf49e7a0365e"
    r"\tabpfn-v3.5-20260909.safetensors"
)


def pristine_formula(formula: str) -> str:
    try:
        parsed = parse_formula(str(formula))
        kept = [(e, round(float(v))) for e, v in parsed.items()
                if e in ELEMENTS and float(v) >= 0.5]
        return "".join(f"{e}{n}" for e, n in sorted(kept) if n > 0)
    except Exception:
        return ""


def load_estm(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path, engine="openpyxl")
    frame = frame.loc[:, ~frame.columns.astype(str).str.startswith("Unnamed")]
    aliases = {str(c).strip().lower(): c for c in frame.columns}
    formula = aliases.get("formula")
    temperature = aliases.get("temperature(k)")
    zt = next((aliases[c] for c in aliases if c == "zt"), None)
    if formula is None or temperature is None or zt is None:
        raise ValueError(f"Expected Formula, temperature(K), ZT; found {list(frame.columns)}")

    frame = frame.rename(columns={formula: "formula", temperature: "temperature", zt: "ZT"}).copy()
    frame["formula"] = frame["formula"].astype(str).str.replace(" ", "", regex=False)
    frame["temperature"] = pd.to_numeric(frame["temperature"], errors="coerce")
    frame["ZT"] = pd.to_numeric(frame["ZT"], errors="coerce")
    frame = frame.dropna(subset=["formula", "temperature", "ZT"])
    frame["system"] = frame["formula"].map(pristine_formula)
    frame = frame[frame["system"] != ""].reset_index(drop=True)
    return frame


def sparse_features(frame: pd.DataFrame) -> np.ndarray:
    x = np.zeros((len(frame), len(ELEMENTS) + 1), dtype=np.float32)
    for i, formula in enumerate(frame["formula"]):
        parsed = parse_formula(str(formula))
        for element, ratio in parsed.items():
            if element in ELEMENTS:
                x[i, ELEMENTS.index(element)] = float(ratio)
    x[:, -1] = frame["temperature"].to_numpy(dtype=np.float32)
    return x


def normalize_features(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    low = x.min(axis=0)
    scale = np.maximum(x.max(axis=0) - low, 1e-8)
    return (x - low) / scale, low, scale


def inverse_normalize(x: np.ndarray, low: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return x * scale + low


def decode_formula(row: np.ndarray, max_elements: int = 8) -> str:
    values = row[:len(ELEMENTS)]
    indices = np.argsort(values)[::-1][:max_elements]
    parts = []
    for i in indices:
        ratio = float(values[i])
        if ratio <= 0.002:
            continue
        symbol = ELEMENTS[i]
        parts.append(f"{symbol}{ratio:.4f}".replace(".0000", ""))
    return "".join(parts)


def balanced_context_indices(y: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    n_positive = min(len(positive), limit // 2)
    n_negative = min(len(negative), limit - n_positive)
    selected = []
    if n_positive:
        selected.extend(rng.choice(positive, n_positive, replace=False).tolist())
    if n_negative:
        selected.extend(rng.choice(negative, n_negative, replace=False).tolist())
    return np.asarray(selected, dtype=int)


def group_split(frame: pd.DataFrame, n_splits: int, seed: int):
    systems = np.asarray(sorted(frame["system"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(systems)
    assignment = {system: i % n_splits for i, system in enumerate(systems)}
    fold_ids = frame["system"].map(assignment).to_numpy()
    for fold in range(n_splits):
        test = np.flatnonzero(fold_ids == fold)
        train = np.flatnonzero(fold_ids != fold)
        yield train, test


def xgb_model(seed: int) -> XGBRegressor:
    return XGBRegressor(
        max_depth=7,
        n_estimators=700,
        learning_rate=0.1,
        objective="reg:squarederror",
        n_jobs=-1,
        random_state=seed,
    )


def run(args: argparse.Namespace) -> None:
    data_path = Path(args.data).resolve()
    weights_path = Path(args.weights).resolve()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    frame = load_estm(data_path)
    raw_x = sparse_features(frame)
    pca_components = min(args.pca_components, raw_x.shape[1], len(raw_x) - 1)
    pca = PCA(n_components=pca_components, random_state=args.seed)
    pca_x = pca.fit_transform(raw_x)
    x, low, scale = normalize_features(pca_x)
    zt = frame["ZT"].to_numpy(dtype=np.float32)
    y_binary = (zt >= args.threshold).astype(np.int64)

    frame.to_csv(output / "estm_loaded.csv", index=False)
    (output / "summary.json").write_text(json.dumps({
        "rows": len(frame), "unique_materials": int(frame["formula"].nunique()),
        "systems": int(frame["system"].nunique()),
        "threshold_ZT": args.threshold,
        "positive_rows": int(y_binary.sum()),
        "negative_rows": int((1 - y_binary).sum()),
        "weights": str(weights_path),
        "variant": "TabPFGencore",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    config = TabPFGenConfig(
        model_path=weights_path,
        target_label=1,
        steps=args.steps,
        batch_size=args.batch_size,
        init_noise=args.init_noise,
        sgld_alpha=args.sgld_alpha,
        sgld_sigma=args.sgld_sigma,
        context_limit=args.context_limit,
        finite_difference_eps=args.finite_difference_eps,
        seed=args.seed,
        device=args.device,
    )
    sampler = TabPFGen(config)

    candidate_parts = []
    rows = []

    for fold, (train, test) in enumerate(group_split(frame, args.folds, args.seed)):
        train_x = x[train]
        train_y = y_binary[train]
        test_x = x[test]
        test_y = zt[test]

        baseline = xgb_model(args.seed)
        baseline.fit(raw_x[train], zt[train])
        baseline_pred = baseline.predict(raw_x[test])

        sampler.rng = np.random.default_rng(args.seed + fold)
        generated, diagnostics = sampler.generate(train_x, train_y)
        generated_pca = inverse_normalize(generated, low, scale)
        generated_raw = pca.inverse_transform(generated_pca)
        generated_raw[:, :-1] = np.clip(generated_raw[:, :-1], 0.0, None)
        generated_raw[:, -1] = np.clip(generated_raw[:, -1], 10.0, 1275.0)
        candidate_teacher_zt = baseline.predict(generated_raw)

        for i, normalized in enumerate(generated):
            decoded = decode_formula(generated_raw[i])
            if not decoded:
                decoded = decode_formula(generated_raw[i], max_elements=3)
            candidate_parts.append({
                "fold": fold,
                "candidate_index": i,
                "formula": decoded,
                "temperature": float(generated_raw[i, -1]),
                "teacher_predicted_ZT": float(candidate_teacher_zt[i]),
            })

        augmented_x = np.vstack([raw_x[train], generated_raw])
        augmented_y = np.concatenate([zt[train], candidate_teacher_zt])
        augmented = xgb_model(args.seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            augmented.fit(augmented_x, augmented_y)
        augmented_pred = augmented.predict(raw_x[test])

        for i, index in enumerate(test):
            rows.append({
                "fold": fold,
                "formula": frame.iloc[index]["formula"],
                "system": frame.iloc[index]["system"],
                "temperature": frame.iloc[index]["temperature"],
                "actual_ZT": test_y[i],
                "baseline_pred": baseline_pred[i],
                "tabpfgen_augmented_pred": augmented_pred[i],
            })

        fold_rows = pd.DataFrame([r for r in rows if r["fold"] == fold])
        fold_rows.to_csv(output / f"fold_{fold}_predictions.csv", index=False)
        pd.DataFrame([diagnostics]).to_csv(output / f"fold_{fold}_tabpfgen_diagnostics.csv", index=False)

    predictions = pd.DataFrame(rows)
    predictions.to_csv(output / "oof_predictions.csv", index=False)
    candidates = pd.DataFrame(candidate_parts)
    candidates.to_csv(output / "generated_candidates.csv", index=False)

    summary = []
    for method in ("baseline_pred", "tabpfgen_augmented_pred"):
        fold_scores = []
        for fold, frame_fold in predictions.groupby("fold"):
            fold_scores.append({
                "R2": r2_score(frame_fold["actual_ZT"], frame_fold[method]),
                "MAE": mean_absolute_error(frame_fold["actual_ZT"], frame_fold[method]),
            })
        summary.append({
            "method": method,
            "R2_mean": float(np.mean([s["R2"] for s in fold_scores])),
            "R2_std": float(np.std([s["R2"] for s in fold_scores])),
            "MAE_mean": float(np.mean([s["MAE"] for s in fold_scores])),
            "MAE_std": float(np.std([s["MAE"] for s in fold_scores])),
        })
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(output / "comparison.csv", index=False)
    print(summary_frame.to_string(index=False))
    print(f"Results written to {output}")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--data", default=str(DEFAULT_DATA))
    result.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    result.add_argument("--output", default=str(ROOT / "results" / "tabpfgen"))
    result.add_argument("--threshold", type=float, default=1.5)
    result.add_argument("--folds", type=int, default=3)
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cpu")
    result.add_argument("--steps", type=int, default=100)
    result.add_argument("--batch-size", type=int, default=64)
    result.add_argument("--init-noise", type=float, default=0.01)
    result.add_argument("--sgld-alpha", type=float, default=0.01)
    result.add_argument("--sgld-sigma", type=float, default=0.01)
    result.add_argument("--context-limit", type=int, default=2000)
    result.add_argument("--finite-difference-eps", type=float, default=0.002)
    result.add_argument("--pca-components", type=int, default=32)
    return result


if __name__ == "__main__":
    run(parser().parse_args())
