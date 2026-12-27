from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from reproduce import load_estm, pristine_formula, sparse_features, tabpfn_slot_features

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def estm() -> pd.DataFrame:
    return load_estm(ROOT / "dataset" / "estm.xlsx")


def test_estm_paper_counts(estm: pd.DataFrame) -> None:
    assert len(estm) == 5205
    assert estm["formula"].nunique() == 880
    assert (sparse_features(estm)[:, :100] != 0).any(axis=0).sum() == 65
    assert int((estm["ZT"] >= 1.5).sum()) == 44
    assert estm["temperature"].min() == 10
    assert estm["temperature"].max() == 1275


def test_sparse_encoding_and_system_rule() -> None:
    frame = pd.DataFrame({"formula": ["Cu0.1SnSe", "SnS0.91Se0.09"], "temperature": [300, 400]})
    vector = sparse_features(frame)
    assert vector.shape == (2, 101)
    assert vector[0, 28] == pytest.approx(0.1)
    assert vector[0, 49] == pytest.approx(1.0)
    assert vector[0, 33] == pytest.approx(1.0)
    assert pristine_formula("SnS0.91Se0.09") == "S1Sn1"
    assert pristine_formula("SnS0.88Se0.12") == "S1Sn1"


def test_tabpfn_slot_encoding() -> None:
    frame = pd.DataFrame({"formula": ["CaCO3", "BiSb(Se0.92Br0.08)3"], "temperature": [300, 400]})
    slot = tabpfn_slot_features(frame)
    fraction = tabpfn_slot_features(frame, include_fraction=True)
    assert slot.shape == (2, 22)
    assert fraction.shape == (2, 32)
    assert slot.iloc[0][[f"amount_{index}" for index in range(1, 11)]].astype(float).sum() == 5.0
    assert fraction.iloc[0][[f"fraction_{index}" for index in range(1, 11)]].astype(float).sum() == pytest.approx(1.0)
    assert slot.loc[0, "element_4"] == "__MISSING__"


def test_strict_family_fold_isolation() -> None:
    membership = pd.read_csv(ROOT / "results" / "expe_2_starry" / "fold_membership.csv")
    assert membership[membership["split"] == "test"].groupby("row_id").size().eq(1).all()
    for fold, rows in membership.groupby("fold"):
        train = set(rows.loc[rows["split"] == "train", "family"])
        test = set(rows.loc[rows["split"] == "test", "family"])
        assert not train & test, f"family leakage in fold {fold}"


def test_experiment_1_complete_oof() -> None:
    predictions = pd.read_csv(ROOT / "results" / "expe_1" / "oof_predictions.csv")
    comparison = pd.read_csv(ROOT / "results" / "expe_1" / "comparison.csv")
    assert len(comparison) == 40
    assert len(predictions) == 208200
    assert comparison.loc[comparison["method"].str.contains("TabPFN"), "method"].str.contains("10-slot").all()
    assert not predictions.duplicated(["target", "method", "row_id"]).any()
    assert predictions.groupby(["target", "method"])["row_id"].nunique().eq(5205).all()
    assert np.isfinite(predictions[["actual_original", "predicted_original"]].to_numpy()).all()


@pytest.mark.parametrize(("protocol", "method_count"), [("strict", 20), ("original-compatible", 15)])
def test_experiment_2_complete_oof(protocol: str, method_count: int) -> None:
    root = ROOT / "results" / "expe_2_consolidated" / protocol
    predictions = pd.read_csv(root / "oof_predictions.csv")
    assert predictions["method"].nunique() == method_count
    tabpfn_methods = predictions.loc[predictions["method"].str.contains("TabPFN"), "method"].unique()
    assert len(tabpfn_methods) > 0
    assert all("10-slot" in method for method in tabpfn_methods)
    assert predictions.groupby("method")["row_id"].nunique().eq(5205).all()
    assert not predictions.duplicated(["method", "row_id"]).any()
    actual = predictions.sort_values(["method", "row_id"])[["method", "row_id", "actual_ZT"]]
    per_method = actual.groupby("method")["actual_ZT"].apply(np.asarray)
    reference = per_method.iloc[0]
    assert all(np.allclose(values, reference, rtol=0.0, atol=0.0) for values in per_method)


@pytest.mark.parametrize(("name", "method_count"), [
    ("consolidated-strict", 20),
    ("consolidated-original-compatible", 15),
])
def test_experiment_3_metrics_are_consistent(name: str, method_count: int) -> None:
    root = ROOT / "results" / "expe_3" / name
    pooled = pd.read_csv(root / "pooled_metrics.csv")
    predictions = pd.read_csv(root / "screening_predictions.csv")
    assert len(pooled) == method_count * 4
    assert np.isfinite(pooled[["accuracy", "precision", "recall", "f1", "pr_auc", "roc_auc"]]).all().all()
    assert (pooled["TP"] + pooled["FP"] + pooled["FN"] + pooled["TN"] == pooled["total_samples"]).all()
    actual_counts = predictions.groupby(["task", "method"]).size().sort_index()
    expected_counts = pooled.set_index(["task", "method"])["total_samples"].sort_index()
    assert actual_counts.equals(expected_counts)


def test_experiment_4_candidate_grid_and_context() -> None:
    root = ROOT / "results" / "expe_4"
    predictions = pd.read_csv(root / "virtual_dopant_predictions.csv")
    assert len(predictions) == 550000
    assert predictions["method"].nunique() == 5
    assert not predictions.duplicated(["method", "dopant", "concentration", "temperature"]).any()
    at_300 = predictions[predictions["temperature"] == 300]
    assert at_300["formula"].nunique() == 10000

    membership = pd.read_csv(root / "tabpfn_context_membership.csv")
    assert membership.groupby(["model", "context_source"]).size().to_dict() == {
        ("TabPFN 10-slot ESTM only", "ESTM"): 3564,
        ("TabPFN 10-slot + Starry KNN", "ESTM"): 3564,
        ("TabPFN 10-slot + Starry KNN", "Starry"): 4000,
    }
    config = json.loads((root / "config.json").read_text())
    assert len(config["checkpoint_sha256"]) == 64


def test_balanced_tabpfn_contexts_are_exactly_one_to_one() -> None:
    audit = pd.read_csv(ROOT / "results" / "expe_3_tabpfn_balanced" / "context_balance_audit.csv")
    balanced = audit[audit["balance_setting"] == "balanced-1:1"]
    assert len(balanced) > 0
    assert balanced["negative_rows"].eq(balanced["positive_rows"]).all()


def test_tabpfn_representation_ablations_complete() -> None:
    slot = pd.read_csv(ROOT / "results" / "tabpfn_slot_ablation" / "comparison.csv")
    categorical = pd.read_csv(ROOT / "results" / "tabpfn_categorical_control" / "comparison.csv")
    assert len(slot) == 6
    assert set(slot["representation"]) == {"10-slot", "6-slot", "6-slot-fraction"}
    assert set(categorical["mode"]) == {"explicit-category", "auto-detect"}
    assert np.isfinite(slot[["R2_mean", "MAE_mean"]]).all().all()


def test_publication_summary_artifacts_exist() -> None:
    root = ROOT / "results" / "project_summary"
    report = (root / "report.md").read_text(encoding="utf-8")
    manifest = pd.read_csv(root / "artifact_manifest.csv")
    assert "## Experiment 1" in report and "## Literature Validation Status" in report
    assert len(manifest) > 1000
    assert set(manifest["suffix"]) >= {".csv", ".json", ".png", ".pdf", ".md"}


def test_representation_outputs_are_finite_and_oof() -> None:
    root = ROOT / "results" / "representation"
    metrics = pd.read_csv(root / "probe_comparison.csv")
    assert len(metrics) == 3
    assert np.isfinite(metrics[["MAE_mean", "RMSE_mean", "R2_mean"]]).all().all()
    expected = {0: (3523, 1682), 1: (3667, 1538), 2: (3220, 1985)}
    for fold, (train_rows, test_rows) in expected.items():
        arrays = np.load(root / f"fold_{fold}_embeddings.npz")
        assert arrays["train"].shape == (train_rows, 1024)
        assert arrays["test"].shape == (test_rows, 1024)
