import importlib.util
from pathlib import Path

import pandas as pd


TRAINER_PATH = Path(
    "/Users/varantzanoyan/repos/chronon/python/test/canary/model_examples/ctr_model/trainer/train.py"
)


def _load_trainer_module():
    spec = importlib.util.spec_from_file_location("ctr_trainer", TRAINER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_prepare_feature_frame_handles_nullable_booleans():
    trainer = _load_trainer_module()
    df = pd.DataFrame(
        {
            "bool_feature": pd.array([True, None, False], dtype="boolean"),
            "numeric_feature": [1.5, None, 3.5],
        }
    )

    prepared = trainer._prepare_feature_frame(df, ["bool_feature", "numeric_feature"])

    assert list(prepared.columns) == ["bool_feature", "numeric_feature"]
    assert prepared["bool_feature"].tolist() == [1.0, 0.0, 0.0]
    assert prepared["numeric_feature"].tolist() == [1.5, 0.0, 3.5]
    assert all(str(dtype) == "float64" for dtype in prepared.dtypes)


def test_build_training_query_uses_selected_columns():
    trainer = _load_trainer_module()

    query = trainer._build_training_query(
        "data.training_table",
        "2026-05-07",
        "2026-05-08",
        ["feature_a", "feature_b", "label", "ds"],
    )

    assert "`feature_a`" in query
    assert "`feature_b`" in query
    assert "`label`" in query
    assert "`ds`" in query
    assert "SELECT *" not in query


def test_build_training_query_uses_selected_selects_with_aliases():
    trainer = _load_trainer_module()

    query = trainer._build_training_query(
        "data.training_table",
        "2026-05-07",
        "2026-05-08",
        None,
        {
            "feature_a": "source_feature_a",
            "listing_price_cents": "listing_id_price_cents",
            "label": "label",
            "ds": "ds",
        },
    )

    assert "`source_feature_a` AS `feature_a`" in query
    assert "`listing_id_price_cents` AS `listing_price_cents`" in query
    assert "`label` AS `label`" in query
    assert "`ds` AS `ds`" in query


def test_resolve_selected_columns_uses_feature_columns_with_label_and_ds():
    trainer = _load_trainer_module()

    resolved = trainer._resolve_selected_columns(
        None,
        ["feature_a", "feature_b"],
    )

    assert resolved == ["feature_a", "feature_b", "label", "ds"]


def test_binary_classification_metrics_are_emitted():
    trainer = _load_trainer_module()

    metrics = trainer._binary_classification_metrics(
        [1, 0, 1, 0],
        [0.9, 0.8, 0.4, 0.1],
        threshold=0.5,
    )

    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["accuracy"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["true_positives"] == 1
    assert metrics["false_positives"] == 1


def test_precision_recall_curve_is_emitted():
    trainer = _load_trainer_module()

    curve = trainer._precision_recall_curve(
        [1, 0, 1, 0],
        [0.9, 0.8, 0.4, 0.1],
        point_count=5,
    )

    assert len(curve) == 5
    assert curve[0]["threshold"] == 1.0
    assert curve[-1]["threshold"] == 0.0
    assert all(set(point.keys()) == {"threshold", "precision", "recall"} for point in curve)
