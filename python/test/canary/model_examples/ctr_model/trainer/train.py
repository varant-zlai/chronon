"""
Test XGBoost model example to test model training + deployment
"""
import argparse
import json
import pandas as pd
import xgboost as xgb
from typing import Dict, List, Tuple
from pathlib import Path
from pandas.api.types import is_bool_dtype, is_numeric_dtype

from google.cloud import bigquery
import os
import re

GCP_PROJECT_ID = "canary-443022"

def _parse_selected_columns(raw_selected_columns: str | None) -> List[str] | None:
    if raw_selected_columns is None:
        return None

    selected_columns = [column.strip() for column in raw_selected_columns.split(",") if column.strip()]
    return selected_columns or None


def _parse_selected_selects(raw_selected_selects: str | None) -> Dict[str, str] | None:
    if raw_selected_selects is None:
        return None

    parsed = json.loads(raw_selected_selects)
    if not isinstance(parsed, dict):
        raise ValueError("selected-selects must be a JSON object mapping aliases to SQL expressions")

    normalized = {
        str(alias).strip(): str(expression).strip()
        for alias, expression in parsed.items()
        if str(alias).strip() and str(expression).strip()
    }
    return normalized or None


def _resolve_selected_columns(
    selected_columns: List[str] | None,
    feature_columns: List[str] | None
) -> List[str] | None:
    if selected_columns:
        return selected_columns

    if not feature_columns:
        return None

    ordered_columns = list(feature_columns)
    for required_column in ("label", "ds"):
        if required_column not in ordered_columns:
            ordered_columns.append(required_column)
    return ordered_columns


def _quote_identifier(identifier: str) -> str:
    return f"`{identifier}`"


def _render_training_select(expression: str, alias: str) -> str:
    simple_identifier_pattern = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    rendered_expression = _quote_identifier(expression) if simple_identifier_pattern.match(expression) else expression
    return f"{rendered_expression} AS {_quote_identifier(alias)}"


def _build_training_query(
    input_table: str,
    start_ds: str,
    end_ds: str,
    selected_columns: List[str] | None,
    selected_selects: Dict[str, str] | None = None,
) -> str:
    if selected_selects:
        select_clause = ",\n            ".join(
            _render_training_select(expression, alias)
            for alias, expression in selected_selects.items()
        )
    elif selected_columns:
        select_clause = ",\n            ".join(_quote_identifier(column) for column in selected_columns)
    else:
        select_clause = "*"

    return f"""
        SELECT {select_clause}
        FROM {input_table}
        WHERE ds BETWEEN '{start_ds}' AND '{end_ds}'
    """


def _prepare_feature_frame(df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
    prepared_columns = {}
    unsupported_columns = []

    for column in feature_columns:
        series = df[column]
        if is_bool_dtype(series.dtype):
            prepared_columns[column] = series.fillna(False).astype("int8")
        elif is_numeric_dtype(series.dtype):
            prepared_columns[column] = series.fillna(0)
        else:
            unsupported_columns.append(f"{column} ({series.dtype})")

    if unsupported_columns:
        raise ValueError(
            "Unsupported non-numeric training feature columns detected: "
            + ", ".join(unsupported_columns)
        )

    return pd.DataFrame(prepared_columns, columns=feature_columns).astype("float64")


def get_training_data_df(
    input_table: str,
    start_ds: str,
    end_ds: str,
    selected_columns: List[str] | None = None,
    selected_selects: Dict[str, str] | None = None,
) -> Tuple[pd.DataFrame, List[int]]:
    client = bigquery.Client(project=GCP_PROJECT_ID)

    sql_query = _build_training_query(input_table, start_ds, end_ds, selected_columns, selected_selects)

    print(f"Running query to fetch training data from {input_table} between {start_ds} and {end_ds}:")
    print(sql_query)

    # 3. Run the query and convert to DataFrame
    df = client.query(sql_query).to_dataframe()

    if "label" not in df.columns:
        raise ValueError(f"Expected a label column in training table {input_table}, found columns: {list(df.columns)}")

    if selected_selects:
        feature_columns = [column for column in selected_selects.keys() if column not in {"label", "ds"}]
    elif selected_columns:
        feature_columns = [column for column in selected_columns if column not in {"label", "ds"}]
    else:
        feature_columns = [column for column in df.columns if column not in {"label", "ds"}]

    if not feature_columns:
        raise ValueError("No feature columns found after removing label and ds.")

    x_train_df = _prepare_feature_frame(df, feature_columns)
    y_train = df['label'].tolist()
    return x_train_df, y_train


def _binary_classification_metrics(labels: List[int], probabilities: List[float], threshold: float = 0.5) -> Dict[str, float]:
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be the same length")

    predicted_labels = [1 if probability >= threshold else 0 for probability in probabilities]

    true_positive = sum(1 for actual, predicted in zip(labels, predicted_labels) if actual == 1 and predicted == 1)
    true_negative = sum(1 for actual, predicted in zip(labels, predicted_labels) if actual == 0 and predicted == 0)
    false_positive = sum(1 for actual, predicted in zip(labels, predicted_labels) if actual == 0 and predicted == 1)
    false_negative = sum(1 for actual, predicted in zip(labels, predicted_labels) if actual == 1 and predicted == 0)

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    accuracy_denominator = len(labels)

    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    accuracy = (true_positive + true_negative) / accuracy_denominator if accuracy_denominator else 0.0
    f1_denominator = precision + recall
    f1 = (2 * precision * recall / f1_denominator) if f1_denominator else 0.0

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "accuracy": accuracy,
        "f1": f1,
        "true_positives": true_positive,
        "true_negatives": true_negative,
        "false_positives": false_positive,
        "false_negatives": false_negative,
        "positive_rate": (sum(labels) / len(labels)) if labels else 0.0,
        "predicted_positive_rate": (sum(predicted_labels) / len(predicted_labels)) if predicted_labels else 0.0,
    }


def _feature_importance(model: xgb.Booster, feature_names: List[str]) -> List[Dict[str, float | int | str]]:
    gain_scores = model.get_score(importance_type="gain")
    weight_scores = model.get_score(importance_type="weight")
    cover_scores = model.get_score(importance_type="cover")
    total_gain = sum(gain_scores.values()) or 1.0

    ranked_importance = []
    for feature_name in feature_names:
        gain = float(gain_scores.get(feature_name, 0.0))
        ranked_importance.append(
            {
                "feature": feature_name,
                "gain": gain,
                "gain_share": gain / total_gain,
                "weight": int(weight_scores.get(feature_name, 0.0)),
                "cover": float(cover_scores.get(feature_name, 0.0)),
            }
        )

    ranked_importance.sort(key=lambda item: item["gain"], reverse=True)
    for index, importance in enumerate(ranked_importance, start=1):
        importance["rank"] = index
    return ranked_importance


def _precision_recall_curve(
    labels: List[int],
    probabilities: List[float],
    point_count: int = 101,
) -> List[Dict[str, float]]:
    if len(labels) != len(probabilities):
        raise ValueError("labels and probabilities must be the same length")
    if not labels:
        return []
    if point_count < 2:
        raise ValueError("point_count must be at least 2")

    curve = []
    for step in range(point_count):
        threshold = 1.0 - (step / (point_count - 1))
        metrics = _binary_classification_metrics(labels, probabilities, threshold=threshold)
        curve.append(
            {
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
            }
        )
    return curve


def split_training_and_validation(
    features: pd.DataFrame,
    labels: List[int],
    validation_fraction: float = 0.2,
    seed: int = 42
) -> Tuple[pd.DataFrame, List[int], pd.DataFrame, List[int]]:
    if len(features) <= 1:
        return features, labels, features, labels

    shuffled = features.copy()
    shuffled["label"] = labels
    shuffled = shuffled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    validation_count = max(1, int(len(shuffled) * validation_fraction))
    validation_count = min(validation_count, len(shuffled) - 1)

    validation_df = shuffled.iloc[:validation_count]
    training_df = shuffled.iloc[validation_count:]

    x_train = training_df.drop(columns=["label"])
    y_train = training_df["label"].tolist()
    x_validation = validation_df.drop(columns=["label"])
    y_validation = validation_df["label"].tolist()
    return x_train, y_train, x_validation, y_validation

def train_model(
    X_train: pd.DataFrame,
    y_train: List[int],
    X_validation: pd.DataFrame,
    y_validation: List[int],
    max_depth: int = 4,
    eta: float = 0.1,
    num_boost_round: int = 50,
    seed: int = 42
) -> Tuple[xgb.Booster, dict]:
    """
    Train XGBoost model

    Args:
        X_train: DataFrame with training features
        y_train: List of binary labels
        max_depth: Maximum tree depth
        eta: Learning rate
        num_boost_round: Number of boosting rounds
        seed: Random seed

    Returns:
        Trained XGBoost model and final evaluation metrics
    """
    print(f"Training with {len(X_train.columns)} features: {list(X_train.columns)}")

    params = {
        'max_depth': max_depth,
        'eta': eta,
        'objective': 'binary:logistic',
        'eval_metric': ['logloss', 'auc'],
        'seed': seed
    }

    feature_names = list(X_train.columns)
    dtrain = xgb.DMatrix(X_train, label=y_train, feature_names=feature_names)
    dvalidation = xgb.DMatrix(X_validation, label=y_validation, feature_names=feature_names)
    print(f"Training model with params: {params}")
    evals_result = {}
    model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dtrain, 'train'), (dvalidation, 'validation')],
        evals_result=evals_result,
        verbose_eval=False,
    )

    print(f"Training complete!")

    train_probabilities = model.predict(dtrain).tolist()
    validation_probabilities = model.predict(dvalidation).tolist()

    metrics = {
        "train_logloss": evals_result["train"]["logloss"][-1],
        "validation_logloss": evals_result["validation"]["logloss"][-1],
        "train_auc": evals_result["train"]["auc"][-1],
        "validation_auc": evals_result["validation"]["auc"][-1],
        "training_rows": len(X_train),
        "validation_rows": len(X_validation),
    }
    metrics.update({f"train_{key}": value for key, value in _binary_classification_metrics(y_train, train_probabilities).items()})
    metrics.update(
        {f"validation_{key}": value for key, value in _binary_classification_metrics(y_validation, validation_probabilities).items()}
    )
    print(f"Final metrics: {json.dumps(metrics, indent=2)}")
    return model, metrics


def save_model(
    model: xgb.Booster,
    output_path: str,
    feature_names: List[str],
    metrics: dict,
    precision_recall_curve: List[Dict[str, float]],
):
    """Save model in Vertex AI compatible format"""
    import joblib

    # GCSFuse conversion for Vertex AI
    # When running in Vertex AI, gs:// paths are mounted at /gcs/
    gs_prefix = 'gs://'
    gcsfuse_prefix = '/gcs/'
    if output_path.startswith(gs_prefix):
        output_path = output_path.replace(gs_prefix, gcsfuse_prefix)

    output_dir = Path(output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save XGBoost model using joblib format
    model_file = output_dir / "model.joblib"
    joblib.dump(model, str(model_file))
    print(f"Model saved to {model_file}")

    feature_importance = _feature_importance(model, feature_names)
    metadata = {
        'num_features': len(feature_names),
        'feature_names': feature_names,
        'model_type': 'xgboost',
        'version': '2.0',
        'validation_metrics': metrics,
        'feature_importance': feature_importance,
    }

    metadata_file = output_dir / "metadata.json"
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Metadata saved to {metadata_file}")

    experiment_report = {
        "model_type": "xgboost",
        "feature_names": feature_names,
        "metrics": metrics,
        "feature_importance": feature_importance,
        "precision_recall_curve": precision_recall_curve,
    }

    experiment_report_file = output_dir / "experiment_report.json"
    with open(experiment_report_file, "w") as f:
        json.dump(experiment_report, f, indent=2)

    print(f"Experiment report saved to {experiment_report_file}")

class TrainingCLIParser(argparse.ArgumentParser):
    """
    A base argparse parser for training scripts to inherit from.
    Automatically adds common arguments.
    """

    def __init__(self, description: str = "Model Training Script", *args, **kwargs):
        INPUT_TABLE_KEYWORD = "--input-table"
        START_DS_KEYWORD = "--start-ds"
        END_DS_KEYWORD = "--end-ds"

        super().__init__(description=description, *args, **kwargs)
        self.add_argument(
            INPUT_TABLE_KEYWORD,
            type=str,
            help="Table containing features",
        )

        self.add_argument(
            START_DS_KEYWORD,
            type=str,
            help="Start partition date (yyyy-MM-dd) for training data",
        )

        self.add_argument(
            END_DS_KEYWORD,
            type=str,
            help="End partition date (yyyy-MM-dd) for training data",
        )


def main():

    parser = TrainingCLIParser(description='Train XGBoost CTR model')

    # Model hyperparameters
    parser.add_argument('--max-depth', type=int, default=4,
                        help='Maximum tree depth')
    parser.add_argument('--eta', type=float, default=0.1,
                        help='Learning rate')
    parser.add_argument('--num-boost-round', type=int, default=50,
                        help='Number of boosting rounds')

    # Output parameters
    parser.add_argument('--model-dir', type=str,
                        default=os.environ.get('AIP_MODEL_DIR', './model_output'),
                        help='Directory to save the model (defaults to AIP_MODEL_DIR for Vertex AI)')
    parser.add_argument('--selected-columns', type=str, default=None,
                        help='Comma-separated ordered list of training table columns to fetch')
    parser.add_argument('--selected-selects', type=str, default=None,
                        help='JSON object mapping training output aliases to SQL select expressions')
    parser.add_argument('--feature-columns', type=str, default=None,
                        help='Comma-separated ordered list of feature columns to fetch when selected-columns is not provided')

    args = parser.parse_args()

    print("="*80)
    print("XGBoost CTR Model Training")
    print("="*80)
    print(f"Configuration:")
    print(f"  Max depth: {args.max_depth}")
    print(f"  Learning rate: {args.eta}")
    print(f"  Boosting rounds: {args.num_boost_round}")
    print(f"  Model output: {args.model_dir}")
    print("="*80)

    selected_selects = _parse_selected_selects(args.selected_selects)
    selected_columns = (
        None
        if selected_selects
        else _resolve_selected_columns(
            _parse_selected_columns(args.selected_columns),
            _parse_selected_columns(args.feature_columns),
        )
    )
    X_all, y_all = get_training_data_df(
        args.input_table,
        args.start_ds,
        args.end_ds,
        selected_columns,
        selected_selects,
    )
    X_train, y_train, X_validation, y_validation = split_training_and_validation(X_all, y_all)

    print("\n2. Training model...")
    model, metrics = train_model(
        X_train,
        y_train,
        X_validation,
        y_validation,
        max_depth=args.max_depth,
        eta=args.eta,
        num_boost_round=args.num_boost_round,
    )

    print("\n3. Saving model...")
    validation_probabilities = model.predict(
        xgb.DMatrix(X_validation, label=y_validation, feature_names=list(X_train.columns))
    ).tolist()
    precision_recall_curve = _precision_recall_curve(y_validation, validation_probabilities)
    save_model(model, args.model_dir, list(X_train.columns), metrics, precision_recall_curve)

    print("\n4. Validation...")
    X_test = X_validation.iloc[[0]] if len(X_validation) else X_train.iloc[[0]]
    dmatrix = xgb.DMatrix(X_test)
    pred = model.predict(dmatrix)[0]
    print(f"   Sample prediction: {pred:.4f}")
    actual_label = y_validation[0] if len(y_validation) else y_train[0]
    print(f"   Actual label: {actual_label}")

    print("\n" + "="*80)
    print("Training complete!")
    print("="*80)


if __name__ == "__main__":
    main()
