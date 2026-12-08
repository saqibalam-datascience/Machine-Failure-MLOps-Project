"""Step 5: Train the Random Forest pipeline, log to MLflow, and save the model artifact."""

import json
import logging
import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
import mlflow
import mlflow.sklearn

from machine_failure.config import get_feature_lists, load_config, resolve_path
from machine_failure.step4_features import build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")


def evaluate(model: Pipeline, X: pd.DataFrame, y: pd.Series, threshold: float, prefix: str) -> dict[str, float]:
    """Compute classification metrics at the chosen probability threshold."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    return {
        f"{prefix}_pr_auc": round(float(average_precision_score(y, probs)), 4),
        f"{prefix}_roc_auc": round(float(roc_auc_score(y, probs)), 4),
        f"{prefix}_f1": round(float(f1_score(y, preds, zero_division=0)), 4),
        f"{prefix}_precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        f"{prefix}_recall": round(float(recall_score(y, preds, zero_division=0)), 4),
    }


def train_model():
    """Train the pipeline on train.csv, evaluate on val/test, log to MLflow, and save joblib."""
    config = load_config()
    processed_dir = resolve_path(config["data"]["processed_dir"])
    cat_cols, num_cols = get_feature_lists(config)
    enable_physics = (config.get("features") or {}).get("enable_physics", True)
    feature_cols = cat_cols + num_cols
    target_col = config["data"]["target_col"]

    train_df = pd.read_csv(processed_dir / "train.csv")
    val_df = pd.read_csv(processed_dir / "val.csv")
    test_df = pd.read_csv(processed_dir / "test.csv")

    X_train, y_train = train_df[feature_cols], train_df[target_col]
    X_val, y_val = val_df[feature_cols], val_df[target_col]
    X_test, y_test = test_df[feature_cols], test_df[target_col]

    model_params = config["model"]["params"]
    threshold = float(config["model"]["threshold"])

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(cat_cols, num_cols, enable_physics=enable_physics)),
            ("model", RandomForestClassifier(**model_params)),
        ]
    )

    logging.info("Training RandomForest pipeline on %s rows...", len(X_train))
    pipeline.fit(X_train, y_train)

    val_metrics = evaluate(pipeline, X_val, y_val, threshold, prefix="val")
    test_metrics = evaluate(pipeline, X_test, y_test, threshold, prefix="test")
    all_metrics = {**val_metrics, **test_metrics}

    logging.info("Validation metrics: %s", val_metrics)
    logging.info("Test metrics: %s", test_metrics)

    # Log run, metrics, and model to MLflow
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(config["mlflow"]["experiment_name"])

    input_example = X_train.head(5).astype({col: "float64" for col in num_cols})
    signature = mlflow.models.infer_signature(input_example, pipeline.predict_proba(input_example))

    with mlflow.start_run(run_name="production_rf_pipeline"):
        mlflow.set_tag("stage", "production_training")
        mlflow.log_params({**model_params, "threshold": threshold, "enable_physics": enable_physics})
        mlflow.log_metrics(all_metrics)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            name="random_forest_pipeline",
            serialization_format="cloudpickle",
            signature=signature,
            input_example=input_example,
        )

    # Save production bundle for FastAPI serving
    model_path = resolve_path(config["model"]["artifact_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipeline,
            "threshold": threshold,
            "feature_cols": feature_cols,
            "categorical_cols": cat_cols,
        },
        model_path,
    )
    logging.info("Saved model artifact -> %s", model_path)

    # Save metrics JSON for DVC tracking
    metrics_rel = config.get("reports", {}).get("metrics_path", "reports/metrics.json")
    metrics_path = resolve_path(metrics_rel)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(all_metrics, indent=2), encoding="utf-8")
    logging.info("Saved metrics -> %s", metrics_path)

    return model_path


if __name__ == "__main__":
    train_model()
