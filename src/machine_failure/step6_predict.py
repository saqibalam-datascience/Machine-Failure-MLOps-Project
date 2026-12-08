"""Step 6: Load trained pipeline bundle, validate inputs, predict, and log requests."""

import logging
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from machine_failure.config import get_feature_lists, load_config, resolve_path
from machine_failure.step2_validate import validate_features

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

INFERENCE_LOG_PATH: str | None = None


def load_model_bundle():
    """Load the saved pipeline, threshold, and feature column list."""
    config = load_config()
    model_path = resolve_path(config["model"]["artifact_path"])
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run step5_train.py or dvc repro first.")
    return joblib.load(model_path)


def get_risk_level(prob: float, threshold: float) -> str:
    """Map predicted failure probability to a simple risk label."""
    if prob >= threshold:
        return "HIGH"
    if prob >= threshold * 0.5:
        return "MEDIUM"
    return "LOW"


def log_inference(inputs_df: pd.DataFrame, probs, preds) -> None:
    """Append inference inputs and predictions to the configured monitoring log CSV."""
    cfg_log = load_config().get("monitoring", {}).get("inference_log_path", "data/monitoring/inference_logs.csv")
    log_path = resolve_path(INFERENCE_LOG_PATH or cfg_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    log_df = inputs_df.copy()
    log_df["failure_probability"] = np.round(probs, 4)
    log_df["prediction"] = preds
    log_df["timestamp"] = datetime.now(timezone.utc).isoformat()

    if log_path.exists():
        existing_cols = list(pd.read_csv(log_path, nrows=0).columns)
        if existing_cols == list(log_df.columns):
            log_df.to_csv(log_path, mode="a", header=False, index=False)
        else:
            backup_path = log_path.with_name(f"{log_path.stem}_previous.csv")
            log_path.replace(backup_path)
            log_df.to_csv(log_path, index=False)
    else:
        log_df.to_csv(log_path, index=False)


def predict_records(records, bundle=None, log_predictions: bool = True) -> list[dict]:
    """Validate sensor records against the active feature schema and return predictions."""
    if bundle is None:
        bundle = load_model_bundle()

    pipeline = bundle["pipeline"]
    threshold = float(bundle["threshold"])
    feature_cols = bundle["feature_cols"]
    cat_cols = bundle.get("categorical_cols")
    if cat_cols is None:
        cat_cols, _ = get_feature_lists()

    if isinstance(records, dict):
        df = pd.DataFrame([records])
    elif isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(records)

    df = df.reindex(columns=feature_cols)
    df = df.where(pd.notna(df), np.nan)
    df = validate_features(df, allow_nulls=True, feature_cols=feature_cols)

    # Ensure missing categorical values use np.nan rather than pandas <NA> for SimpleImputer
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)

    probs = pipeline.predict_proba(df)[:, 1]
    preds = (probs >= threshold).astype(int)

    if log_predictions:
        log_inference(df, probs, preds)

    results = []
    for prob, pred in zip(probs, preds):
        prob_val = round(float(prob), 4)
        results.append(
            {
                "failure_probability": prob_val,
                "prediction": int(pred),
                "risk_level": get_risk_level(prob_val, threshold),
                "threshold": threshold,
            }
        )
    return results


if __name__ == "__main__":
    config = load_config()
    bundle = load_model_bundle()
    processed_dir = resolve_path(config["data"]["processed_dir"])
    df_test = pd.read_csv(processed_dir / "test.csv")

    outputs = predict_records(df_test[bundle["feature_cols"]], bundle=bundle, log_predictions=False)
    out_df = pd.concat([df_test.reset_index(drop=True), pd.DataFrame(outputs)], axis=1)

    default_out = str(processed_dir / "test_predictions.csv")
    out_path = resolve_path(config.get("reports", {}).get("predictions_path", default_out))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    predicted_failures = int(out_df["prediction"].sum())
    logging.info("Batch scored %s rows (%s predicted failures) -> %s", len(out_df), predicted_failures, out_path)
