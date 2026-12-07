# Machine Failure Prediction (AI4I 2020)

End-to-end machine learning project that predicts industrial machine failures before they happen using sensor telemetry from the UCI AI4I 2020 Predictive Maintenance dataset.

## Problem Statement

Unplanned equipment downtime is expensive, and in real factory environments machine failures are rare (around 3.4% of rows in this dataset). A simple accuracy metric is misleading here, and several columns in the raw dataset (`UID`, `Product ID`, and the failure-type flags `TWF`, `HDF`, `PWF`, `OSF`, `RNF`) either carry no predictive signal or leak the target directly.

This project solves that problem by:
- Removing identifier and target-leaking columns at ingestion time.
- Enforcing strict schema and physical sanity checks (`process_temperature > air_temperature`) before splitting or training.
- Using a stratified 70/15/15 split (`train`, `val`, `test`) so rare failure cases keep the same proportion across every split.
- Building all preprocessing (missing-value imputation, physics feature engineering, and one-hot encoding) inside a single `scikit-learn` pipeline so training and live serving run identical transformations.
- Tuning the classification decision threshold (`0.5359`) on validation PR-AUC rather than using a default `0.5` cutoff.

## Solution Architecture and Flow

The project is split into two connected parts: an offline training pipeline managed by DVC and MLflow, and an online prediction layer served through FastAPI and Streamlit.

```text
UCI Dataset (id=601)
   |
   v
step1_ingest.py  ---> data/raw/ai4i_2020_raw.csv
   |
   v
step2_validate.py (Pandera schema checks)
   |
   v
step3_split.py   ---> data/processed/{train,val,test}.csv
   |
   v
step4_features.py + step5_train.py
   |-- logs params, metrics, and model to MLflow (sqlite:///mlflow.db)
   |-- saves metrics to reports/metrics.json
   |-- saves pipeline + threshold bundle to models/predictive_maintenance_pipeline.joblib
   |
   v
step6_predict.py (shared validation + inference + logging)
   |-- imported by app/api.py (FastAPI: /health, /predict, /predict/batch)
   |-- called by app/ui.py (Streamlit dashboard -> FastAPI)
   |-- appends live requests to data/monitoring/inference_logs.csv
```

How the pieces connect:
- `configs/config.yaml` and `src/machine_failure/config.py` hold paths, feature lists, split ratios, model hyperparameters, tuned threshold, and MLflow settings in one place.
- `dvc.yaml` and `dvc.lock` wire `step1_ingest.py` through `step5_train.py` into a reproducible 4-stage DAG (`ingest -> validate -> split -> train`).
- `step2_validate.py` acts as the shared data contract: strict (`allow_nulls=False`) for raw training data, and null-tolerant (`allow_nulls=True`) during live inference so `SimpleImputer` inside the saved pipeline can fill missing sensor readings.
- `app/api.py` loads `models/predictive_maintenance_pipeline.joblib` at startup, validates JSON structure via Pydantic, passes records to `step6_predict.py`, and returns probability, binary prediction (`0` or `1`), and risk level (`LOW`, `MEDIUM`, `HIGH`).
- `app/ui.py` sends single-record or batch CSV requests to FastAPI over HTTP (`API_URL`, defaulting to `http://127.0.0.1:8000`).

## Tech Stack

- **Language and Packaging:** Python 3.13, `uv`, `hatchling`
- **Data and Validation:** `ucimlrepo`, `pandas`, `numpy`, `pandera`
- **Modeling and Pipelines:** `scikit-learn`, `joblib`
- **Pipeline and Experiment Tracking:** `dvc`, `mlflow` (SQLite backend)
- **API and Frontend:** `fastapi`, `uvicorn`, `pydantic`, `streamlit`, `requests`

## Pipeline Stages

1. **Ingestion (`src/machine_failure/step1_ingest.py`)**
   Fetches UCI dataset `601` with retry logic, renames columns to snake_case, drops IDs and `TWF`..`RNF` leakage columns, validates 10,000 rows, and writes `data/raw/ai4i_2020_raw.csv`.
2. **Validation (`src/machine_failure/step2_validate.py`)**
   Defines `RAW_DATA_SCHEMA` and `get_feature_schema(allow_nulls=...)` checks covering machine type (`L`, `M`, `H`), temperature ranges, positive rotational speed, non-negative torque and tool wear, and `process_temperature > air_temperature`.
3. **Splitting (`src/machine_failure/step3_split.py`)**
   Creates stratified splits in `data/processed/`: `train.csv` (7,000 rows), `val.csv` (1,500 rows), and `test.csv` (1,500 rows).
4. **Feature Engineering (`src/machine_failure/step4_features.py`)**
   Constructs a `ColumnTransformer` + `Pipeline` that imputes missing categorical values (most frequent) and numeric values (median), creates three physical features (`temp_diff`, `power_w`, `wear_torque`), and one-hot encodes `type`.
5. **Training (`src/machine_failure/step5_train.py`)**
   Fits a `RandomForestClassifier` (`n_estimators=300`, `max_depth=12`, `class_weight="balanced_subsample"`), evaluates validation and test sets at threshold `0.5359`, logs the run to MLflow, writes `reports/metrics.json`, and saves the model bundle.
6. **Inference and Serving (`src/machine_failure/step6_predict.py`, `app/api.py`, `app/ui.py`)**
   Runs validated predictions for live API calls (logging inputs and outputs to `data/monitoring/inference_logs.csv`) and standalone batch scoring on `test.csv`.

## Current Model Performance

From `reports/metrics.json` at decision threshold `0.5359`:

| Split | PR-AUC | ROC-AUC | F1 | Precision | Recall |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Validation | 0.8458 | 0.9503 | 0.8571 | 0.9750 | 0.7647 |
| Test | 0.9449 | 0.9887 | 0.9149 | 1.0000 | 0.8431 |

## Project Structure

```text
Machine_Failure/
|-- app/
|   |-- api.py                       # FastAPI service (/health, /predict, /predict/batch)
|   `-- ui.py                        # Streamlit web interface
|-- configs/
|   `-- config.yaml                  # Paths, features, split config, model params, MLflow URI
|-- data/
|   |-- monitoring/                  # Live inference logs (ignored by Git/DVC)
|   |-- notebook_data/               # Cleaned notebook export (ignored by Git/DVC)
|   |-- processed/                   # train.csv, val.csv, test.csv, test_predictions.csv
|   `-- raw/                         # ai4i_2020_raw.csv
|-- models/                          # Saved joblib pipeline bundle
|-- reports/
|   `-- metrics.json                 # DVC-tracked validation and test metrics
|-- src/machine_failure/
|   |-- notebooks/                   # EDA and experimentation notebooks
|   |-- config.py                    # YAML loader and project-root path helper
|   |-- step1_ingest.py
|   |-- step2_validate.py
|   |-- step3_split.py
|   |-- step4_features.py
|   |-- step5_train.py
|   `-- step6_predict.py
|-- dvc.yaml
|-- dvc.lock
|-- pyproject.toml
`-- requirements.txt
```

## Setup and Usage

### 1. Install dependencies

```bash
uv sync
```

### 2. Run the training pipeline with DVC

```bash
uv run dvc repro
```

### 3. View experiment runs in MLflow

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

### 4. Start the prediction API and Streamlit UI

Terminal 1 (FastAPI):

```bash
uv run uvicorn app.api:app --reload
```

Terminal 2 (Streamlit):

```bash
uv run streamlit run app/ui.py
```

API interactive docs are available at `http://127.0.0.1:8000/docs` and the UI runs at `http://localhost:8501`.
