# MP258 Pipeline Execution Results (Group G126)

Summary of observed outputs from running the full MLOps pipeline (`audit`, `train`, `monitor`, `retrain`, holdout prediction, and `pytest`) on the Group `G126` (`MP258` — Auto-Rickshaw Fare, Surat) repository.

## 1. Data Integrity & Versioning (DVC)

| File | Tracking | Size (bytes) | MD5 (`.dvc`) | SHA-256 |
|---|---|---:|---|---|
| `data/raw/train.csv` | DVC (`data/raw/train.csv.dvc`) | 62,004 | `4189ebda98d02c758353e64610d77d6b` | `FE61C2EFC6829686074D70F613A2CC7B530DE40C5872B0408588AC1CBE966621` |
| `data/raw/later.csv` | DVC (`data/raw/later.csv.dvc`) | 18,026 | `7b99bdb3d1f508959b75ca19d13ab87f` | `BF5AFA5D20A76ABCC5552350521F8FEC0BDA7A332F0273602F1550A30E803464` |
| `data/raw/holdout_features.csv` | Git | — | — | `98778098D0F0268A63A7F54467C96DAD2A7DE3484AC773FF22147F564DD04552` |

## 2. Data Quality Audit (`src/mp258/audit.py`)

Inspected `data/raw/train.csv` (`1,028` rows) against `data/raw/later.csv` (`300` rows) and `data/raw/holdout_features.csv` (`250` rows):

| Data Issue | Present | Details |
|---|---|---|
| `leaking_column` | `false` | None (`train.csv` minus `holdout_features.csv` is only `fare_rs`) |
| `unit_mixup` | `true` | Column `wait_min`, zone `Market`, factor `60` |
| `sentinel_value` | `false` | None |
| `duplicate_rows` | `true` | `28` extra duplicate rows |
| `stuck_sensor` | `true` | Column `passengers`, window `2026-02-11` to `2026-02-26` |
| `target_typos` | `true` | `8` rows with 10x `fare_rs` typos |
| `spelling_variants` | `true` | Column `booking`, `3` true levels (`street`, `stand`, `app`) |

## 3. MLflow Experiment Tracking & Model Registry (`mlflow.db`)

### Stage 2 — v1 Training (`mp258-fare-v1`)

| Run Name | Model Type | `mae_cv` | `mae_train` | Run ID |
|---|---|---:|---:|---|
| `ridge_alpha_0_1` | `ridge` | 10.8669 | 10.7206 | `949483bc139f4b76952b9ced2d97a5f1` |
| `ridge_alpha_1_0` | `ridge` | 10.8652 | 10.7200 | `51f029c4d2734b57b2ec3fcc9b0e5bdd` |
| `ridge_alpha_10_0` | `ridge` | 10.8896 | 10.7367 | `0e3e1e2407274adb9efa0c1e2bfc9c97` |
| **`huber_epsilon_1_35`** (v1 best) | `huber` | **10.8437** | **10.6760** | `aed65040ceb7432aaa2173c798026b46` |
| `gradient_boosting` | `gbr` | 13.8977 | 8.5938 | `5c11004fe72c4f45b9724b589972db4a` |
| `random_forest` | `random_forest` | 19.5198 | 7.6801 | `6fac0c32f0984b1a89e1809dab1f3646` |

- **Registered Model:** `mp258-fare-model`
- **Version 1:** `huber_epsilon_1_35` (`run_id`: `aed65040ceb7432aaa2173c798026b46`)

### Stage 4 — v2 Retraining (`mp258-fare-v2`)

- **Run Name:** `v2_huber_epsilon_1_35` (`run_id`: `2e370c93b6114cf18f68ee16c536316b`)
- **Training Split:** Cleaned `train.csv` + first 70% of `later.csv` sorted by `date` (`mae_cv`: `18.3497`)
- **Evaluation Split (last 30% of `later.csv` by `date`):**
  - `mae_v1_on_check`: **59.7307**
  - `mae_v2_on_check`: **51.0363**
  - **Promotion Rule (≥ 5% MAE reduction):** **promote** (~14.56% reduction)
- **Version 2:** Registered as version `2` of `mp258-fare-model`, assigned alias `@champion`, and exported to `models/model.joblib`.

## 4. Drift & Per-Group Monitoring (`src/mp258/monitor.py`)

### Population Stability Index (PSI, 10 bins: cleaned `train.csv` vs `later.csv`)

| Feature | PSI |
|---|---:|
| `distance_km` | 0.022661 |
| `wait_min` | 0.015074 |
| `passengers` | 0.002968 |
| `hour` | 0.066531 |
| `luggage_bags` | 0.015027 |
| **`fuel_price_rs`** (most drifted) | **5.453312** |

### v1 MAE by Zone on `later.csv`

| Zone | v1 MAE (Rs) |
|---|---:|
| `Market` | 20.5716 |
| `Station Area` | 21.7191 |
| **`Outskirts`** (worst served) | **124.5529** |

## 5. Holdout Predictions (`predictions/holdout_predictions.csv`)

- **Rows:** `250` (matching `data/raw/holdout_features.csv` `record_id` values)
- **Columns:** `record_id,prediction`
- **Prediction Summary:** min `114.4332`, mean `310.2026`, median `313.0109`, max `508.8022`

## 6. Test Suite (`pytest -v`)

- **Result:** `12 passed` in `20.83s`
  - `tests/test_stage2.py`: 3 passed (audit, data cleaning, v1 MLflow training & registration)
  - `tests/test_stage3.py`: 5 passed (`/health`, `/predict` + stdout JSON logging, 422 validation rules)
  - `tests/test_stage4.py`: 4 passed (PSI, per-group MAE, 70/30 date split, promotion rule)
