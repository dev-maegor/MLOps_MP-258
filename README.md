# G126 — MP258: Auto-Rickshaw Fare (Surat)

> **SCSE3040 MLOps Mini Project** — End-to-end MLOps pipeline for predicting auto-rickshaw ride fares (`fare_rs`) in Surat for the **Surat Auto Drivers' Cooperative**.

## Project Overview

The Surat Auto Drivers' Cooperative is launching a ride-booking app where riders see an upfront fare estimate before booking. This repository implements the complete MLOps lifecycle—from DVC data versioning and automated data-quality checks to MLflow experiment tracking, a validated FastAPI inference service, Docker containerization, GitHub Actions CI, Kubernetes manifests, and drift-driven retraining.

- **Task Type:** Regression
- **Target Variable:** `fare_rs` (ride fare in INR)
- **Evaluation Metric:** Mean Absolute Error (**MAE**, in rupees)

## Group Details

- **Group ID:** `G126`
- **Problem ID:** `MP258` (Auto-Rickshaw Fare — Surat)
- **Course:** SCSE3040 — MLOps
- **Faculty:** Ravi Pratap
- **Batch:** 8

## Group Members

| Enrolment No. | Name |
|---|---|
| `S24CSEU0808` | DishubhSingh |
| `S24CSEU0787` | G. RamanjaneyaREDDY |
| `S24CSEU0771` | GyanendraPrakash |
| `S24CSEU0785` | GOUTAMMITTAL |
| `S24CSEU0817` | DhruvPrajapati |

## Datasets

| File | Rows | Period | Notes |
|---|---|---|---|
| `data/raw/train.csv` | ~1,028 | Jan–Jun 2026 | Raw training data (tracked via DVC; contains data quality issues) |
| `data/raw/later.csv` | 300 | Jul–Aug 2026 | Post-deployment monitoring & retraining batch (tracked via DVC) |
| `data/raw/holdout_features.csv` | 250 | Sep 2026 | Final holdout evaluation features (no target column) |

### Features

- **Numeric:** `distance_km`, `wait_min`, `passengers`, `hour`, `luggage_bags`, `fuel_price_rs`
- **Categorical:** `booking` (`street`, `app`, `stand`), `zone` (`Station Area`, `Market`, `Outskirts`)
- **Metadata / Target:** `record_id`, `date`, `fare_rs`

## Pipeline Architecture & Stages

1. **Stage 1 — Data Versioning & Quality Audit:** Track raw datasets with DVC and run automated diagnostics in `src/mp258/` to detect the seven data issues documented in `reports/findings.yaml`.
2. **Stage 2 — Cleaning, Training & Registry:** Clean `train.csv`, train multiple regression configurations tracked in SQLite-backed MLflow (`sqlite:///mlflow.db`), and register the `@champion` model.
3. **Stage 3 — Serving, CI & Kubernetes:** Serve predictions via FastAPI (`POST /predict`, `GET /health`) with Pydantic validation (`fuel_price_rs <= 150`, `wait_min >= 0`) and structured JSON logging, packaged in Docker (`mp258-api:1.0`), tested in GitHub Actions, and configured for Kubernetes (`mp258-api`, `mp258-svc`, 4 replicas).
4. **Stage 4 — Monitoring, Retraining & Holdout Scoring:** Compute PSI drift per numeric feature and per-zone MAE on `later.csv`, evaluate v2 retraining against the 5% MAE improvement promotion rule, and generate `predictions/holdout_predictions.csv`.

## Repository Structure

```text
README.md                           Group ID, Problem ID, and member enrolment numbers
requirements.txt                    Pinned Python dependencies
params.yaml                         Pipeline configuration and model parameters
src/mp258/                          Source package modules
tests/                              Pytest unit and API tests
data/raw/                           Raw datasets (train.csv, later.csv via DVC; holdout_features.csv)
app/                                FastAPI prediction service
models/                             Saved champion model artifact
Dockerfile                          Container definition for the prediction service
.dockerignore                       Files excluded from Docker build context
.github/workflows/                  CI workflow configuration
k8s/                                Kubernetes Deployment and Service manifests
reports/findings.yaml               Data quality and experiment findings report
predictions/                        Holdout predictions output
```
