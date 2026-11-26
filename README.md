# G126 — MP258: Auto-Rickshaw Fare (Surat)

SCSE3040 MLOps Mini Project

## Group Details

- **Group ID:** G126
- **Problem ID:** MP258 (Auto-Rickshaw Fare — Surat)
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
