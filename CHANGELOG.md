# Changes

## 0.1.0 (2026-12-17)

First version.

- Reads the UK company register and learns 21 sectors from company names.
- Compares three models, and measures how a model ages.
- Says "not sure" when it would be wrong too often.
- Keeps every version in MLflow, and releases a new one only if it is better.
- Checks every month if new companies look different, with Evidently.
- API with FastAPI, published as a Docker image with the model in use.
