"""Suggest the sector of a company from its name, and keep the model right over time.

| Module | Role |
|---|---|
| `register` | Downloads the UK register and keeps what the model needs |
| `sectors` | Turns an activity code into one of 21 sectors |
| `models` | The models that we compare |
| `measure` | Accuracy, and the threshold under which a model says "not sure" |
| `training` | Trains a model and measures it on the newest companies |
| `versions` | Keeps every version in MLflow, and decides which one is in use |
| `monitoring` | Compares the new companies with those that the model learned from |
| `experiments` | Compares models, and measures how they age |
| `bundle` | The files that the API needs |
| `api` | Answers requests |
"""
