# Company activity classifier

Suggest the sector of a company from its name, and **keep the model right over time**.

```
LEEDS PLUMBING AND HEATING LTD   →  Construction (92%)
ZQX LTD                          →  not sure
```

Company registers are full of companies with a missing or useless activity code. This project learns
from one million companies of the [UK register](https://download.companieshouse.gov.uk/en_output.html),
which is free and open. It suggests a sector for a name, or says that it is not sure.

The model is simple on purpose. The interesting part is what happens around it: every month, GitHub
checks the model in use, trains another one, and releases it only if it is better.

## Results

Measured on companies registered in the last 90 days, which the model has never seen:

| | |
|---|---|
| Right, among 21 sectors | **52.4%** (always answering the most common sector: 21.5%) |
| Names for which it is sure | **24%** |
| Right when it is sure | **85.5%** |

Two questions had to be answered before building the rest:

- **Is a neural model better?** No. A simple model that looks at groups of letters was right more
  often (47.4% against 45.3%) than one that uses sentence embeddings.
- **Is retraining useful?** Yes. A model that learned from companies registered before 2012 is right
  38.8% of the time, against 49.3% with the same number of recent companies.

[The results](docs/results.md) has all the numbers and their limits.

## Try it

With Docker:

```bash
docker run --rm -p 8000:8000 ghcr.io/cato-byte/company_activity_classifier:latest
curl localhost:8000/classify --json '{"names": ["LEEDS PLUMBING AND HEATING LTD"]}'
```

http://localhost:8000/docs describes the API and lets you try it.

With Python 3.11 or later:

```bash
pip install -e ".[training]"
company-activity retrain     # downloads 470 MB, then trains: about 5 minutes
company-activity export      # copies the model in use to ./model
company-activity classify "Leeds Plumbing and Heating Ltd"
```

Use `--share 0.02` after `retrain` to learn from fewer companies on a small computer.

## How it works

```mermaid
flowchart LR
    R[UK register] --> T[Train a<br>challenger]
    R --> M[Check the<br>champion]
    T --> C{Better than<br>the champion?}
    M --> S[Report]
    C -- yes --> N[It becomes<br>the champion]
    C -- no --> K[Nothing changes]
    N --> A[API image]
```

[How it works](docs/how_it_works.md) explains each step and the reasons behind it.

| Need | Tool |
|---|---|
| Model | scikit-learn |
| Versions of the model, champion and challenger | MLflow |
| Do new companies look different? | Evidently |
| Monthly retraining | GitHub Actions |
| API | FastAPI, in a Docker image |

## What it is not

A suggestion is not a fact: use it to help a person, never to decide something about a company.
The model is wrong about one time in seven even when it is sure. It only knows UK names.

## More

- [How it works](docs/how_it_works.md)
- [Results](docs/results.md)
- [Contributing](CONTRIBUTING.md)
- [Changes](CHANGELOG.md)

Contains public sector information from Companies House, licensed under the
[Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/).
The code has the [MIT license](LICENSE).
