# How it works

## The words

- **Sector**: one of the 21 sections of NACE, the European classification of activities. The UK
  codes follow it.
- **Champion**: the version of the model in use.
- **Challenger**: a new version that wants its place.
- **Drift**: new data no longer looks like the data on which the model was judged.

## 1. Read the register

`register.py` finds the latest file on the official page, because the date in its name changes. It
reads the file without unpacking it on the disk, and keeps one company in five.

The sample is chosen from the company number, so it is always the same: two runs on the same file give
the same model.

Some companies teach nothing, and are left out: no code, dormant (99999) or non-trading (74990).

## 2. Train

`training.py` cuts the companies by registration date:

| Companies | Use |
|---|---|
| Registered in the last 90 days | Test |
| 90% of the others | Learning |
| The newest quarter of the last 10% | Choosing when the model is sure |

A random cut would be easier, but wrong. In real life the model sees companies that did not exist when
it learned, so the test must be the same.

## 3. Say "not sure"

A model always has an answer, even for a name that means nothing. `measure.py` looks for the lowest
confidence above which the model is right at least 85% of the time. Below it, the answer is "not sure".

## 4. Keep every version

`versions.py` saves each model in MLflow with its settings, its results and the period that it learned
from. Two aliases say which version is the champion and which is the challenger.

Both are measured on the same test companies. The challenger wins if:

- it is right more often, by one point or more. Less could be luck, or not worth a change;
- its suggestions, when it is sure, are not less reliable by more than one point.

Otherwise nothing changes. To go back to an older version:

```bash
company-activity use 3
company-activity export
```

## 5. Check the model in use

Each month, `monitoring.py` describes the companies registered since the champion was judged, and
compares them with those of its test. Evidently measures a distance for each fact: length of the name,
number of words, presence of digits, predicted sector and confidence.

Two kinds of signal answer two different questions:

- **Drift** can be measured at once: are the names different?
- **Accuracy** needs the true answer. Here the register gives it, because companies declare their
  activity. This is why the decision to release uses accuracy, and drift only helps to understand it.

## 6. Every month, without a server

The `Retrain` workflow does all of this on GitHub on the 20th of each month. MLflow usually needs a
server. Here its database and files are stored in the
[`registry` release](https://github.com/cato-byte/company_activity_classifier/releases/tag/registry),
which is enough for one model and costs nothing. With several people or models, use a real MLflow
server.

GitHub stops the schedule of a public repository after 60 days without activity. Start it again in the
Actions tab.

## Personal data

A company can have the name of a person. So:

- the model contains no name: letters are turned into numbers that cannot be turned back;
- MLflow and the reports contain facts about the names, such as their length, never the names;
- the API does not write down the names that it receives.

## Security

A model file can run code when it is opened. Only open models that you trained, or those of this
repository.
