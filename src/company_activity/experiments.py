"""Two questions to answer before we trust the project: which model, and is retraining useful?"""

import pandas as pd

from .models import MODELS
from .training import split, train

LEARNING_SIZE = 100_000  # the same for each model, and small enough for the embeddings

PERIODS = {
    "before 2012": ("1800", "2012"),
    "2012 to 2015": ("2012", "2016"),
    "2016 to 2019": ("2016", "2020"),
    "2020 to 2022": ("2020", "2023"),
    "2023 and later": ("2023", "2100"),
}


def compare_models(companies):
    past, test = split(companies)
    past = past.sample(min(LEARNING_SIZE, len(past)), random_state=1)
    return pd.DataFrame(
        [{"model": kind} | train(kind, past, test).results for kind in MODELS]
    ).set_index("model")


def measure_ageing(companies, kind="letters"):
    """Train on different periods with the same number of companies, and test on the newest ones."""
    past, test = split(companies)
    periods = {
        label: past[(past.registered >= start) & (past.registered < end)]
        for label, (start, end) in PERIODS.items()
    }
    size = min(len(period) for period in periods.values())
    rows = []
    for label, period in [*periods.items(), ("all periods", past)]:
        sample = period.sample(size, random_state=1)
        rows.append({"learned from": label, "companies": size} | train(kind, sample, test).results)
    everything = train(kind, past, test)
    rows.append({"learned from": "everything", "companies": len(past)} | everything.results)
    return pd.DataFrame(rows).set_index("learned from")
