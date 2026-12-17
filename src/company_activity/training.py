"""Train a model on the past, and measure it on the newest companies, as in real use."""

from dataclasses import dataclass, field

import pandas as pd

from .measure import choose_threshold, measure
from .models import MODELS

TEST_DAYS = 90


@dataclass
class Trained:
    """A model with what we need to use it and to judge it."""

    kind: str
    pipeline: object
    threshold: float
    results: dict
    details: dict = field(default_factory=dict)  # what it learned from


def split(companies):
    """Cut by date: the newest companies are the test. A random cut would hide the ageing."""
    start = companies.registered.max() - pd.Timedelta(days=TEST_DAYS)
    is_new = companies.registered > start
    return companies[~is_new], companies[is_new]


def train(kind, past, test):
    """Learn from most of the past, choose the threshold on the rest, and measure on the test."""
    past = past.sample(frac=1, random_state=0)
    cut = len(past) // 10
    held_out, learning = past[:cut], past[cut:]

    # Choose the threshold on recent companies: they look more like the ones to come.
    recent = held_out.sort_values("registered")[-max(cut // 4, 1) :]
    pipeline = MODELS[kind]().fit(learning.name.to_list(), learning.sector.to_numpy())
    threshold = choose_threshold(pipeline, recent.name.to_list(), recent.sector.to_numpy())
    return Trained(
        kind=kind,
        pipeline=pipeline,
        threshold=threshold,
        results=measure(pipeline, threshold, test.name.to_list(), test.sector.to_numpy()),
        details={
            "companies": len(learning),
            "from": str(past.registered.min().date()),
            "to": str(past.registered.max().date()),
            "test_companies": len(test),
            "test_to": str(test.registered.max().date()),
        },
    )
