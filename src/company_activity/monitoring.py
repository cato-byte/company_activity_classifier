"""Do the new companies still look like those that the model was judged on?

A model only sees names, so we follow simple facts about them and about its answers. These facts
contain no name: a company can be called after a person.
"""

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from .measure import predict
from .models import clean

SAMPLE_SIZE = 5000


def describe(pipeline, names):
    """Describe names without keeping them. One row per name."""
    names = pd.Series(names).sample(min(SAMPLE_SIZE, len(names)), random_state=0).to_list()
    words = [clean(name).split() for name in names]
    predicted, confidence = predict(pipeline, names)
    return pd.DataFrame(
        {
            "letters": [sum(map(len, parts)) for parts in words],
            "words": [len(parts) for parts in words],
            "has_digit": [any(letter.isdigit() for letter in name) for name in names],
            "predicted": predicted.astype(str),
            "confidence": confidence,
        }
    ).astype({"has_digit": str})


def compare(reference, current, path=None):
    """Return the facts that changed, and write the full report as a web page."""
    preset = DataDriftPreset(num_method="wasserstein", cat_method="jensenshannon")
    result = Report([preset]).run(current_data=current, reference_data=reference)
    if path:
        path.parent.mkdir(parents=True, exist_ok=True)
        result.save_html(str(path))
    return read_changes(result.dict())


def read_changes(result):
    """Evidently compares each column with a distance: 0 means identical."""
    return [
        {
            "fact": metric["config"]["column"],
            "distance": float(metric["value"]),
            "changed": bool(float(metric["value"]) >= metric["config"]["threshold"]),
        }
        for metric in result["metrics"]
        if metric["config"]["type"].endswith("ValueDrift")
    ]
