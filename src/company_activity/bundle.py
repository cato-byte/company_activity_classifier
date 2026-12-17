"""A model in a folder: what the API needs, without MLflow."""

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

from .measure import predict


@dataclass
class Bundle:
    pipeline: object
    threshold: float
    description: dict

    @classmethod
    def from_training(cls, trained):
        description = {
            "kind": trained.kind,
            "threshold": trained.threshold,
            "learned_from": trained.details,
            "results": trained.results,
        }
        return cls(trained.pipeline, trained.threshold, description)

    def save(self, folder):
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, folder / "model.joblib", compress=3)
        (folder / "model.json").write_text(json.dumps(self.description, indent=2))

    @classmethod
    def load(cls, folder):
        """Open a model. A model file can run code: only open those that you trained yourself."""
        folder = Path(folder)
        description = json.loads((folder / "model.json").read_text())
        pipeline = joblib.load(folder / "model.joblib")
        return cls(pipeline, description["threshold"], description)

    def classify(self, names):
        """Return (sector or None, confidence) for each name. None means "not sure"."""
        sectors, confidences = predict(self.pipeline, names)
        return [
            (str(sector) if confidence >= self.threshold else None, float(confidence))
            for sector, confidence in zip(sectors, confidences, strict=True)
        ]
