"""Every version of the model, in MLflow.

Two names say which version matters: the *champion* is in use, and the *challenger* wants its place.
"""

import json
import tempfile
from pathlib import Path

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .bundle import Bundle
from .measure import measure

NAME = "company-activity"
CHAMPION, CHALLENGER = "champion", "challenger"

# What a challenger needs. One point is more than the luck of the draw on this test set.
MINIMUM_GAIN = 0.01
MAXIMUM_LOSS_WHEN_SURE = 0.01


class Versions:
    def __init__(self, folder):
        folder = Path(folder).resolve()
        folder.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{folder / 'mlflow.db'}")
        self.client = MlflowClient()
        if self.client.get_experiment_by_name(NAME) is None:
            self.client.create_experiment(NAME, (folder / "files").as_uri())
            self.client.create_registered_model(NAME)
        mlflow.set_experiment(NAME)

    def save(self, trained, sample):
        """Keep a new model as challenger. Return its version number.

        `sample` describes the test names without containing them: see `monitoring`.
        """
        with mlflow.start_run() as run, tempfile.TemporaryDirectory() as folder:
            mlflow.log_params({"kind": trained.kind, "threshold": trained.threshold})
            mlflow.log_params(trained.details)
            mlflow.log_metrics(trained.results)
            Bundle.from_training(trained).save(Path(folder) / "model")
            sample.to_csv(Path(folder) / "model" / "sample.csv", index=False)
            mlflow.log_artifacts(Path(folder) / "model", "model")
        version = self.client.create_model_version(
            NAME, f"{run.info.artifact_uri}/model", run.info.run_id
        )
        self.client.set_registered_model_alias(NAME, CHALLENGER, version.version)
        return version.version

    def find(self, alias):
        """Return the version that has this name, or None."""
        try:
            return self.client.get_model_version_by_alias(NAME, alias).version
        except MlflowException:
            return None

    def folder(self, version):
        """Return the folder with the files of a version."""
        source = self.client.get_model_version(NAME, version).source
        return Path(mlflow.artifacts.download_artifacts(source))

    def load(self, version):
        return Bundle.load(self.folder(version))

    def review(self, test):
        """Compare the challenger with the champion on the same companies, and keep the best."""
        challenger, champion = self.find(CHALLENGER), self.find(CHAMPION)
        new = self.measure(challenger, test)
        current = self.measure(champion, test) if champion else None
        released, reason = decide(new, current)
        if released:
            self.use(challenger)
        decision = {
            "released": released,
            "reason": reason,
            "champion": {"version": champion, "results": current},
            "challenger": {"version": challenger, "results": new},
        }
        self.client.set_model_version_tag(NAME, challenger, "decision", json.dumps(decision))
        return decision

    def use(self, version):
        """Put a version in use, such as an older one after a problem."""
        self.client.set_registered_model_alias(NAME, CHAMPION, version)

    def measure(self, version, test):
        bundle = self.load(version)
        return measure(
            bundle.pipeline, bundle.threshold, test.name.to_list(), test.sector.to_numpy()
        )


def decide(new, current):
    """Say if the new model may replace the current one, and why."""
    if current is None:
        return True, "There was no model in use."
    gain = new["accuracy"] - current["accuracy"]
    loss = current["accuracy_when_sure"] - new["accuracy_when_sure"]
    if loss > MAXIMUM_LOSS_WHEN_SURE:
        return False, f"Its suggestions are right less often: {loss:.1%} less."
    if gain < MINIMUM_GAIN:
        return False, f"It is not clearly better: {gain:+.1%}, and it needs {MINIMUM_GAIN:+.0%}."
    return True, f"It is right more often: {gain:+.1%}."
