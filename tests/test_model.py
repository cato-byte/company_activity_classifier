import numpy as np
import pytest

from company_activity import experiments, training
from company_activity.bundle import Bundle
from company_activity.measure import choose_threshold, measure


class Fake:
    """A model that answers with the chances that we give it."""

    classes_ = np.array(["F", "I"])

    def predict_proba(self, chances):
        return np.array([[chance, 1 - chance] for chance in chances])


@pytest.fixture(scope="module")
def trained(companies):
    return training.train("letters", *training.split(companies))


def test_the_test_companies_are_the_newest(companies):
    past, test = training.split(companies)
    assert past.registered.max() < test.registered.min()
    assert len(test) == training.TEST_DAYS


def test_the_model_learns(trained):
    assert trained.results["accuracy"] > 0.95


def test_the_model_contains_no_company_name(trained, tmp_path):
    Bundle.from_training(trained).save(tmp_path)
    vectorizer = trained.pipeline[0]
    assert not hasattr(vectorizer, "vocabulary_")


def test_threshold_keeps_the_answers_that_are_right_often_enough():
    # Right above 0.8, wrong below.
    chances = [0.9] * 200 + [0.7] * 200
    sectors = ["F"] * 200 + ["I"] * 200
    threshold = choose_threshold(Fake(), chances, sectors, target=0.95)
    assert 0.7 <= threshold <= 0.9
    results = measure(Fake(), threshold, chances, sectors)
    assert results["accuracy_when_sure"] >= 0.5
    assert results["accuracy"] == 0.5


def test_a_bad_model_is_never_sure():
    chances, sectors = [0.9] * 300, ["I"] * 300
    threshold = choose_threshold(Fake(), chances, sectors)
    assert measure(Fake(), threshold, chances, sectors)["answered"] == 0


def test_ageing_compares_the_same_number_of_companies(companies):
    table = experiments.measure_ageing(companies, kind="majority")
    assert table.companies[:-1].nunique() == 1
