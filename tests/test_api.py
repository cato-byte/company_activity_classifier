import pytest
from fastapi.testclient import TestClient

from company_activity import training
from company_activity.api import start
from company_activity.bundle import Bundle


@pytest.fixture(scope="module")
def client(companies, tmp_path_factory):
    folder = tmp_path_factory.mktemp("model")
    trained = training.train("letters", *training.split(companies))
    trained.threshold = 0.9
    Bundle.from_training(trained).save(folder)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("MODEL_FOLDER", str(folder))
        return TestClient(start())


def test_a_clear_name_gets_a_sector(client):
    answer = client.post("/classify", json={"names": ["LEEDS KEBAB PIZZA LTD"]}).json()[0]
    assert (answer["sector"], answer["label"]) == ("I", "Hotels and restaurants")
    assert answer["confidence"] >= 0.9


def test_a_strange_name_gets_no_sector(client):
    answer = client.post("/classify", json={"names": ["ZQX"]}).json()[0]
    assert answer["sector"] is None and answer["label"] is None


@pytest.mark.parametrize("names", [[], [""], ["a" * 201], ["a"] * 1001])
def test_bad_requests_are_refused(client, names):
    assert client.post("/classify", json={"names": names}).status_code == 422


def test_the_model_describes_itself(client):
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/model").json()["learned_from"]["companies"] > 0
