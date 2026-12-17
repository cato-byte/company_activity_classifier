"""The life of a model: train, compare, release, monitor, go back."""

import json
import sys

import pytest

from company_activity import __main__ as command_line
from company_activity import monitoring, register, training
from company_activity.versions import CHAMPION, Versions, decide

GOOD = {"accuracy": 0.50, "accuracy_when_sure": 0.85}


@pytest.mark.parametrize(
    ("new", "current", "released"),
    [
        (GOOD, None, True),
        ({"accuracy": 0.53, "accuracy_when_sure": 0.85}, GOOD, True),
        ({"accuracy": 0.505, "accuracy_when_sure": 0.85}, GOOD, False),  # hardly better
        ({"accuracy": 0.55, "accuracy_when_sure": 0.80}, GOOD, False),  # its suggestions are worse
    ],
)
def test_only_a_better_model_is_released(new, current, released):
    assert decide(new, current)[0] is released


def test_the_best_version_stays_in_use(companies, tmp_path):
    past, test = training.split(companies)
    versions = Versions(tmp_path)

    def add(kind):
        trained = training.train(kind, past, test)
        names = test.name.to_list()
        version = versions.save(trained, monitoring.describe(trained.pipeline, names))
        return version, versions.review(test)["released"]

    first, released = add("majority")
    assert released
    second, released = add("letters")
    assert released and versions.find(CHAMPION) == second
    _, released = add("majority")
    assert not released and versions.find(CHAMPION) == second

    versions.use(first)
    assert versions.find(CHAMPION) == first


def test_monitoring_sees_a_change(companies, tmp_path):
    pipeline = training.train("letters", *training.split(companies)).pipeline
    names = companies.name.to_list()
    usual = monitoring.describe(pipeline, names[::2])
    similar = monitoring.describe(pipeline, names[1::2])
    strange = monitoring.describe(pipeline, [f"{name} OF THE VERY LONG NAME" for name in names])

    def find_changes(current):
        return {item["fact"] for item in monitoring.compare(usual, current) if item["changed"]}

    assert "letters" not in find_changes(similar)
    assert {"letters", "words"} <= find_changes(strange)
    assert "name" not in usual.columns


def test_commands(companies, register_file, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(register, "download", lambda folder: register_file)

    def run(*arguments):
        monkeypatch.setattr(sys, "argv", ["company-activity", *arguments])
        command_line.main()
        return capsys.readouterr().out

    run("retrain", "--share", "1")
    run("retrain", "--share", "1")  # the same data gives the same model: no reason to change
    report = json.loads((tmp_path / "reports/report.json").read_text())
    assert report["decision"]["champion"]["version"] == 1
    assert "| Champion | 1 |" in (tmp_path / "reports/report.md").read_text()

    assert "Version" in run("export")
    assert "Construction" in run("classify", "Derby Plumbing and Heating Boilers Ltd")
