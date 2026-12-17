"""The command line: each command is one step of the life of the model."""

import argparse
import json
import shutil
from pathlib import Path


def main():
    arguments = read_arguments()
    arguments.run(arguments)


def load_companies(arguments):
    from . import register

    path = register.download(arguments.data)
    companies = register.read(path, arguments.share)
    print(f"{path.name}: {len(companies)} companies")
    return companies


def retrain(arguments):
    """Check the model in use, train another one, and keep the best."""
    from . import monitoring, training
    from .versions import CHAMPION, Versions

    past, test = training.split(load_companies(arguments))
    versions = Versions(arguments.registry)
    report = {"monitoring": monitor(versions, versions.find(CHAMPION), test, arguments.reports)}

    trained = training.train(arguments.kind, past, test)
    version = versions.save(trained, monitoring.describe(trained.pipeline, test.name.to_list()))
    print(f"Version {version}: {trained.results}")

    report["decision"] = versions.review(test)
    arguments.reports.mkdir(parents=True, exist_ok=True)
    (arguments.reports / "report.json").write_text(json.dumps(report, indent=2))
    write_summary(report, arguments.reports / "report.md")


def monitor(versions, version, test, reports):
    """Look at the companies registered since the model was judged."""
    import pandas as pd

    from . import monitoring

    if version is None:
        return None
    bundle = versions.load(version)
    new = test[test.registered > bundle.description["learned_from"]["test_to"]]
    if new.empty:
        return None
    reference = pd.read_csv(versions.folder(version) / "sample.csv", dtype={"has_digit": str})
    current = monitoring.describe(bundle.pipeline, new.name.to_list())
    return monitoring.compare(reference, current, reports / "drift.html")


def write_summary(report, path):
    """Write the report for a person."""
    decision = report["decision"]
    lines = [
        f"## {'New model released' if decision['released'] else 'The model stays the same'}",
        "",
        decision["reason"],
        "",
        "On the companies registered in the last 90 days:",
        "",
        "| | Version | Right | Names answered | Right when it answers |",
        "|---|---|---|---|---|",
    ]
    for role in ("champion", "challenger"):
        results = decision[role]["results"]
        if results:
            lines.append(
                f"| {role.capitalize()} | {decision[role]['version']} | {results['accuracy']:.1%}"
                f" | {results['answered']:.1%} | {results['accuracy_when_sure']:.1%} |"
            )
    if report["monitoring"]:
        lines += ["", "| Do new names look different? | Distance | Changed |", "|---|---|---|"]
        lines += [
            f"| {item['fact']} | {item['distance']:.3f} | {'yes' if item['changed'] else 'no'} |"
            for item in report["monitoring"]
        ]
    path.write_text("\n".join(lines) + "\n")


def export(arguments):
    """Copy the model in use to a folder, for the API."""
    from .versions import CHAMPION, Versions

    versions = Versions(arguments.registry)
    version = versions.find(CHAMPION)
    if version is None:
        raise SystemExit("There is no model in use yet: run `retrain` first.")
    shutil.copytree(versions.folder(version), arguments.model, dirs_exist_ok=True)
    print(f"Version {version} is in {arguments.model}")


def use(arguments):
    from .versions import Versions

    Versions(arguments.registry).use(arguments.version)


def experiment(arguments):
    from . import experiments

    companies = load_companies(arguments)
    arguments.reports.mkdir(parents=True, exist_ok=True)
    for name, run in {
        "models": experiments.compare_models,
        "ageing": experiments.measure_ageing,
    }.items():
        table = run(companies)
        print(f"\n{table.to_string(float_format='{:.3f}'.format)}")
        table.to_csv(arguments.reports / f"{name}.csv")


def classify(arguments):
    from .bundle import Bundle
    from .sectors import SECTORS

    answers = Bundle.load(arguments.model).classify(arguments.names)
    for name, (sector, confidence) in zip(arguments.names, answers, strict=True):
        print(f"{name}: {SECTORS.get(sector, 'not sure')} ({confidence:.0%})")


def read_arguments():
    parser = argparse.ArgumentParser(prog="company-activity")
    folders = {
        "data": "downloaded register",
        "registry": "versions of the model",
        "model": "model for the API",
        "reports": "reports",
    }
    for name, meaning in folders.items():
        parser.add_argument(f"--{name}", type=Path, default=Path(name), help=f"folder: {meaning}")
    commands = parser.add_subparsers(required=True)

    for run, description in {
        retrain: "check the model in use, train another one, and keep the best",
        experiment: "compare the models, and measure how they age",
    }.items():
        command = commands.add_parser(run.__name__, help=description)
        command.add_argument("--share", type=float, default=0.2, help="share of the register")
        command.add_argument("--kind", default="letters", help="letters, embeddings or majority")
        command.set_defaults(run=run)

    commands.add_parser("export", help="copy the model in use for the API").set_defaults(run=export)

    command = commands.add_parser("use", help="put a version in use, such as an older one")
    command.add_argument("version")
    command.set_defaults(run=use)

    command = commands.add_parser("classify", help="suggest a sector")
    command.add_argument("names", nargs="+")
    command.set_defaults(run=classify)
    return parser.parse_args()


if __name__ == "__main__":
    main()
