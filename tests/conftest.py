"""A small invented register. The tests never download the real one."""

import csv
import random
import zipfile
from datetime import date, timedelta

import pytest

from company_activity import register

WORDS = {
    "43220 - Plumbing, heat and air-conditioning installation": ["plumbing", "heating", "boilers"],
    "56101 - Licenced restaurants": ["pizza", "kebab", "restaurant"],
    "62020 - Information technology consultancy activities": ["software", "data", "cloud"],
}
PLACES = ["Leeds", "York", "Kent", "Dover", "Bath", "Derby", "Luton", "Ely", "Ripon", "Wells"]


@pytest.fixture(scope="session")
def register_file(tmp_path_factory):
    """A file with the same format as the real one, including its spaces in the titles."""
    chooser = random.Random(0)
    path = tmp_path_factory.mktemp("data") / "BasicCompanyDataAsOneFile-2026-12-17.zip"
    with zipfile.ZipFile(path, "w") as archive, archive.open("register.csv", "w") as file:
        rows = [["CompanyName", " CompanyNumber", "IncorporationDate", "SICCode.SicText_1"]]
        for number in range(6000):
            code = chooser.choice(list(WORDS))
            name = f"{chooser.choice(PLACES)} {chooser.choice(WORDS[code])} {number} LTD".upper()
            registered = date(2010, 1, 1) + timedelta(days=number)
            rows.append([name, f"{number:08}", registered.strftime("%d/%m/%Y"), code])
        rows.append(["SLEEPY LTD", "90000001", "01/01/2020", "99999 - Dormant Company"])
        rows.append(["SILENT LTD", "90000002", "01/01/2020", "None Supplied"])
        rows.append(["UNDATED LTD", "90000003", "", "56101 - Licenced restaurants"])
        lines = []
        writer = csv.writer(type("Lines", (), {"write": lambda self, line: lines.append(line)})())
        writer.writerows(rows)
        file.write("".join(lines).encode())
    return path


@pytest.fixture(scope="session")
def companies(register_file):
    return register.read(register_file, share=1)
