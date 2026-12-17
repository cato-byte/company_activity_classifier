"""The register of UK companies, which Companies House publishes for free every month.

The file describes more than five million companies that exist today. We keep a sample with three
columns: name, sector and registration date.
"""

import csv
import io
import re
import zipfile
import zlib
from datetime import datetime

import httpx
import pandas as pd

from .sectors import find_sector

SITE = "https://download.companieshouse.gov.uk"
SHARE = 0.2  # of the companies: about one million, enough to learn from


def find_latest():
    """Read the official list, because the date in the name of the file changes."""
    page = httpx.get(f"{SITE}/en_output.html", timeout=60).raise_for_status().text
    names = re.findall(r"BasicCompanyDataAsOneFile-\d{4}-\d{2}-\d{2}\.zip", page)
    if not names:
        raise LookupError("The page of Companies House does not list the file any more.")
    return max(names)


def download(folder):
    """Download the latest file, unless it is already there. Return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / find_latest()
    if path.exists():
        return path

    unfinished = path.with_suffix(".part")
    with httpx.stream("GET", f"{SITE}/{path.name}", timeout=60) as response:
        response.raise_for_status()
        with unfinished.open("wb") as file:
            for part in response.iter_bytes():
                file.write(part)
    return unfinished.rename(path)


def read(path, share=SHARE):
    """Return the useful companies of a file: name, sector, registered."""
    with zipfile.ZipFile(path) as archive, archive.open(archive.namelist()[0]) as file:
        text = io.TextIOWrapper(file, encoding="utf-8", errors="replace", newline="")
        rows = csv.DictReader(text, skipinitialspace=True)
        rows.fieldnames = [name.strip() for name in rows.fieldnames]
        companies = [
            company
            for row in rows
            if is_in_sample(row["CompanyNumber"], share) and (company := read_company(row))
        ]
    return pd.DataFrame(companies, columns=["name", "sector", "registered"])


def is_in_sample(number, share):
    """Choose at random, but always the same companies."""
    return zlib.crc32(number.encode()) < share * 2**32


def read_company(row):
    """Return (name, sector, date), or None if the company cannot teach anything."""
    code = row["SICCode.SicText_1"].partition(" - ")[0].strip()  # "56101 - Licensed restaurants"
    sector = find_sector(code)
    name, date = (row["CompanyName"] or "").strip(), row["IncorporationDate"]
    if not (sector and name and date):
        return None
    return name, sector, datetime.strptime(date, "%d/%m/%Y")
