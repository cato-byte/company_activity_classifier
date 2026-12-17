import httpx
import pytest

from company_activity import register
from company_activity.sectors import LAST_DIVISIONS, SECTORS, find_sector


@pytest.mark.parametrize(
    ("code", "sector"),
    [
        ("01110", "A"),
        ("43220", "F"),
        ("45111", "G"),
        ("56101", "I"),
        ("62020", "J"),
        ("99000", "U"),
    ],
)
def test_a_code_gives_its_sector(code, sector):
    assert find_sector(code) == sector


@pytest.mark.parametrize("code", ["", "None Supplied", "99999", "74990", "00000", "562"])
def test_some_codes_say_nothing(code):
    assert find_sector(code) is None


def test_every_sector_has_a_name():
    assert SECTORS.keys() == LAST_DIVISIONS.keys()


def test_only_useful_companies_are_read(companies):
    assert len(companies) == 6000
    assert set(companies.sector) == {"F", "I", "J"}


def test_the_sample_is_always_the_same(register_file):
    first, second = (register.read(register_file, share=0.2) for _ in range(2))
    assert first.equals(second)
    assert 1000 < len(first) < 1400


def answer_with(monkeypatch, page):
    request = httpx.Request("GET", register.SITE)
    monkeypatch.setattr(
        httpx, "get", lambda *_, **__: httpx.Response(200, text=page, request=request)
    )


def test_the_latest_file_is_found(monkeypatch):
    answer_with(
        monkeypatch,
        '<a href="BasicCompanyDataAsOneFile-2026-11-30.zip">'
        '<a href="BasicCompanyDataAsOneFile-2026-12-17.zip">'
        '<a href="BasicCompanyData-2026-12-17-part1_7.zip">',
    )
    assert register.find_latest() == "BasicCompanyDataAsOneFile-2026-12-17.zip"


def test_a_changed_page_is_reported(monkeypatch):
    answer_with(monkeypatch, "We moved!")
    with pytest.raises(LookupError):
        register.find_latest()
