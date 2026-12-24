"""The scripts that a person or the release workflow runs."""

import sys
from pathlib import Path
from runpy import run_path
from unittest.mock import AsyncMock

import pytest
from bratan_ai.errors import AppError
from bratan_ai.google_maps import GoogleMaps
from test_google_maps import FixtureMaps


def run(monkeypatch, name, *arguments):
    monkeypatch.setattr(sys, "argv", [name, *map(str, arguments)])
    return run_path(str(Path(__file__).resolve().parents[1] / "scripts" / name))["main"]()


@pytest.mark.parametrize(("url", "repository"), [
    ("https://github.com/OWNER/REPO.git", "https%3A%2F%2Fgithub.com%2FOWNER%2FREPO"),
    ("https://github.com/OWNER/REPO/#beta", "https%3A%2F%2Fgithub.com%2FOWNER%2FREPO%23beta"),
])
def test_the_install_badge_links_to_the_repository(monkeypatch, capsys, url, repository):
    run(monkeypatch, "install_link.py", url)
    assert capsys.readouterr().out.endswith(f"?repository_url={repository})\n")


@pytest.mark.parametrize("url", [
    "http://github.com/OWNER/REPO", "https://example.com/OWNER/REPO", "https://github.com/OWNER"])
def test_only_a_repository_on_github_gets_an_install_badge(monkeypatch, capsys, url):
    with pytest.raises(SystemExit):
        run(monkeypatch, "install_link.py", url)
    assert "https://github.com/OWNER/REPO" in capsys.readouterr().err


@pytest.mark.parametrize(("call", "failed", "printed"), [
    (FixtureMaps().call, 0, ["3 candidates; 2 routes verified", "2/2 times resolved"]),
    (AsyncMock(side_effect=AppError("Google Maps refused the request.", 403, code="maps_denied")),
     1, ["Places: Google Maps refused the request. (maps_denied)", "Weather: Google"]),
    (None, 1, ["Smoke test could not start: FileNotFoundError"]),
], ids=["works", "refused", "no key"])
def test_the_google_maps_check_says_what_works(
    tmp_path, monkeypatch, capsys, call, failed, printed,
):
    key = tmp_path / "experimental.key"
    if call is not None:
        key.write_text("fixture-not-a-real-google-key")
        monkeypatch.setattr(GoogleMaps, "call", call)
    assert run(monkeypatch, "check_google_maps.py", "--key-file", key) == failed
    output = "".join(capsys.readouterr())
    for line in printed:
        assert line in output
