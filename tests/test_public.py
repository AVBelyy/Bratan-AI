"""Keep the public-source guard strict without mistaking code for installation data."""

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = str(Path(__file__).resolve().parents[1] / "scripts/check_public.py")
CHECK = runpy.run_path(SCRIPT)


def test_python_attributes_are_not_literal_entity_ids():
    variable = "camera"
    source = f"value = {variable}.name\nstate = {variable}.state\n".encode()
    assert not CHECK["source_errors"]("bratan/example.py", source)


def test_only_explicit_example_entity_ids_are_allowed():
    assert not CHECK["source_errors"]("tests/example.py", b'name = "sensor.example_measurement"\n')
    identifier = ".".join(("sensor", "unreviewed_measurement"))
    source = f"name = {identifier!r}\n".encode()
    assert "literal HA entity ID" in CHECK["source_errors"]("tests/example.py", source)
    assert "literal HA entity ID" in CHECK["source_errors"]("example.js", source)
    byte_source = f"name = {identifier.encode()!r}\n".encode()
    assert "literal HA entity ID" in CHECK["source_errors"]("tests/example.py", byte_source)
    comment_source = f"# Known entity: {identifier}\n".encode()
    assert "literal HA entity ID" in CHECK["source_errors"]("tests/example.py", comment_source)


def test_credential_and_hostname_checks_still_cover_the_whole_source():
    hostname = ".".join(("example", "local"))
    credential = "sk-" + "fixture" * 6
    source = f"# host={hostname}\n# key={credential}\n".encode()
    errors = CHECK["source_errors"]("tests/example.py", source)
    assert {"private hostname", "OpenAI project key"} <= errors


@pytest.mark.parametrize("kind", ["person", "device_tracker", "cover", "climate", "input_select"])
@pytest.mark.parametrize("path", ["tests/example.py", "docs/example.md", "example.js"])
def test_every_entity_type_is_checked(kind, path):
    source = f'# "{kind}.unreviewed_name"\n'.encode()
    assert "literal HA entity ID" in CHECK["source_errors"](path, source)


def test_an_entity_id_inside_a_template_is_found():
    source = ".".join(("states", "sensor", "unreviewed_measurement", "state")).encode()
    assert "literal HA entity ID" in CHECK["source_errors"]("docs/example.md", source)


def test_web_variables_are_not_entity_ids():
    source = ".".join(("select", "unreviewed_mode")).encode()
    assert not CHECK["source_errors"]("example.js", source)
    assert "literal HA entity ID" in CHECK["source_errors"]("docs/example.md", source)


def test_history_names_a_removed_leak_once(tmp_path):
    def git(*args):
        subprocess.run(["git", "-c", "user.name=Example", "-c", "user.email=example@example.com",
                        *args], cwd=tmp_path, check=True, capture_output=True)

    def check(*args):
        return subprocess.run([sys.executable, SCRIPT, *args], cwd=tmp_path, capture_output=True,
                              text=True, check=False)

    git("init")
    notes = tmp_path / "notes.md"
    notes.write_text(".".join(("person", "unreviewed_name")))
    git("add", "notes.md")
    assert check().stderr == "notes.md: literal HA entity ID\n"
    git("commit", "-m", "Leak")
    (tmp_path / "other.md").write_text("The leak is in two commits.")
    git("add", "other.md")
    git("commit", "-m", "Keep it")
    notes.write_text("Clean.")
    git("commit", "-am", "Remove it")
    assert check().returncode == 0
    history = check("--history")
    assert history.returncode == 1
    assert [line.split(" ", 1)[1] for line in history.stderr.splitlines()] == [
        "notes.md: literal HA entity ID"]
