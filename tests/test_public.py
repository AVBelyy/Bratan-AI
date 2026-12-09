"""Keep the public-source guard strict without mistaking code for installation data."""

import runpy
from pathlib import Path

CHECK = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/check_public.py"))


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
