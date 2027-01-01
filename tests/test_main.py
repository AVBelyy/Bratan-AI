"""How the app starts: in Home Assistant with its options and certificates, or as a demo."""

import json
from unittest.mock import Mock

import pytest
from bratan_ai import __main__ as program


@pytest.fixture
def start(monkeypatch, tmp_path):
    """Start the program with these arguments and files, with the container's root in tmp_path."""
    def run(*arguments, token=None, files=()):
        for name, text in dict(files).items():
            (tmp_path / name).parent.mkdir(exist_ok=True)
            (tmp_path / name).write_text(text)
        monkeypatch.setattr("sys.argv", ["bratan", *arguments])
        monkeypatch.setenv("SUPERVISOR_TOKEN", token or "")
        monkeypatch.setattr(program, "Path", lambda path: tmp_path / path.lstrip("/"))
        app, server = Mock(), Mock()
        monkeypatch.setattr(program, "create_app", app)
        monkeypatch.setattr(program.uvicorn, "run", server)
        program.main()
        return app.call_args, server.call_args.kwargs
    return run


def test_a_demo_is_seen_only_from_this_computer(start, tmp_path):
    app, server = start("--demo")
    assert app.args == (tmp_path / ".local", "") and app.kwargs["demo"]
    assert (server["host"], server["port"]) == ("127.0.0.1", 8080)


@pytest.mark.parametrize(("own", "certificate"), [
    (True, ("bratan-satellite.pem", "bratan-satellite.key")),
    (False, ("fullchain.pem", "privkey.pem"))])
def test_the_app_starts_with_its_options_and_the_speakers_certificate(
        start, tmp_path, own, certificate):
    files = {"data/options.json": json.dumps({"satellite_listener": True})}
    if own:
        files["ssl/bratan-satellite.pem"] = ""
    app, server = start(token="fixture", files=files)
    assert app.args == (tmp_path / "data", "fixture")
    assert app.kwargs["options"].satellite_listener
    assert app.kwargs["satellite_tls"] == tuple(tmp_path / "ssl" / name for name in certificate)
    assert (server["host"], server["port"]) == ("0.0.0.0", 8099)
    assert server["timeout_graceful_shutdown"] < 10  # Then Home Assistant kills the app.


def test_a_port_and_a_directory_can_be_chosen(start, tmp_path):
    app, server = start("--demo", "--port", "9000", "--data", "mine")
    assert app.args[0] == tmp_path / "mine" and server["port"] == 9000


def test_outside_home_assistant_only_the_demo_starts(start, capsys):
    with pytest.raises(SystemExit):
        start()
    assert "or use --demo" in capsys.readouterr().err
