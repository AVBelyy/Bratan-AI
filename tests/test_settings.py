"""The settings table: every default passes its own checks."""

from bratan_ai.settings import CHECKED, SETTINGS


def test_every_setting_default_is_one_its_own_checks_accept():
    for name in CHECKED:
        setting = SETTINGS[name]
        default = setting.default
        if setting.kind == "usd":
            default = f"{default / 1_000_000:.2f}"
        stored = setting.check(default)
        assert setting.load(str(stored)) == setting.default, name


def test_speech_flag_defaults_off_and_roundtrips(tmp_path):
    import asyncio
    import json

    from bratan_ai.store import Store
    from bratan_ai.web import create_app
    from test_app import HTTP

    flag = "inworld_native_streaming"

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            http = HTTP(app)
            status, body = await http.request("/api/status")
            assert status == 200
            data = json.loads(body)
            assert data["settings"][flag] is False
            routes = data["model_registry"]["routes"]
            fields = routes["tts"]["adapters"]["inworld"]["fields"]
            assert any(f["key"] == flag and f["kind"] == "flag" for f in fields)
            assert all(f["key"] != flag for f in routes["tts"]["adapters"]["openai"]["fields"])
            # The background speech filter is gone: it erased quiet speech (Dec 22).
            assert [f["key"] for f in routes["stt"]["adapters"]["elevenlabs"]["fields"]] == [
                "eleven_stt_model"]
            status, body = await http.post("/api/settings", {flag: True})
            assert status == 200
            assert json.loads(body)["settings"][flag] is True
            assert (await http.post("/api/settings", {flag: "true"}))[0] == 400
        assert Store(tmp_path).settings()[flag] is True

    asyncio.run(scenario())


def test_the_status_lists_the_wake_clips_off_the_event_loop(tmp_path, monkeypatch):
    import asyncio
    import json
    import threading

    from bratan_ai.wake_check import WakeClips
    from bratan_ai.web import create_app
    from test_app import HTTP

    listed_on = []

    def count(clips):
        listed_on.append(threading.current_thread())
        return 3

    monkeypatch.setattr(WakeClips, "count", count)

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            _, body = await HTTP(app).request("/api/status")
        assert json.loads(body)["wake_clips"] == 3
        assert listed_on and threading.current_thread() not in listed_on

    asyncio.run(scenario())
