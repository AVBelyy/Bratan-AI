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


def test_speech_flags_default_off_and_roundtrip(tmp_path):
    import asyncio
    import json

    from bratan_ai.store import Store
    from bratan_ai.web import create_app
    from test_app import HTTP

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            http = HTTP(app)
            status, body = await http.request("/api/status")
            assert status == 200
            data = json.loads(body)
            flags = ("inworld_native_streaming", "eleven_background_filter")
            assert all(data["settings"][flag] is False for flag in flags)
            routes = data["model_registry"]["routes"]
            for route, provider, key in [("tts", "inworld", flags[0]),
                                          ("stt", "elevenlabs", flags[1])]:
                fields = routes[route]["adapters"][provider]["fields"]
                assert any(f["key"] == key and f["kind"] == "flag" for f in fields)
                assert all(f["key"] != key for f in routes[route]["adapters"]["openai"]["fields"])
            status, body = await http.post("/api/settings", dict.fromkeys(flags, True))
            assert status == 200
            assert all(json.loads(body)["settings"][flag] is True for flag in flags)
            assert (await http.post("/api/settings", {flags[0]: "true"}))[0] == 400
        assert all(Store(tmp_path).settings()[flag] is True for flag in flags)

    asyncio.run(scenario())
