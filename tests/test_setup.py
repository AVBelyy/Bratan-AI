import asyncio
import copy
import json
import time
from unittest.mock import AsyncMock

import pytest
from bratan_ai.assistant import HomeTools, reply, turn_context
from bratan_ai.consent import ConsentEvaluator
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.knowledge import Knowledge
from bratan_ai.mcp import ADMIN_READS, ADMIN_WRITES, HomeSetupMCP, SetupMCPClient
from bratan_ai.provider import ModelResult
from bratan_ai.setup import SETUP_TOOLS, SETUP_WRITES
from bratan_ai.store import Store
from bratan_ai.toolkit import names
from bratan_ai.units import CELSIUS, Units
from bratan_ai.voice import VoiceConversation
from bratan_ai.web import create_app
from test_app import HTTP
from test_consent import verdicts
from test_mcp import Response, Session
from test_voice import browser, spoken_turn

CAMERA, LAMP, AUTOMATION = "camera.example", "light.example", "automation.example_shades"
CAMERA_SENSOR = "binary_sensor.example_camera_motion"
TRACE = "automation:123a"
STAMP = "2026-12-09T18:00:00+00:00"


class NativeFixture:
    def __init__(self, home):
        self.home = home
        self.calls = []
        self.fail_after_write = False

    async def call(self, name, args):
        self.calls.append((name, copy.deepcopy(args)))
        if name == "config__get_area_settings":
            return {"result": copy.deepcopy(self.home._areas[args["area_id"]])}
        if name == "config__get_device_settings":
            return {"result": copy.deepcopy(self.home._devices[args["device_id"]])}
        if name == "config__update_device_settings":
            entry = self.home._devices[args["device_id"]]
        elif name == "config__update_area_settings":
            entry = self.home._areas[args["area_id"]]
        elif name == "config__create_area":
            entry = self.home._areas.setdefault("created", {"area_id": "created", "aliases": []})
        elif name == "automation__list_automations":
            return {"automations": [{"entity_id": AUTOMATION, "last_triggered": STAMP}], "total": 1}
        elif name == "automation__get_config":
            return {
                "entity_id": args["entity_id"],
                "config": {"condition": ["weather"], "password": "fixture"},
            }
        elif name == "trace__list_traces":
            return {"traces": [{"trace_id": TRACE, "start": STAMP, "not_triggered": True}]}
        else:
            assert name == "trace__get_trace" and args == {"trace_id": TRACE}
            return {
                "entity_id": AUTOMATION,
                "steps": [
                    {
                        "path": "condition/0",
                        "timestamp": STAMP,
                        "result": {"result": False},
                        "changed_variables": {"note": "private"},
                    }
                ],
            }
        entry.update(args)
        if self.fail_after_write:
            raise AppError("Timeout", 502)
        return {"result": copy.deepcopy(entry)}

    @property
    def writes(self):
        return [call for call in self.calls if call[0] in ADMIN_WRITES]


class HomeFixture(HomeAssistant):
    def __init__(self):
        super().__init__("fixture")
        self.setup_mcp = NativeFixture(self)
        self.is_admin = AsyncMock(return_value=True)
        self._config = {"time_zone": "America/New_York"}
        self._areas = {
            "study": {"area_id": "study", "name": "Study", "aliases": ["кабинет"]},
            "living": {"area_id": "living", "name": "Living Room", "aliases": ["зал"]},
        }
        self._devices = {
            "fixture-camera": {
                "device_id": "fixture-camera",
                "area_id": "study",
                "name": "Camera Hub",
                "model": "Example PTZ",
                "labels": ["existing"],
            },
            "fixture-lamp": {"device_id": "fixture-lamp", "area_id": "living", "name": "Lamp"},
        }
        self._registry = {
            CAMERA: {"id": "camera-reg", "device_id": "fixture-camera", "aliases": ["глазок"]},
            CAMERA_SENSOR: {"id": "motion-reg", "device_id": "fixture-camera", "area_id": "study"},
            LAMP: {"id": "light-reg", "device_id": "fixture-lamp", "area_id": "study"},
            AUTOMATION: {"id": "auto-reg", "aliases": ["вечерние шторы"]},
        }
        self._states = {
            CAMERA: {
                "entity_id": CAMERA,
                "state": "idle",
                "attributes": {"friendly_name": "Camera"},
            },
            CAMERA_SENSOR: {
                "entity_id": CAMERA_SENSOR,
                "state": "off",
                "attributes": {"friendly_name": "Motion"},
            },
            LAMP: {"entity_id": LAMP, "state": "off", "attributes": {"friendly_name": "Lamp"}},
            AUTOMATION: {
                "entity_id": AUTOMATION,
                "state": "on",
                "attributes": {"friendly_name": "Shade timer"},
            },
        }
        self.publish_inventory()

    async def refresh(self, *, force=False):
        if force:
            self.publish_inventory()

    async def refresh_dashboards(self):
        pass

    async def setup_metadata(self, *, labels=False, force=False):
        entries = {"security": {"name": "Безопасность"}} if labels else {}
        return self._devices, self._areas, entries


def model_call(name, args, call_id="fixture"):
    return ModelResult(
        [{"type": "function_call", "name": name, "call_id": call_id, "arguments": json.dumps(args)}]
    )


class Judge:
    def __init__(self, *, allow=True, during_check=None):
        self.allow = allow
        self.during_check = during_check
        self.plans = []

    async def stream(self, items, allowed, **kwargs):
        assert allowed == {"record_consent"}
        data = json.loads(items[0]["content"])
        self.plans.append(data["plan"])
        if self.during_check:
            self.during_check()
        yield model_call("record_consent", verdicts(data, self.allow))


def tools_for(home, tmp_path, request="Перенеси глазок в зал", judge=None, **options):
    tools = HomeTools(
        home, Store(tmp_path), "admin", request_text=request, admin_setup=True, **options
    )
    tools.consent = ConsentEvaluator(judge or Judge(), tools.user, request)
    return tools


def test_move_by_entity_handle_and_room_alias_updates_shared_catalog_in_same_turn(tmp_path):
    async def scenario():
        home = HomeFixture()
        judge = Judge()
        tools = tools_for(home, tmp_path, judge=judge)
        match = (await tools.run("find_entities", {"query": "глазок"}))["matches"][0]
        devices = await tools.run("find_home_setup", {"kind": "device", "query": "глазок"})
        assert match["handle"] in {item["handle"] for item in devices["matches"][0]["entities"]}
        labels = await tools.run("find_home_setup", {"kind": "label", "query": "безопасность"})
        assert labels["matches"][0]["label_id"] == "security"
        result = await tools.run(
            "update_device_setup",
            {
                "device": match["handle"],
                "room": "ЗАЛ",
                "new_name": "Camera Two",
                "add_label": "Безопасность",
            },
        )
        assert result["status"] == "verified"
        assert home.setup_mcp.writes == [
            (
                "config__update_device_settings",
                {
                    "device_id": "fixture-camera",
                    "area_id": "living",
                    "name_by_user": "Camera Two",
                    "labels": ["existing", "security"],
                },
            )
        ]
        assert "глазок" in judge.plans[0]["actions"][0]["entity_names_and_aliases"]
        found = await tools.run("find_entities", {"room": "зал", "entity_type": "camera"})
        assert found["matches"][0]["handle"] == match["handle"]
        assert found["matches"][0]["device"] == "Camera Two"
        read = await tools.run("read_home", {"targets": [match["handle"]]})
        assert read["readings"][0]["area"] == "Living Room"
        follow_up = tools_for(home, tmp_path)
        still_in_study = await follow_up.run("find_entities", {"room": "кабинет"})
        assert {item["entity_id"] for item in still_in_study["matches"]} == {LAMP, CAMERA_SENSOR}

    asyncio.run(scenario())


def test_create_and_update_room_and_preserve_aliases_and_entity_room_override(tmp_path):
    async def scenario():
        home = HomeFixture()
        tools = tools_for(home, tmp_path, "Создай комнату ‘Мастерская’")
        created = await tools.run(
            "update_room_setup", {"operation": "create", "new_name": "Мастерская"}
        )
        assert created["status"] == "verified"
        assert (await tools.run("find_home_setup", {"kind": "room", "query": "мастерская"}))[
            "total"
        ] == 1
        assert (
            await tools.run("update_room_setup", {"operation": "create", "new_name": "мастерская"})
        )["status"] == "already_set"
        tools = tools_for(
            home, tmp_path, "Переименуй зал в Гостиную и добавь алиас большая комната"
        )
        changed = await tools.run(
            "update_room_setup",
            {
                "operation": "update",
                "room": "зал",
                "new_name": "Гостиная",
                "add_alias": "большая комната",
            },
        )
        assert changed["settings"]["aliases"] == ["большая комната", "зал"]
        assert (
            await tools.run(
                "update_room_setup", {"operation": "update", "room": "living", "add_alias": "ЗАЛ"}
            )
        )["status"] == "already_set"
        with pytest.raises(AppError, match="another room"):
            await tools.run(
                "update_room_setup",
                {"operation": "update", "room": "living", "add_alias": "кабинет"},
            )
        assert (await tools.run("find_entities", {"room": "кабинет", "entity_type": "light"}))[
            "total"
        ] == 1
        assert [name for name, _ in home.setup_mcp.writes] == [
            "config__create_area",
            "config__update_area_settings",
        ]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["ambiguous", "declined", "concurrent", "non_admin", "timeout"])
def test_setup_does_not_guess_or_replay_writes(tmp_path, failure):
    async def scenario():
        home = HomeFixture()
        judge = Judge(allow=failure != "declined")
        if failure == "ambiguous":
            home._devices["fixture-lamp"]["name"] = "глазок"
        elif failure == "concurrent":
            judge.during_check = lambda: home._devices["fixture-camera"].update(name_by_user="New")
        elif failure == "non_admin":
            home.is_admin.return_value = False
        elif failure == "timeout":
            home.setup_mcp.fail_after_write = True
        tools = tools_for(home, tmp_path, judge=judge)
        args = {"device": "глазок", "room": "зал"}
        if failure in ("ambiguous", "concurrent", "non_admin"):
            with pytest.raises(AppError):
                await tools.run("update_device_setup", args)
        else:
            result = await tools.run("update_device_setup", args)
            assert result["status"] == ("not_authorized" if failure == "declined" else "unverified")
        if failure == "timeout":
            assert len(home.setup_mcp.writes) == 1
            assert "error" in await tools.run("update_device_setup", args)
        else:
            assert not home.setup_mcp.writes
        assert not (HomeTools(home, tools.store, "speaker").allowed() & names(SETUP_TOOLS))

    asyncio.run(scenario())


def test_shared_prefix_does_not_grant_disabled_tools(tmp_path):
    async def scenario():
        store, home = Store(tmp_path), HomeFixture()
        home._services = {"light": {"turn_on": {}, "turn_off": {}}}
        home.publish_inventory()
        knowledge = Knowledge(store)
        knowledge.save("Use metric units.", "admin", "requested")
        admin = HomeTools(home, store, "admin", admin_setup=True, knowledge=knowledge)
        speaker = HomeTools(home, store, HOUSEHOLD, household_setup=True, knowledge=knowledge)
        bare = HomeTools(home, store, "other", knowledge=knowledge)
        prefixes = []
        for tools in (admin, speaker, bare):
            context = await turn_context(object(), tools, [{"role": "user", "content": "Hi"}])
            end = next(i for i, item in enumerate(context) if isinstance(item["content"], list)
                       and "prompt_cache_breakpoint" in item["content"][0])
            prefixes.append((tools.definitions(), context[:end + 1]))
        assert prefixes[0] == prefixes[1] == prefixes[2]
        assert len(prefixes[0][0]) == 20
        definitions = {tool["name"]: tool for tool in prefixes[0][0]}
        control_items = definitions["control_home"]["parameters"]["properties"]["changes"][
            "items"]["properties"]["targets"]["items"]
        read_items = definitions["read_home"]["parameters"]["properties"]["targets"]["items"]
        assert "enum" in control_items
        assert "enum" not in read_items  # sensor handles are not limited to controllable entities
        assert names(SETUP_TOOLS) <= speaker.allowed()
        assert not names(SETUP_TOOLS) & bare.allowed()
        disabled = {"update_device_setup", "read_home", "web_search"}
        for name in disabled:
            knowledge.set_tool(name, False)
        expected = [tool for tool in prefixes[0][0] if tool["name"] not in disabled]
        for tools in (admin, speaker, bare):
            assert tools.definitions() == expected
            assert not disabled & tools.allowed()
            assert "error" in await tools.run("update_device_setup", {"device": "глазок"})
        for name in disabled:
            knowledge.set_tool(name, True)
        assert speaker.definitions() == prefixes[0][0]
        for tool in prefixes[0][0]:
            knowledge.set_tool(tool["name"], False)
        assert not speaker.definitions() and not speaker.allowed()

    asyncio.run(scenario())


@pytest.mark.parametrize("case", ["approved", "declined", "changed", "expired", "disabled",
                                  "disabled_during_check",
                                  "other_session", "wrong_actor", "concurrent"])
def test_speaker_setup_confirmation_is_scoped_and_once(tmp_path, case):
    async def scenario():
        home, store = HomeFixture(), Store(tmp_path)
        home.is_admin.return_value = False
        args = {"device": "глазок", "room": "зал"}
        first = HomeTools(home, store, HOUSEHOLD, household_setup=True,
                          request_text="Перенеси глазок в зал")
        judge = Judge()
        first.consent = ConsentEvaluator(judge, first.user, first.request_text)
        result = await first.run("update_device_setup", args)
        assert result["status"] == "waiting_for_user_confirmation"
        assert not judge.plans and not home.setup_mcp.writes
        assert not SETUP_WRITES & first.allowed()
        assert "error" in await first.run("update_device_setup", args)
        pending = first.next_setup_confirmation
        assert pending is not None
        if case == "expired":
            pending.expires = time.monotonic() - 1
        if case == "changed":
            home._devices["fixture-camera"]["name_by_user"] = "Changed"
        knowledge = Knowledge(store)
        actor = "other" if case == "wrong_actor" else HOUSEHOLD
        second = HomeTools(home, store, actor, household_setup=True,
                           request_text="Да, разрешаю", knowledge=knowledge)
        second.pending_setup = None if case == "other_session" else pending
        if case == "disabled":
            knowledge.set_tool("update_device_setup", False)
        judge = Judge(allow=case != "declined")
        if case == "concurrent":
            judge.during_check = lambda: home._devices["fixture-camera"].update(
                name_by_user="Changed")
        elif case == "disabled_during_check":
            judge.during_check = lambda: knowledge.set_tool("update_device_setup", False)
        second.consent = ConsentEvaluator(judge, second.user, second.request_text)
        if case == "concurrent":
            with pytest.raises(AppError, match="settings changed"):
                await second.run("update_device_setup", args)
        elif case == "disabled_during_check":
            with pytest.raises(AppError, match="no longer enabled"):
                await second.run("update_device_setup", args)
        else:
            outcome = await second.run("update_device_setup", args)
            if case == "approved":
                assert outcome["status"] == "verified"
                assert len(home.setup_mcp.writes) == 1
                assert "error" in await second.run("update_device_setup", args)
                assert not pending.matches("update_device_setup", pending.change)
                assert outcome["authorization"]["actor"] == HOUSEHOLD
            elif case in {"disabled", "wrong_actor"}:
                assert "error" in outcome
            elif case == "declined":
                assert outcome["status"] == "not_authorized"
            else:
                assert outcome["status"] == "waiting_for_user_confirmation"
        if case != "approved":
            assert not home.setup_mcp.writes

    asyncio.run(scenario())


class DiagnosticModel:
    async def stream(self, items, allowed, **kwargs):
        outputs = [
            json.loads(item["output"])
            for item in items
            if item.get("type") == "function_call_output"
        ]
        assert "inspect_automation" in allowed
        if not outputs:
            yield model_call(
                "find_entities", {"query": "вечерние шторы", "entity_type": "automation"}, "find"
            )
        elif len(outputs) == 1:
            handle = outputs[0]["matches"][0]["handle"]
            yield model_call(
                "inspect_automation", {"operation": "traces", "automation": handle}, "traces"
            )
        elif len(outputs) == 2:
            yield model_call(
                "inspect_automation",
                {
                    "operation": "trace",
                    "automation": AUTOMATION,
                    "trace_id": outputs[1]["traces"][0]["trace_id"],
                },
                "trace",
            )
        else:
            step = outputs[2]["steps"][0]
            assert step["timestamp"] == "2026-12-09T13:00:00-05:00"
            assert step["result"]["result"] is False
            yield "Не прошло условие."
            yield ModelResult([])


def test_automation_tools_compose_with_existing_search_and_scope_trace_ids(tmp_path):
    async def scenario():
        home = HomeFixture()
        tools = tools_for(home, tmp_path)
        steps = [
            (kind, value)
            async for kind, value in reply(
                DiagnosticModel(),
                tools,
                [{"role": "user", "content": "Почему не сработали вечерние шторы?"}],
            )
        ]
        assert steps == [("delta", "Не прошло условие.")]
        results = {record["source"]: record["data"]["result"] for record in tools.observations}
        trace = results["inspect_automation"]["steps"][0]
        assert "changed_variables" not in trace
        config = await tools.run(
            "inspect_automation", {"operation": "config", "automation": "вечерние шторы"}
        )
        assert config["config"] == {"condition": ["weather"]} and "units" not in config
        home.units = Units(CELSIUS)  # An automation's numbers are in Home Assistant's own.
        config = await tools.run(
            "inspect_automation", {"operation": "config", "automation": "вечерние шторы"}
        )
        assert "in the units that Home Assistant shows" in config["units"]
        listed = await tools.run("inspect_automation", {"operation": "list", "offset": 20})
        assert listed["automations"][0]["entity_id"] == AUTOMATION
        assert ("automation__list_automations", {"offset": 20}) in home.setup_mcp.calls
        with pytest.raises(AppError, match="does not belong"):
            await tools.run(
                "inspect_automation",
                {"operation": "trace", "trace_id": TRACE, "automation": "automation.other"},
            )
        assert not home.setup_mcp.writes

    asyncio.run(scenario())


def test_setup_mcp_uses_the_native_catalog_and_enforces_write_tool_and_field_allowlist(monkeypatch):
    specs = {
        **{name: (fields, True) for name, fields in ADMIN_READS.items()},
        **{
            name: (required | optional | {"disabled_by"}, False)
            for name, (required, optional) in ADMIN_WRITES.items()
        },
        "homeassistant__call_action": ({"action"}, False),
    }
    native = [
        {
            "name": name,
            "annotations": {"readOnlyHint": read},
            "inputSchema": {"properties": dict.fromkeys(fields, {})},
        }
        for name, (fields, read) in specs.items()
    ]

    def respond(body):
        if body["method"] == "initialize":
            return {"protocolVersion": "2025-03-26"}
        if body["method"] == "notifications/initialized":
            return Response(b"", 202)
        if body["method"] == "tools/list":
            return {"tools": native}
        return {"content": [{"type": "text", "text": '{"result":{"area_id":"living"}}'}]}

    session = Session(respond)
    monkeypatch.setattr("bratan_ai.mcp.requests.Session", lambda: session)
    mcp = HomeSetupMCP("fixture")
    assert asyncio.run(
        mcp.call("config__update_device_settings", {"device_id": "fixture", "area_id": "living"})
    ) == {"result": {"area_id": "living"}}
    for name, args in (
        ("homeassistant__call_action", {"action": "turn_off"}),
        ("config__update_device_settings", {"device_id": "fixture", "disabled_by": "user"}),
        ("config__update_device_settings", {"device_id": "fixture"}),
    ):
        with pytest.raises(AppError, match="unavailable"):
            asyncio.run(mcp.call(name, args))
    writes = [call for call in session.calls if call[1]["json"]["method"] == "tools/call"]
    assert len(writes) == 1 and writes[0][0].endswith("/api/mcp/homeassistant")
    assert SetupMCPClient("fixture").url.endswith("/homeassistant")


def test_chat_and_dashboard_voice_use_the_same_automation_tools(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            home = HomeFixture()
            runtime.home, runtime.provider = home, DiagnosticModel()
            messages = [{"role": "user", "content": "Почему не сработали вечерние шторы?"}]
            events = await HTTP(app).ask(messages[-1]["content"])
            assert events[0] == {"type": "delta", "value": "Не прошло условие."}
            session = VoiceConversation(browser(), runtime, "admin")
            turn = await spoken_turn(session, messages[-1]["content"])
            assert turn.result == "Не прошло условие."
            assert len(home.setup_mcp.calls) == 4

    asyncio.run(scenario())


def test_paired_voice_session_confirms_setup_on_next_utterance(tmp_path):
    class SetupModel(Judge):
        async def stream(self, items, allowed, **kwargs):
            if allowed == {"record_consent"}:
                async for result in super().stream(items, allowed, **kwargs):
                    yield result
                return
            outputs = [
                json.loads(item["output"]) for item in items
                if item.get("type") == "function_call_output"
            ]
            if outputs:
                yield outputs[-1]["status"]
                yield ModelResult([])
            else:
                yield model_call("update_device_setup", {"device": "глазок", "room": "зал"})

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            home, judge = HomeFixture(), SetupModel()
            home.is_admin.return_value = False
            runtime.home, runtime.provider = home, judge
            session = VoiceConversation(browser(), runtime, HOUSEHOLD, household=True)
            first = await spoken_turn(session, "Перенеси глазок в зал")
            assert first.result == "waiting_for_user_confirmation"
            assert session.pending_setup and not home.setup_mcp.writes
            second = await spoken_turn(session, "Да, разрешаю")
            assert second.result == "verified"
            assert len(home.setup_mcp.writes) == 1
            assert session.pending_setup is None
            assert len(judge.plans) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize(("tool", "arguments", "refusal"), [
    ("find_home_setup", {"kind": "floor"}, "Choose device, room or label"),
    ("find_home_setup", {"kind": "device", "query": " "}, "nonempty name"),
    ("find_home_setup", {"kind": "device", "offset": -1}, "nonnegative page offset"),
    ("update_device_setup", {"device": "fixture-camera"}, "Choose a new device name"),
    ("update_device_setup", {"device": AUTOMATION, "new_name": "Shades"}, "no registered"),
    ("update_room_setup", {"operation": "delete", "room": "зал"}, "Create a named room"),
    ("inspect_automation", {"operation": "trace", "automation": AUTOMATION, "trace_id": "?"},
     "Use a trace ID"),
    ("inspect_automation", {"operation": "config", "automation": AUTOMATION, "trace_id": TRACE},
     "only when reading a particular run"),
    ("inspect_automation", {"operation": "config"}, "Choose an automation")])
def test_setup_refuses_what_it_cannot_do(tmp_path, tool, arguments, refusal):
    home = HomeFixture()
    with pytest.raises(AppError, match=refusal):
        asyncio.run(tools_for(home, tmp_path).run(tool, arguments))
    assert not home.setup_mcp.writes


LONG = ["wait"] * 9000


@pytest.mark.parametrize(("operation", "answer", "shown"), [
    ("config", {"config": {"action": LONG}}, {"status"}),
    ("trace", {"config": {"action": LONG}, "steps": [{"path": "action/0"}]}, {"steps"}),
    ("trace", {"config": {"action": ["wait"]}, "steps": [{"result": LONG}]}, {"status"}),
    ("trace", {"config": {"action": ["wait"]}, "steps": []}, {"config", "steps"})])
def test_a_long_automation_is_not_shown_whole(tmp_path, operation, answer, shown):
    home = HomeFixture()
    home.setup_mcp.call = AsyncMock(return_value={"entity_id": AUTOMATION, **answer})
    run = {"trace_id": TRACE} if operation == "trace" else {}
    result = asyncio.run(tools_for(home, tmp_path).run(
        "inspect_automation", {"operation": operation, "automation": AUTOMATION, **run}))
    assert result.keys() & {"status", "config", "steps"} == shown


@pytest.mark.parametrize(("name", "answer", "reason"), [
    ("config__update_device_settings", {"result": "done"}, "unexpected setup settings"),
    ("config__update_device_settings", {"result": {"device_id": "other"}}, "target ID"),
    ("config__update_device_settings", {"result": {"device_id": "fixture-lamp"}},
     "did not confirm the requested settings")])
def test_a_change_home_assistant_does_not_confirm_is_unverified(tmp_path, name, answer, reason):
    home = HomeFixture()
    native = home.setup_mcp.call

    async def call(tool, arguments):
        return answer if tool == name else await native(tool, arguments)

    home.setup_mcp.call = call
    outcome = asyncio.run(tools_for(home, tmp_path).run(
        "update_device_setup", {"device": "fixture-lamp", "new_name": "Desk lamp"}))
    assert outcome["status"] == "unverified" and reason in outcome["reason"]


def test_a_confirmed_change_counts_though_the_home_cannot_be_read_again(tmp_path):
    home = HomeFixture()

    async def refresh(*, force=False):
        if home.setup_mcp.writes:
            raise AppError("Home Assistant is temporarily unavailable.", 503)

    home.refresh = refresh
    outcome = asyncio.run(tools_for(home, tmp_path).run(
        "update_device_setup", {"device": "fixture-lamp", "new_name": "Desk lamp"}))
    assert outcome["status"] == "verified"


def test_settings_home_assistant_does_not_give_stop_the_change(tmp_path):
    home = HomeFixture()
    home.setup_mcp.call = AsyncMock(return_value={"result": None})
    with pytest.raises(AppError, match="unexpected setup settings"):
        asyncio.run(tools_for(home, tmp_path).run(
            "update_device_setup", {"device": "fixture-lamp", "new_name": "Desk lamp"}))


def test_a_setup_change_needs_a_request_and_outlives_an_interrupted_reply(tmp_path):
    async def scenario():
        home, change = HomeFixture(), {"device": "fixture-lamp", "new_name": "Desk lamp"}
        tools = tools_for(home, tmp_path)
        tools.consent = None
        with pytest.raises(AppError, match="requires an explicit request"):
            await tools.run("update_device_setup", change)

        native, started, release = home.setup_mcp.call, asyncio.Event(), asyncio.Event()

        async def call(tool, arguments):
            if tool in ADMIN_WRITES:
                started.set()
                await release.wait()
            return await native(tool, arguments)

        home.setup_mcp.call = call
        reply_task = asyncio.create_task(
            tools_for(home, tmp_path).run("update_device_setup", change))
        await started.wait()
        reply_task.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await reply_task
        assert home._devices["fixture-lamp"]["name_by_user"] == "Desk lamp"

    asyncio.run(scenario())


def test_a_speakers_confirmation_can_end_while_the_change_is_checked(tmp_path):
    async def scenario():
        home, store = HomeFixture(), Store(tmp_path)
        args = {"device": "глазок", "room": "зал"}
        first = HomeTools(home, store, HOUSEHOLD, household_setup=True, request_text="Да")
        first.consent = ConsentEvaluator(Judge(), first.user, first.request_text)
        await first.run("update_device_setup", args)
        pending = first.next_setup_confirmation
        second = HomeTools(home, store, HOUSEHOLD, household_setup=True, request_text="Да")
        second.pending_setup = pending
        second.consent = ConsentEvaluator(Judge(during_check=lambda: setattr(
            pending, "expires", time.monotonic() - 1)), second.user, second.request_text)
        with pytest.raises(AppError, match="confirmation expired or changed"):
            await second.run("update_device_setup", args)
        with pytest.raises(AppError, match="confirmation expired or changed"):
            pending.claim("update_room_setup", pending.change, "request")
        assert not home.setup_mcp.writes

    asyncio.run(scenario())


def test_a_tool_disabled_while_the_home_is_read_again_changes_nothing(tmp_path):
    async def scenario():
        home = HomeFixture()
        tools = tools_for(home, tmp_path, knowledge=Knowledge(Store(tmp_path)))

        async def refresh(*, force=False):
            if home.setup_lock.locked():  # The last check before the write.
                tools.knowledge.set_tool("update_device_setup", False)

        home.refresh = refresh
        with pytest.raises(AppError, match="no longer enabled"):
            await tools.run("update_device_setup", {"device": "глазок", "room": "зал"})
        assert not home.setup_mcp.writes

    asyncio.run(scenario())
