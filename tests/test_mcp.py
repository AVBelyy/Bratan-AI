import asyncio
import copy
import json

import pytest
from bratan_ai.errors import AppError
from bratan_ai.mcp import (
    MAX_BYTES,
    HomeContextMCP,
    HomeSetupMCP,
    ReadOnlyMCPClient,
    SetupMCPClient,
)
from bratan_ai.provider import OpenAIProvider
from bratan_ai.store import Store

READ = {
    "name": "llm__GetDateTime",
    "description": "Read time",
    "inputSchema": {"type": "object", "properties": {"format": {"type": "string"}}},
    "annotations": {"readOnlyHint": True},
}
WRITE = {
    "name": "intent__HassTurnOn",
    "inputSchema": {"type": "object", "properties": {}},
    "annotations": {"readOnlyHint": False},
}


class Response:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def iter_content(self, _):
        yield self.data


class Session:
    def __init__(self, handler):
        self.handler, self.calls, self.closed = handler, [], False

    def post(self, url, **kwargs):
        self.calls.append((url, copy.deepcopy(kwargs)))
        body = kwargs["json"]
        result = self.handler(body)
        if isinstance(result, Response):
            return result
        return Response(
            json.dumps({"jsonrpc": "2.0", "id": body.get("id"), "result": result}).encode()
        )

    def close(self):
        self.closed = True


def test_handshake_and_readonly_round_trip():
    def handler(body):
        if body["method"] == "initialize":
            return {"protocolVersion": "2025-03-26", "serverInfo": {"name": "fixture"}}
        if body["method"] == "notifications/initialized":
            return Response(b"", 202)
        if body["method"] == "tools/list":
            return {"tools": [READ, WRITE]}
        return {"content": [{"type": "text", "text": "12:00"}], "isError": False}

    session = Session(handler)
    client = ReadOnlyMCPClient("fixture", session=session)
    client.initialize()
    assert len(client.discover()) == 2
    assert client.call_readonly(READ["name"])["isError"] is False
    assert session.trust_env is False
    assert all(not call[1]["allow_redirects"] for call in session.calls)
    assert session.calls[-1][1]["headers"]["MCP-Protocol-Version"] == "2025-03-26"
    client.close()
    assert not session.closed  # The caller's session stays open for its next call.
    own = ReadOnlyMCPClient("fixture")
    own.session = Session(handler)
    own.close()
    assert own.session.closed  # A client closes only the session it opened.


@pytest.mark.parametrize(
    "annotation", [None, [], {}, {"readOnlyHint": False}, {"readOnlyHint": "true"}]
)
def test_even_direct_rpc_cannot_bypass_readonly_gate(annotation):
    session = Session(lambda _: {})
    client = ReadOnlyMCPClient("fixture", session=session)
    client.tools[WRITE["name"]] = {**WRITE, "annotations": annotation}
    with pytest.raises(AppError, match="blocks"):
        client.rpc("tools/call", {"name": WRITE["name"], "arguments": {}})
    assert session.calls == []


def test_catalog_pagination_and_loop_detection():
    session = Session(
        lambda body: (
            {"tools": [READ], "nextCursor": "same"}
            if not body.get("params", {}).get("cursor")
            else {"tools": [WRITE], "nextCursor": "same"}
        )
    )
    client = ReadOnlyMCPClient("fixture", session=session)
    with pytest.raises(AppError, match="pagination"):
        client.discover()
    assert len(session.calls) == 2


@pytest.mark.parametrize(
    "response",
    [
        Response(b"redirect", 302),
        Response(b"unauthorized", 401),
        Response(b"not JSON"),
        Response(b"[]"),
        Response(json.dumps({"jsonrpc": "2.0", "id": 999, "result": {}}).encode()),
        Response(b" " * (MAX_BYTES + 1)),
    ],
)
def test_transport_rejects_bad_or_oversized_responses(response):
    client = ReadOnlyMCPClient("fixture", session=Session(lambda _: response))
    with pytest.raises(AppError):
        client.rpc("tools/list")


def test_protocol_errors_do_not_echo_server_secrets():
    response = Response(
        json.dumps(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "private-secret"}}
        ).encode()
    )
    client = ReadOnlyMCPClient("fixture", session=Session(lambda _: response))
    with pytest.raises(AppError) as failure:
        client.rpc("tools/list")
    assert "private-secret" not in str(failure.value)


def test_model_adapter_uses_only_explicit_native_definitions(tmp_path, monkeypatch):
    provider = OpenAIProvider(Store(tmp_path))
    monkeypatch.setenv("OPENAI_API_KEY", "fixture")
    captured = []

    def events(_key, body):
        captured.append(body)
        yield {
            "type": "response.completed",
            "response": {
                "output": [],
                "usage": {"input_tokens": 10, "output_tokens": 1},
            },
        }

    monkeypatch.setattr(provider, "_events", events)
    native = {
        "type": "function",
        "name": READ["name"],
        "strict": False,
        "parameters": READ["inputSchema"],
    }

    async def scenario():
        for definitions in ([native], []):
            async for _ in provider.stream([], definitions=definitions):
                pass

    asyncio.run(scenario())
    assert captured[0]["tools"] == [native]
    assert captured[1]["tools"] == []
    assert provider.store.usage()["unsettled"] == 0


def server(*pages, answer=None, version="2025-03-26"):
    """Home Assistant's MCP server: its catalog page by page, and what each tool answers."""
    listed = iter(pages)
    return Session(lambda body: {
        "initialize": lambda: {"protocolVersion": version},
        "notifications/initialized": lambda: Response(b"", 202),
        "tools/list": lambda: next(listed),
    }.get(body["method"], lambda: answer)())


@pytest.mark.parametrize(("pages", "refusal"), [
    ([{"tools": {}}], "Invalid MCP tool catalog"), ([{"tools": ["read"]}], "tool definition"),
    ([{"tools": [READ, READ]}], "duplicate"),
    ([{"tools": [{**READ, "name": str(n)} for n in range(513)]}], "catalog exceeds its budget"),
    ([{"tools": [], "nextCursor": str(page)} for page in range(8)], "pagination exceeded")])
def test_a_catalog_that_breaks_the_protocol_is_refused(pages, refusal):
    with pytest.raises(AppError, match=refusal):
        ReadOnlyMCPClient("fixture", session=server(*pages)).discover()


def test_a_client_keeps_to_the_protocol_and_its_deadline():
    session = server({"tools": []}, version="1999-01-01")
    client = ReadOnlyMCPClient("fixture", session=session)
    with pytest.raises(AppError, match="Unsupported MCP protocol version"):
        client.initialize()
    with pytest.raises(AppError, match="Unsupported MCP method"):
        client.rpc("resources/list")
    with pytest.raises(AppError, match="explicit read-only annotation"):
        client.call_readonly(READ["name"])
    session.handler = lambda _: []
    with pytest.raises(AppError, match="Invalid MCP result"):
        client.rpc("tools/list")

    def late(_):
        client.deadline = 0
        return {}

    session.handler = late
    for _ in range(2):  # While the answer arrives, then before the next request.
        with pytest.raises(AppError, match="deadline exceeded"):
            client.rpc("tools/list")
    with pytest.raises(AppError, match="Invalid Home Assistant setup arguments"):
        SetupMCPClient("fixture", session=session).rpc("tools/call", {"name": "any"})


SETTINGS = {"name": "config__get_area_settings", "annotations": {"readOnlyHint": True},
            "inputSchema": {"properties": {"area_id": {}}}}


@pytest.mark.parametrize(("answer", "status"), [
    ({"isError": True}, 409), ({"content": []}, 502),
    ({"content": [{"type": "text", "text": "[]"}]}, 502),
    ({"content": [{"type": "text", "text": '{"result": 1}'}]}, 200)])
def test_setup_takes_only_a_whole_answer(answer, status):
    setup = HomeSetupMCP("fixture")
    setup.http = server({"tools": [SETTINGS]}, answer=answer)
    call = setup.call(SETTINGS["name"], {"area_id": "study"})
    if status == 200:
        assert asyncio.run(call) == {"result": 1}
    else:
        with pytest.raises(AppError) as refused:
            asyncio.run(call)
        assert refused.value.status == status


CONTEXT = {"name": "homeassistant__GetLiveContext", "annotations": {"readOnlyHint": True},
           "inputSchema": {"properties": {"area": {}}}}


@pytest.mark.parametrize(("tool", "filters", "answer", "status", "state"), [
    (CONTEXT, {"area": "Study"}, {"content": ["on"]}, 200, "available"),
    (CONTEXT, {"area": "Study"}, {"isError": True}, 404, "available"),
    (CONTEXT, {"floor": "1"}, {}, 503, "unavailable"),
    ({**CONTEXT, "annotations": {}}, {}, {}, 503, "unavailable")])
def test_the_homes_live_context_is_read_when_home_assistant_offers_it(
        tool, filters, answer, status, state):
    context = HomeContextMCP("fixture")
    context.http = server({"tools": [tool]}, answer=answer)
    if status == 200:
        for _ in range(2):  # The second read knows the catalog.
            assert asyncio.run(context.read(filters))["context"] == ["on"]
    else:
        with pytest.raises(AppError) as refused:
            asyncio.run(context.read(filters))
        assert refused.value.status == status
    assert context.state == state
