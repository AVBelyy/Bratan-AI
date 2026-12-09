import asyncio
import copy
import json

import pytest
from bratan_ai.errors import AppError
from bratan_ai.mcp_probe import MAX_BYTES, MCPProbe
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


def test_handshake_and_readonly_round_trip_preserve_optional_native_schema():
    def handler(body):
        if body["method"] == "initialize":
            return {"protocolVersion": "2025-03-26", "serverInfo": {"name": "fixture"}}
        if body["method"] == "notifications/initialized":
            return Response(b"", 202)
        if body["method"] == "tools/list":
            return {"tools": [READ, WRITE]}
        return {"content": [{"type": "text", "text": "12:00"}], "isError": False}

    session = Session(handler)
    client = MCPProbe("fixture", session=session)
    client.initialize()
    assert len(client.discover()) == 2
    definitions = client.function_definitions()
    assert definitions[0]["strict"] is False
    assert "required" not in definitions[0]["parameters"]
    definitions[0]["parameters"]["properties"].clear()
    assert READ["inputSchema"]["properties"]
    assert client.call_readonly(READ["name"])["isError"] is False
    assert session.trust_env is False
    assert all(not call[1]["allow_redirects"] for call in session.calls)
    assert session.calls[-1][1]["headers"]["MCP-Protocol-Version"] == "2025-03-26"
    client.close()
    assert session.closed


@pytest.mark.parametrize(
    "annotation", [None, [], {}, {"readOnlyHint": False}, {"readOnlyHint": "true"}]
)
def test_even_direct_rpc_cannot_bypass_readonly_gate(annotation):
    session = Session(lambda _: {})
    client = MCPProbe("fixture", session=session)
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
    client = MCPProbe("fixture", session=session)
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
    client = MCPProbe("fixture", session=Session(lambda _: response))
    with pytest.raises(AppError):
        client.rpc("tools/list")


def test_protocol_errors_do_not_echo_server_secrets():
    response = Response(
        json.dumps(
            {"jsonrpc": "2.0", "id": 1, "error": {"code": -1, "message": "private-secret"}}
        ).encode()
    )
    client = MCPProbe("fixture", session=Session(lambda _: response))
    with pytest.raises(AppError) as failure:
        client.rpc("tools/list")
    assert "private-secret" not in str(failure.value)


def test_model_adapter_uses_only_explicit_native_definitions(tmp_path, monkeypatch):
    provider = OpenAIProvider(Store(tmp_path))
    monkeypatch.setattr("bratan_ai.provider.os.getenv", lambda _: "fixture")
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
            async for _ in provider.stream([], False, definitions=definitions):
                pass

    asyncio.run(scenario())
    assert captured[0]["tools"] == [native]
    assert captured[1]["tools"] == []
    assert provider.store.usage()["unsettled"] == 0
