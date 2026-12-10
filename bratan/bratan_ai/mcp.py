"""Bounded access to the trusted local HA MCP server."""

import asyncio
import copy
import json
import time
from datetime import UTC, datetime
from threading import Lock

import requests

from .errors import AppError

BASE = "http://supervisor/core/api/mcp"
MAX_BYTES = 1_000_000
PROTOCOL = "2025-03-26"


class _MCPTransport:
    def __init__(self, token, url=BASE, *, session=None, timeout=30):
        self.url = url
        self.session = session or requests.Session()
        self.session.trust_env = False
        self.headers = {
            "Authorization": "Bearer " + token,
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        self.sequence = 0
        self.tools = {}
        self.timings = []
        self.deadline = time.monotonic() + timeout

    def close(self):
        self.session.close()

    def rpc(self, method, params=None, *, notification=False):
        if method not in {
            "initialize",
            "notifications/initialized",
            "tools/list",
            "tools/call",
            "resources/list",
            "resources/read",
            "prompts/list",
            "prompts/get",
        }:
            raise AppError("Unsupported probe method.")
        if method == "tools/call":
            self.check_call(params or {})
        self.sequence += 1
        body = {"jsonrpc": "2.0", "method": method}
        if not notification:
            body["id"] = self.sequence
        if params is not None:
            body["params"] = params
        start = time.monotonic()
        remaining = self.deadline - start
        if remaining <= 0:
            raise AppError("MCP request deadline exceeded.", 503)
        try:
            with self.session.post(
                self.url,
                json=body,
                headers=self.headers,
                timeout=(min(3, remaining), min(10, remaining)),
                allow_redirects=False,
                stream=True,
            ) as response:
                if notification and response.status_code in {200, 202, 204}:
                    return {}
                if response.status_code != 200:
                    raise AppError(
                        f"MCP HTTP {response.status_code}; check integration and app access.", 502
                    )
                data = bytearray()
                for chunk in response.iter_content(8192):
                    if time.monotonic() > self.deadline:
                        raise AppError("MCP request deadline exceeded.", 503)
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        raise AppError("MCP response exceeded the probe byte budget.", 413)
            message = json.loads(data)
            if (
                not isinstance(message, dict)
                or message.get("jsonrpc") != "2.0"
                or type(message.get("id")) is not int
                or message.get("id") != self.sequence
            ):
                raise AppError("Invalid MCP response identity.", 502)
            if message.get("error"):
                failure = message["error"]
                code = failure.get("code") if isinstance(failure, dict) else None
                code = code if type(code) is int else "unknown"
                raise AppError(f"MCP protocol error {code}.", 502)
            if not isinstance(message.get("result"), dict):
                raise AppError("Invalid MCP result.", 502)
            return message["result"]
        except (requests.RequestException, ValueError, TypeError) as error:
            raise AppError("MCP transport failed or returned invalid JSON.", 502) from error
        finally:
            self.timings.append(
                {"method": method, "elapsed_ms": round((time.monotonic() - start) * 1000, 2)}
            )

    def initialize(self):
        result = self.rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL,
                "capabilities": {},
                "clientInfo": {"name": "bratan-ai", "version": "1"},
            },
        )
        version = result.get("protocolVersion")
        if version not in {"2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"}:
            raise AppError("Unsupported MCP protocol version.", 502)
        self.headers["MCP-Protocol-Version"] = version
        self.rpc("notifications/initialized", notification=True)
        return result

    def discover(self):
        tools, cursor, seen = {}, None, set()
        for _ in range(8):
            result = self.rpc("tools/list", {"cursor": cursor} if cursor else {})
            rows = result.get("tools")
            if not isinstance(rows, list):
                raise AppError("Invalid MCP tool catalog.", 502)
            for tool in rows:
                if not isinstance(tool, dict):
                    raise AppError("Invalid MCP tool definition.", 502)
                name = tool.get("name")
                if (
                    not isinstance(name, str)
                    or name in tools
                    or not isinstance(tool.get("inputSchema"), dict)
                ):
                    raise AppError("Invalid or duplicate MCP tool definition.", 502)
                tools[name] = tool
            if len(tools) > 512:
                raise AppError("MCP tool catalog exceeds the probe budget.", 413)
            cursor = result.get("nextCursor")
            if not cursor:
                self.tools = tools
                return list(tools.values())
            if not isinstance(cursor, str) or cursor in seen:
                raise AppError("Invalid MCP catalog pagination.", 502)
            seen.add(cursor)
        raise AppError("MCP catalog pagination exceeded the probe budget.", 413)


class ReadOnlyMCPClient(_MCPTransport):
    def check_call(self, params):
        if not self.readonly(self.tools.get(params.get("name"))):
            raise AppError("The prototype blocks device-changing and unannotated tools.", 403)

    def call_readonly(self, name, arguments=None):
        tool = self.tools.get(name)
        if not self.readonly(tool):
            raise AppError(
                "The prototype blocks all tools without an explicit read-only annotation.", 403
            )
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})

    @staticmethod
    def readonly(tool):
        return (
            isinstance(tool, dict)
            and isinstance(tool.get("annotations"), dict)
            and tool["annotations"].get("readOnlyHint") is True
        )

    def function_definitions(self):
        # Preserve optional fields and omission semantics. Do not force HA schemas
        # into strict mode by inserting required/null fields that HA never defined.
        return [
            {
                "type": "function",
                "name": row["name"],
                "description": row.get("description", ""),
                "parameters": copy.deepcopy(row["inputSchema"]),
                "strict": False,
            }
            for row in self.tools.values()
        ]


# HA 2026.12 Home Assistant tool set. Keep the permitted fields narrower than HA's schemas.
ADMIN_READS = {
    "config__get_device_settings": {"device_id"},
    "config__get_area_settings": {"area_id"},
    "automation__list_automations": {"offset"},
    "automation__get_config": {"entity_id"},
    "trace__list_traces": {"entity_id"},
    "trace__get_trace": {"trace_id"},
}
ADMIN_WRITES = {
    "config__update_device_settings": ({"device_id"}, {"name_by_user", "area_id", "labels"}),
    "config__create_area": ({"name"}, set()),
    "config__update_area_settings": ({"area_id"}, {"name", "aliases"}),
}


class SetupMCPClient(_MCPTransport):
    def __init__(self, token, *, session=None):
        super().__init__(token, BASE + "/homeassistant", session=session, timeout=8)

    def check_call(self, params):
        name, arguments = params.get("name"), params.get("arguments")
        tool = self.tools.get(name, {})
        annotation = tool.get("annotations") or {}
        if not isinstance(arguments, dict) or not isinstance(annotation, dict):
            raise AppError("Invalid Home Assistant setup arguments.", 403)
        fields = set(arguments)
        if name in ADMIN_WRITES:
            required, optional = ADMIN_WRITES[name]
            allowed = (
                annotation.get("readOnlyHint") is False
                and required <= fields <= required | optional
                and (not optional or bool(fields & optional))
            )
        else:
            allowed = annotation.get("readOnlyHint") is True and fields == ADMIN_READS.get(name)
        schema = tool.get("inputSchema", {})
        if not allowed or not fields <= set(schema.get("properties", {})):
            raise AppError("The requested Home Assistant MCP operation is unavailable.", 403)


class HomeSetupMCP:
    def __init__(self, token):
        self.token = token
        self._catalog_lock = Lock()
        self._tools = {}
        self._expires = 0.0

    async def call(self, name, arguments):
        return await asyncio.to_thread(self._call, name, arguments)

    def _call(self, name, arguments):
        client = SetupMCPClient(self.token)
        try:
            client.initialize()
            with self._catalog_lock:
                if time.monotonic() >= self._expires:
                    client.discover()
                    self._tools = {
                        key: value for key, value in client.tools.items()
                        if key in ADMIN_READS or key in ADMIN_WRITES
                    }
                    self._expires = time.monotonic() + 300
                client.tools = self._tools
            result = client.rpc("tools/call", {"name": name, "arguments": arguments})
            if result.get("isError", False) is not False:
                raise AppError("Home Assistant rejected the MCP operation.", 409)
            data = result.get("structuredContent")
            if data is None:
                content = result.get("content", [])
                if len(content) != 1 or content[0].get("type") != "text":
                    raise ValueError("Missing MCP content")
                data = json.loads(content[0]["text"])
            if not isinstance(data, dict):
                raise ValueError("Invalid MCP content")
            return data
        except (ValueError, TypeError, AttributeError, KeyError) as error:
            raise AppError("Home Assistant returned invalid MCP data.", 502) from error
        finally:
            client.close()


class HomeContextMCP:
    """Lazy discovery, no admin catalog, and a cooldown when MCP is unavailable."""

    def __init__(self, token):
        self.token = token
        self._lock = Lock()
        self._tools = None
        self._expires = 0.0
        self._retry = 0.0
        self.state = "not_checked"

    async def read(self, filters):
        return await asyncio.to_thread(self._read, filters)

    def _read(self, filters):
        with self._lock:
            if time.monotonic() < self._retry:
                raise AppError("HA MCP is temporarily unavailable; using registry reads.", 503)
            client = ReadOnlyMCPClient(self.token, timeout=8)
            try:
                client.initialize()
                if self._tools is None or time.monotonic() >= self._expires:
                    client.discover()
                    self._tools = copy.deepcopy(client.tools)
                    self._expires = time.monotonic() + 300
                else:
                    client.tools = self._tools
                name = "homeassistant__GetLiveContext"
                tool = client.tools.get(name, {})
                if not client.readonly(tool):
                    raise AppError("Enable the HA MCP Device control API for live context.", 503)
                properties = tool.get("inputSchema", {}).get("properties", {})
                if any(key not in properties for key in filters):
                    raise AppError(
                        "This HA MCP version does not support the requested filters.", 503
                    )
                result = client.call_readonly(name, filters)
                if result.get("isError"):
                    raise AppError("No exposed entities matched the MCP filters.", 404)
                self.state = "available"
                return {
                    "source": "ha_mcp",
                    "coverage": "HA exposed entities only",
                    "retrieved_at": datetime.now(UTC).isoformat(),
                    "context": result.get("content", []),
                }
            except AppError as error:
                if error.status == 404:
                    self.state = "available"
                    raise
                self.state = "unavailable"
                self._tools = None
                self._retry = time.monotonic() + 60
                raise
            finally:
                client.close()
