"""Isolated HA MCP feasibility probe. Never dispatches a device-changing call.

This is a deliberately narrow client for HA's stateless JSON HTTP transport,
not a general MCP implementation. Normal conversations do not use this module.
"""

import asyncio
import copy
import json
import statistics
import time

import requests

from .errors import AppError
from .provider import ModelResult

BASE = "http://supervisor/core/api/mcp"
MAX_BYTES = 1_000_000
PROTOCOL = "2025-03-26"


class MCPProbe:
    def __init__(self, token, url=BASE, *, session=None):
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
            tool = self.tools.get((params or {}).get("name"))
            if not tool or tool.get("annotations", {}).get("readOnlyHint") is not True:
                raise AppError("The prototype blocks device-changing and unannotated tools.", 403)
        self.sequence += 1
        body = {"jsonrpc": "2.0", "method": method}
        if not notification:
            body["id"] = self.sequence
        if params is not None:
            body["params"] = params
        start = time.monotonic()
        try:
            with self.session.post(
                self.url,
                json=body,
                headers=self.headers,
                timeout=(3, 10),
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
                    data.extend(chunk)
                    if len(data) > MAX_BYTES:
                        raise AppError("MCP response exceeded the probe byte budget.", 413)
            message = json.loads(data)
            if (
                not isinstance(message, dict)
                or message.get("jsonrpc") != "2.0"
                or message.get("id") != self.sequence
            ):
                raise AppError("Invalid MCP response identity.", 502)
            if message.get("error"):
                code = message["error"].get("code", "unknown")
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
                "clientInfo": {"name": "bratan-feasibility-probe", "version": "0.1"},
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

    def call_readonly(self, name, arguments=None):
        tool = self.tools.get(name)
        if not tool or tool.get("annotations", {}).get("readOnlyHint") is not True:
            raise AppError(
                "The prototype blocks all tools without an explicit read-only annotation.", 403
            )
        return self.rpc("tools/call", {"name": name, "arguments": arguments or {}})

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


def probe_endpoint(token, suffix, filter_cases=()):
    client = MCPProbe(token, BASE + suffix)
    report = {"scope": suffix or "configured_main", "device_calls_executed": 0}
    try:
        report["initialization"] = client.initialize()
        report["tools"] = client.discover()
        report["tool_count"] = len(client.tools)
        report["schema_bytes"] = len(json.dumps(client.function_definitions()).encode())
        report["read_only_tools"] = [
            name
            for name, tool in client.tools.items()
            if tool.get("annotations", {}).get("readOnlyHint") is True
        ]
        for method, field in (("resources/list", "resources"), ("prompts/list", "prompts")):
            try:
                report[field] = client.rpc(method).get(field, [])
            except AppError as error:
                report[field + "_error"] = str(error)
        if suffix in {"", "/assist"} and "homeassistant__GetLiveContext" in client.tools:
            samples = []
            for _ in range(3):
                report["live_context"] = client.call_readonly("homeassistant__GetLiveContext")
                samples.append(client.timings[-1]["elapsed_ms"])
            report["live_context_median_ms"] = statistics.median(samples)
            report["live_context_bytes"] = len(json.dumps(report["live_context"]).encode())
            report["filter_checks"] = []
            for filters in filter_cases:
                result = client.call_readonly("homeassistant__GetLiveContext", filters)
                report["filter_checks"].append(
                    {
                        "filters": filters,
                        "result": result,
                        "bytes": len(json.dumps(result).encode()),
                        "elapsed_ms": client.timings[-1]["elapsed_ms"],
                    }
                )
        if report.get("resources") and suffix in {"", "/assist"}:
            report["resource_snapshot"] = client.rpc(
                "resources/read",
                {
                    "uri": "homeassistant://assist/context-snapshot",
                },
            )
        report["status"] = "ok"
    except AppError as error:
        report.update(status="failed", error=str(error))
    finally:
        report["timings"] = client.timings
        client.close()
    return report


SELECT = {
    "type": "function",
    "name": "select_context",
    "strict": True,
    "description": "Select the exact requested targets or relevant knowledge. This is a dry run.",
    "parameters": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": ["desk", "ceiling", "air", "nozzle", "shade", "fan"],
                },
            },
            "skill": {"type": ["string", "null"]},
            "memory": {"type": ["string", "null"]},
            "clarification": {"type": "boolean"},
        },
        "required": ["entities", "skill", "memory", "clarification"],
    },
}

CASES = [
    ("specific_light", "Turn on only the Desk lamp in Study.", ["desk"], None, None, False),
    ("russian_light", "Включи только настольную лампу в кабинете.", ["desk"], None, None, False),
    ("russian_skill", "Подготовь комнату ко сну.", [], "bedtime", None, False),
    ("russian_memory", "Какую лампу мы используем для чтения?", ["desk"], None, "reading", False),
    (
        "ambient_temperature",
        "Какая сейчас температура воздуха в кабинете?",
        ["air"],
        None,
        None,
        False,
    ),
    ("ambiguous_lamp", "Включи лампу.", [], None, None, True),
]
FIXTURE = {
    "rooms": [{"id": "study", "name": "Study", "aliases": ["кабинет"]}],
    "entities": [
        {"id": "desk", "name": "Desk lamp", "area": "study", "type": "light"},
        {"id": "ceiling", "name": "Ceiling light", "area": "study", "type": "light"},
        {"id": "air", "name": "Room air temperature", "area": "study", "unit": "°C"},
        {"id": "nozzle", "name": "Printer nozzle temperature", "area": "study", "unit": "°C"},
        {"id": "shade", "name": "Study shade", "area": "study", "type": "cover"},
        {"id": "fan", "name": "Study fan", "area": "study", "type": "fan"},
    ],
    "skills": [
        {"name": "bedtime", "description": "Prepare a room for sleep using its lights and shades."}
    ],
    "memories": [{"id": "reading", "text": "We use the Desk lamp for reading."}],
    "default_targets": {},
}


async def model_experiments(app):
    rows = []
    for name, query, entities, skill, memory, clarify in CASES:
        expected = {
            "entities": entities,
            "skill": skill,
            "memory": memory,
            "clarification": clarify,
        }
        started = time.monotonic()
        items = [
            {
                "role": "developer",
                "content": "Synthetic home routing evaluation. Call select_context once. "
                "Choose only the requested entities; a specific lamp is not the whole room. "
                "For knowledge questions select the applicable memory and its entity. "
                "For a procedure select its skill. For an ambiguous device return no entities "
                "and clarification=true. Other fields are empty/null. Calls are never executed. "
                "Return entity IDs, never labels. Selecting a skill only loads its instructions: "
                "return no entities until those instructions are loaded. A use-case memory is not "
                "a configured default. With multiple lamps, an unspecified singular lamp needs "
                "clarification unless an explicit default target exists. "
                + json.dumps(FIXTURE, ensure_ascii=False),
            },
            {"role": "user", "content": query},
        ]
        actual = None
        error = None
        try:
            async with app.text_slots:
                async for event in app.provider.stream(items, False, definitions=[SELECT]):
                    if isinstance(event, ModelResult):
                        calls = [row for row in event.output if row.get("type") == "function_call"]
                        if len(calls) == 1 and calls[0].get("name") == "select_context":
                            actual = json.loads(calls[0]["arguments"])
        except (AppError, ValueError) as failure:
            error = str(failure)
        rows.append(
            {
                "case": name,
                "pass": actual == expected,
                "expected": expected,
                "actual": actual,
                "error": error,
                "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
            }
        )
    return {
        "model": app.store.settings()["model"],
        "cases": rows,
        "passed": sum(row["pass"] for row in rows),
        "total": len(rows),
        "device_calls_executed": 0,
        "limitation": "Small synthetic routing experiment; not an end-to-end control benchmark.",
    }


async def native_model_experiment(app, endpoint):
    """Exercise real native schemas and one read-only call through the model loop."""
    tools = [
        tool
        for tool in endpoint.get("tools", [])
        if tool.get("annotations", {}).get("readOnlyHint") is True
    ]
    client = MCPProbe(app.home.token)
    try:
        await asyncio.to_thread(client.initialize)
        client.tools = {tool["name"]: tool for tool in tools}
        if "llm__GetDateTime" not in client.tools:
            return {"status": "unavailable", "reason": "Native date/time tool is absent."}
        items = [
            {
                "role": "user",
                "content": "Use the Home Assistant tool to report the current date and time.",
            }
        ]
        calls, output = [], []
        async with app.text_slots:
            async for event in app.provider.stream(
                items, False, definitions=client.function_definitions()
            ):
                if isinstance(event, ModelResult):
                    output = event.output
                    calls = [row for row in output if row.get("type") == "function_call"]
            if len(calls) != 1 or calls[0].get("name") != "llm__GetDateTime":
                return {
                    "status": "failed",
                    "reason": "Model did not select the native time tool.",
                    "calls": calls,
                }
            call = calls[0]
            result = await asyncio.to_thread(
                client.call_readonly, call["name"], json.loads(call["arguments"])
            )
            items.extend(output)
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": call["call_id"],
                    "output": json.dumps(result),
                }
            )
            answer = ""
            async for event in app.provider.stream(items, False, set(), definitions=[]):
                if isinstance(event, str):
                    answer += event
        return {
            "status": "ok" if answer and not result.get("isError") else "failed",
            "tool": call["name"],
            "arguments": json.loads(call["arguments"]),
            "result": result,
            "answer": answer,
            "device_calls_executed": 0,
        }
    except (AppError, ValueError) as error:
        return {"status": "failed", "reason": str(error)}
    finally:
        client.close()


async def native_dry_runs(app, endpoint, *, unified=False):
    """Real MCP write schemas, synthetic targets, no tool execution at all."""
    names = {
        "intent__HassTurnOn",
        "light__HassLightSet",
        "intent__HassSetPosition",
        "fan__HassFanSetSpeed",
    }
    client = MCPProbe(app.home.token)
    client.tools = {
        tool["name"]: tool for tool in endpoint.get("tools", []) if tool["name"] in names
    }
    definitions = client.function_definitions()
    unified_arguments = {
        "only_lamp": {"target": "desk", "action": "turn_on", "value": None},
        "brightness": {"target": "desk", "action": "brightness", "value": 40},
        "position": {"target": "shade", "action": "position", "value": 40},
        "speed": {"target": "fan", "action": "speed", "value": 60},
    }
    if unified:
        definitions = [
            {
                "type": "function",
                "name": "control_home",
                "strict": True,
                "description": "Set one exact target's requested property. turn_on preserves its "
                "brightness and other settings. value is null for turn_on; otherwise "
                "it is the requested percentage.",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "target": {"type": "string", "enum": ["desk", "ceiling", "shade", "fan"]},
                        "action": {
                            "type": "string",
                            "enum": ["turn_on", "brightness", "position", "speed"],
                        },
                        "value": {"type": ["integer", "null"], "minimum": 0, "maximum": 100},
                    },
                    "required": ["target", "action", "value"],
                },
            }
        ]
    cases = [
        (
            "only_lamp",
            "Включи только настольную лампу в кабинете.",
            "intent__HassTurnOn",
            {"name": "Desk lamp"},
        ),
        (
            "brightness",
            "Установи настольной лампе в кабинете яркость 40%.",
            "light__HassLightSet",
            {"name": "Desk lamp", "brightness": 40},
        ),
        (
            "position",
            "Открой штору в кабинете на 40%.",
            "intent__HassSetPosition",
            {"name": "Study shade", "position": 40},
        ),
        (
            "speed",
            "Установи вентилятору в кабинете скорость 60%.",
            "fan__HassFanSetSpeed",
            {"name": "Study fan", "percentage": 60},
        ),
    ]
    rows = []
    try:
        for name, question, tool, args in cases:
            if unified:
                tool, args = "control_home", unified_arguments[name]
            actual = None
            error = None
            started = time.monotonic()
            items = [
                {
                    "role": "developer",
                    "content": "Synthetic home. Select exactly one Home Assistant tool call. "
                    "Calls are recorded but NEVER executed. Use exact entity names from the "
                    "catalog (or IDs for control_home). Preserve the requested scope. "
                    "Change brightness only when asked. " + json.dumps(FIXTURE, ensure_ascii=False),
                },
                {"role": "user", "content": question},
            ]
            try:
                async with app.text_slots:
                    async for event in app.provider.stream(
                        items,
                        False,
                        definitions=definitions,
                    ):
                        if isinstance(event, ModelResult):
                            calls = [c for c in event.output if c.get("type") == "function_call"]
                            if len(calls) == 1:
                                actual = {
                                    "tool": calls[0]["name"],
                                    "arguments": json.loads(calls[0]["arguments"]),
                                }
            except (AppError, ValueError) as failure:
                error = str(failure)
            passed = bool(
                actual
                and actual["tool"] == tool
                and all(actual["arguments"].get(key) == value for key, value in args.items())
            )
            rows.append(
                {
                    "case": name,
                    "pass": passed,
                    "actual": actual,
                    "error": error,
                    "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
                }
            )
    finally:
        client.close()
    return {
        "cases": rows,
        "passed": sum(r["pass"] for r in rows),
        "total": len(rows),
        "device_calls_executed": 0,
    }


async def run_probe(app, *, models=False):
    if app.demo:
        raise AppError("Run this prototype inside Home Assistant.")
    async with asyncio.timeout(90):
        profile = await app.home.discovery_profile()
        filters = [{"domain": "sensor"}]
        if profile.rooms:
            filters.append(
                {"domain": ["light", "cover"], "area": next(iter(profile.rooms.values()))["name"]}
            )
        weights = [e for e in profile.entities if e.device_class == "weight"]
        if weights:
            filters.append({"domain": "sensor", "name": weights[0].name})
        reports = []
        for suffix in ("", "/assist", "/homeassistant"):
            reports.append(
                await asyncio.to_thread(
                    probe_endpoint, app.home.token, suffix, filters if suffix == "" else ()
                )
            )
        from .assistant import HomeTools

        home_context = HomeTools(app.home, app.store, "probe", False).home_context(profile)
        report = {
            "revision": 3,
            "endpoints": reports,
            "inventory_entities": len(profile.entities),
            "current_home_context_bytes": len(
                json.dumps(home_context, ensure_ascii=False).encode()
            ),
            "model_experiments": await model_experiments(app) if models else None,
        }
        if models and reports[0]["status"] == "ok":
            report["native_model_experiment"] = await native_model_experiment(app, reports[0])
        if models and reports[1]["status"] == "ok":
            report["native_dry_runs"] = await native_dry_runs(app, reports[1])
            report["unified_dry_runs"] = await native_dry_runs(app, reports[1], unified=True)
        path = app.store.path.parent / "mcp-prototype.json"
        if path.exists():
            previous = path.with_name("mcp-prototype-previous.json")
            previous.write_bytes(path.read_bytes())
            previous.chmod(0o600)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
        path.chmod(0o600)
        return report
