import json
import re
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .errors import AppError
from .home import Entity
from .journal import HOUSEHOLD
from .provider import TOOLS, ModelResult
from .resolver import resolve
from .store import Store, normalize_alias

DEEP_PHRASE = re.compile(r"^\s*(подумай[ -]+ещ[её]|think (?:deeper|harder))\b", re.IGNORECASE)


@dataclass(frozen=True)
class Proposal:
    entity: Entity
    desired: str
    user: str
    expires: float


def find_matches(query: str, entities: list[Entity], aliases: list[dict]) -> list[Entity]:
    words = normalize_alias(query)
    if not words:
        return []
    for alias in aliases:
        if alias["name"] == words:
            return [entity for entity in entities if entity.identity == alias["identity"]]

    candidates: list[tuple[int, Entity]] = []
    query_tokens = set(re.findall(r"\w+", words.replace("_", " ")))
    if not query_tokens:
        return []
    for entity in entities:
        name = normalize_alias(entity.name)
        names = {name, entity.id, *map(normalize_alias, entity.aliases)}
        vocabulary = " ".join(sorted(names)) + " " + entity.note
        label_tokens = set(re.findall(r"\w+", vocabulary.replace("_", " ")))
        if words in names:
            candidates.append((3, entity))
        elif words in name:
            candidates.append((2, entity))
        elif query_tokens <= label_tokens:
            candidates.append((1, entity))
    if not candidates:
        return []
    highest = max(score for score, _ in candidates)
    return [entity for score, entity in candidates if score == highest][:6]


class HomeTools:
    def __init__(self, home, store: Store, user: str, reconsidering: bool, *, knowledge=None,
                 request_text: str = "", allow_memory: bool = True):
        self.home = home
        self.store = store
        self.user = user
        self.reconsidering = reconsidering
        self.knowledge = knowledge
        self.request_text = request_text
        self.allow_memory = allow_memory
        self.inferred: dict[str, str] = {}
        self.entities: list[Entity] | None = None
        self.handles: dict[str, Entity] = {}
        self.proposal: Proposal | None = None

    def allowed(self):
        names = {tool["name"] for tool in TOOLS if not self.knowledge or self.knowledge.enabled(tool["name"])}
        if not self.allow_memory:
            names.discard("propose_memory")
        if self.reconsidering:
            names.discard("propose_on_off")
        return names

    def semantic_matches(self, query: str) -> list[Entity]:
        indexed = [{"entity_id": e.id, "label": e.name, "area": e.area, "device": e.device,
                    "model": e.model, "integration": e.integration, "device_class": e.device_class,
                    "availability": "unavailable" if e.state in {"unknown", "unavailable"} else "available"}
                   for e in self.entities or []]
        result = resolve(query, indexed)
        by_id = {e.id: e for e in self.entities or []}
        if selected := result.get("selected_entity_id"):
            item = by_id[selected]
            if result.get("selected_role") == "pet_profile_weight":
                self.inferred[item.identity] = query
            return [item]
        if result["status"] == "ambiguous":
            return [by_id[item["entity_id"]] for item in result["candidates"][:6]]
        return []

    async def run(self, name: str, arguments: dict) -> dict:
        if name not in self.allowed():
            return {"error": "This tool is disabled for the current turn."}
        if name == "propose_memory":
            if not self.knowledge or not re.match(
                r"^\s*(remember\b|save (?:a |this )?memory\b|запомни\b|сохрани в память\b)",
                self.request_text, re.I,
            ):
                return {"error": "Ask explicitly to save this memory."}
            identifier = self.knowledge.save(arguments.get("text"), self.user, "requested")
            return {"status": "saved", "memory_id": identifier}
        if name == "find_entities":
            query = arguments.get("query")
            if not isinstance(query, str) or not 1 <= len(query) <= 160:
                return {"error": "Provide a short entity name or alias."}
            if self.entities is None:
                self.entities = await self.home.catalog()
            aliases = self.store.aliases()
            exact_alias = any(alias["name"] == normalize_alias(query) for alias in aliases)
            if exact_alias:
                matches = find_matches(query, self.entities, aliases)
            else:
                refs = set(self.knowledge.bindings(query, self.user)) if self.knowledge else set()
                bound = [entity for entity in self.entities if entity.identity in refs]
                matches = bound or self.semantic_matches(query) or find_matches(query, self.entities, [])
            grants = self.store.grants()
            results = []
            for entity in matches:
                handle = secrets.token_hex(5)
                unique = len(matches) == 1
                if unique:
                    self.handles[handle] = entity
                results.append({
                    "handle": handle if unique else None,
                    "name": entity.name,
                    "type": entity.domain,
                    "area": entity.area[:80],
                    "device_class": entity.device_class[:40],
                    "may_propose_on_off": unique and entity.writable and entity.identity in grants,
                })
            return {"matches": results}
        if name not in {"read_state", "read_history", "propose_on_off"}:
            return {"error": "Unknown tool."}
        handle = arguments.get("handle")
        entity = self.handles.get(handle) if isinstance(handle, str) else None
        if entity is None:
            return {"error": "Find the entity before using a handle."}
        if name == "read_history":
            hours = arguments.get("hours")
            if type(hours) is not int or not 1 <= hours <= 24 or not hasattr(self.home, "history"):
                return {"error": "Recording is unavailable, or the period exceeds 24 hours."}
            try:
                return await self.home.history(entity, hours)
            except AppError as error:
                return {"error": str(error)}
        if name == "read_state":
            # Fetch a fresh reading instead of sending the earlier discovery snapshot.
            if hasattr(self.home, "read"):
                current = await self.home.read(entity)
            else:
                current = next((item for item in await self.home.catalog()
                                if item.identity == entity.identity), None)
            if not current:
                return {"error": "This entity is unavailable."}
            if (self.knowledge and self.allow_memory and current.identity in self.inferred
                    and current.reading()["availability"] and not current.identity.startswith("unregistered:")):
                text = f'“{self.inferred[current.identity]}” refers to the reading from {current.name}.'
                self.knowledge.save(text, HOUSEHOLD, "matched", entity_ref=current.identity)
            return current.reading()
        if self.reconsidering:
            return {"error": "A request to reconsider does not propose new actions."}
        if not entity.writable or entity.identity not in self.store.grants():
            return {"error": "This entity has no on/off grant."}
        desired = arguments.get("state")
        if self.request_text and not re.search(
            r"\b(turn|switch)\b.{0,70}\b(on|off)\b|\b(?:выключи|включи|вруби|отключи)\b",
            self.request_text, re.I,
        ):
            return {"error": "A current explicit request to change this device is required."}
        if desired not in ("on", "off") or self.proposal is not None:
            return {"error": "Only one explicit on/off change can be proposed per request."}
        self.proposal = Proposal(entity, desired, self.user, time.monotonic() + 90)
        return {"status": "waiting_for_user_confirmation", "name": entity.name, "state": desired}


async def reply(
    provider, tools: HomeTools, messages: list[dict], deep: bool,
) -> AsyncIterator[tuple[str, str]]:
    context = list(messages)
    for _ in range(5):
        result = None
        async for event in provider.stream(context, deep, tools.allowed()):
            if isinstance(event, str):
                yield "delta", event
            else:
                result = event
        if result is None:
            raise AppError("OpenAI did not complete the response.", 502)
        calls = [item for item in result.output if item["type"] == "function_call"]
        if not calls:
            return
        if len(calls) != 1:
            raise AppError("The model returned more than one tool call in a round.", 502)
        context.extend(result.output)
        call = calls[0]
        try:
            arguments = json.loads(call.get("arguments", "{}"))
            output = await tools.run(call["name"], arguments if isinstance(arguments, dict) else {})
        except json.JSONDecodeError:
            output = {"error": "Invalid tool arguments."}
        except AppError as error:
            output = {"error": str(error)}
        context.append({
            "type": "function_call_output",
            "call_id": call["call_id"],
            "output": json.dumps(output, ensure_ascii=False),
        })
    raise AppError("The assistant reached its tool-call limit.", 502)


class DemoProvider:
    """A deterministic demo using the same tool loop with synthetic devices."""

    async def stream(self, items: list[dict], deep: bool, allowed=None):
        del deep, allowed
        prompt = next(item["content"] for item in reversed(items) if item.get("role") == "user")
        prompt = prompt.casefold()
        russian = bool(re.search("[а-яё]", prompt))
        last = items[-1]
        if last.get("type") != "function_call_output":
            if any(word in prompt for word in ("temperature", "температур")):
                yield self.call("find_entities", {"query": "Example temperature"})
                return
            if any(word in prompt for word in ("lamp", "ламп", "свет")):
                yield self.call("find_entities", {"query": "Example lamp"})
                return
            text = ("Демо: спроси про температуру или попроси включить лампу."
                    if russian else "Demo mode. Ask for the temperature or ask to turn on the lamp.")
        else:
            data = json.loads(last["output"])
            if matches := data.get("matches"):
                handle = matches[0]["handle"]
                if any(word in prompt for word in ("turn on", "turn off", "включ", "выключ")):
                    state = "off" if "off" in prompt or "выключ" in prompt else "on"
                    yield self.call("propose_on_off", {"handle": handle, "state": state})
                else:
                    yield self.call("read_state", {"handle": handle})
                return
            if data.get("status") == "waiting_for_user_confirmation":
                text = "Подтверди действие в панели." if russian else "Confirm the change below."
            elif error := data.get("error"):
                text = error
            elif data.get("state") is not None:
                unit = data.get("unit") or ""
                text = f"{data['name']}: {data['state']} {unit}".strip()
            else:
                text = "This device is unavailable."
        midpoint = len(text) // 2
        yield text[:midpoint]
        yield text[midpoint:]
        yield ModelResult([])

    @staticmethod
    def call(name: str, arguments: dict) -> ModelResult:
        return ModelResult([{
            "type": "function_call", "name": name, "call_id": f"demo_{name}",
            "arguments": json.dumps(arguments),
        }])
