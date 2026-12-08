import json
import re
import secrets
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

from .errors import AppError
from .home import Entity
from .provider import ModelResult
from .store import Store, normalize_alias

DEEP_PHRASE = re.compile(r"^\s*(подумай[ -]+ещ[её]|think (?:deeper|harder))\b", re.IGNORECASE)


@dataclass(frozen=True)
class Proposal:
    entity: Entity
    desired: str
    user: str
    expires: float


class Reviews:
    def __init__(self) -> None:
        self.pending: dict[str, Proposal] = {}

    def add(self, proposal: Proposal) -> dict:
        now = time.monotonic()
        self.pending = {key: saved for key, saved in self.pending.items() if saved.expires > now}
        if len(self.pending) >= 100:
            raise AppError("Too many requests are waiting for review.", 429)
        key = secrets.token_urlsafe(24)
        self.pending[key] = proposal
        return {"id": key, "name": proposal.entity.name, "target": proposal.desired}

    def take(self, key: str, user: str) -> Proposal:
        proposal = self.pending.get(key)
        if not proposal or proposal.user != user:
            raise AppError("This review is no longer available.", 404)
        self.pending.pop(key)
        if proposal.expires <= time.monotonic():
            raise AppError("This review expired. Ask for the change again.", 409)
        return proposal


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
        label_tokens = set(re.findall(r"\w+", f"{name} {entity.id}".replace("_", " ")))
        if words in {name, entity.id}:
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
    def __init__(self, home, store: Store, user: str, reconsidering: bool):
        self.home = home
        self.store = store
        self.user = user
        self.reconsidering = reconsidering
        self.entities: list[Entity] | None = None
        self.handles: dict[str, Entity] = {}
        self.proposal: Proposal | None = None

    async def run(self, name: str, arguments: dict) -> dict:
        if name == "find_entities":
            query = arguments.get("query")
            if not isinstance(query, str) or not 1 <= len(query) <= 160:
                return {"error": "Provide a short entity name or alias."}
            if self.entities is None:
                self.entities = await self.home.catalog()
            matches = find_matches(query, self.entities, self.store.aliases())
            grants = self.store.grants()
            results = []
            for entity in matches:
                handle = secrets.token_hex(5)
                self.handles[handle] = entity
                results.append({
                    "handle": handle,
                    "name": entity.name,
                    "type": entity.domain,
                    "may_propose_on_off": entity.writable and entity.identity in grants,
                })
            return {"matches": results}
        if name not in {"read_state", "propose_on_off"}:
            return {"error": "Unknown tool."}
        handle = arguments.get("handle")
        entity = self.handles.get(handle) if isinstance(handle, str) else None
        if entity is None:
            return {"error": "Find the entity before using a handle."}
        if name == "read_state":
            # Fetch a fresh reading instead of sending the earlier discovery snapshot.
            current = next(
                (item for item in await self.home.catalog() if item.identity == entity.identity),
                None,
            )
            return current.reading() if current else {"error": "This entity is unavailable."}
        if self.reconsidering:
            return {"error": "A request to reconsider does not propose new actions."}
        if not entity.writable or entity.identity not in self.store.grants():
            return {"error": "This entity has no on/off grant."}
        desired = arguments.get("state")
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
        async for event in provider.stream(context, deep):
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

    async def stream(self, items: list[dict], deep: bool):
        del deep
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
