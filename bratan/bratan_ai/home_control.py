"""Changing a device through Home Assistant and verifying that the change took effect."""

import asyncio
from contextlib import contextmanager, nullcontext

from websockets.exceptions import WebSocketException

from .controls import service_plan, state_matches
from .entities import (
    UNAVAILABLE,
    Entity,
    change_outcome,
    entity_from_state,
    expected_outcome,
)
from .errors import AppError

NOT_SENT = "The device is unavailable. No command was sent."


def unreachable(row: dict | None, desired, service: str) -> bool:
    """Whether a device can take no command now: it is unavailable or lacks the option."""
    return (not row or row["state"] in UNAVAILABLE or service == "select_option"
            and desired not in row.get("attributes", {}).get("options", []))


class DeviceControl:
    """HomeAssistant's device changes. Each change is checked against the latest registry entry
    and state first, and reported verified only once Home Assistant shows it."""

    REPORT_SECONDS = 1.5

    def expected_change(self, entity: Entity, desired) -> dict | None:
        """What change() returns if the device does as it is told, by the state it is in now, as
        control_home reports it; None when that is unclear. Reads and sends nothing."""
        row = self._states.get(self._identities.get(entity.identity, entity.id))
        if row is None:
            return None
        service, _ = service_plan(entity, desired)
        if unreachable(row, desired, service):
            return {"outcome": "blocked", "reason": NOT_SENT}
        return expected_outcome(row, desired, service)

    async def change(self, entity: Entity, desired, is_allowed) -> dict:
        current = await self.read(entity)
        if not current or current.identity != entity.identity:
            raise AppError("The device changed. Start a new request.", 409)
        if ((current.area_id or current.area) != (entity.area_id or entity.area)
                or set(current.members) != set(entity.members)):
            raise AppError("The device scope changed. Ask for the action again.", 409)
        entity = current
        service, data = service_plan(entity, desired)
        # A live watcher already holds every state and reports the change as an event.
        watched = self._watching
        with self._updates(entity.id) if watched else nullcontext() as updates:
            async with self.socket() as ws:
                entry = await self.call(ws, 1, "config/entity_registry/get", entity_id=entity.id)
                if (entry["id"] != entity.identity
                        or entry.get("hidden_by") or entry.get("disabled_by")):
                    raise AppError("The device changed. Start a new request.", 409)
                if watched:
                    existing = self._states.get(entity.id)
                else:
                    states = await self.call(ws, 2, "get_states")
                    existing = next((row for row in states if row["entity_id"] == entity.id), None)
                if unreachable(existing, desired, service):
                    raise AppError(NOT_SENT, 409)
                # Re-admit capabilities from the latest state, including numeric feature flags.
                latest = entity_from_state(
                    existing, entry, self._devices, self._areas, self._services)
                if latest is None or service_plan(latest, desired) != (service, data):
                    raise AppError("The device capabilities changed. Ask again.", 409)
                if not is_allowed():
                    raise AppError("Write access to this device was revoked.", 403)
                if state_matches(existing, desired, service):
                    return {"outcome": "already_set", "state": existing["state"]}
                try:
                    await asyncio.wait_for(
                        self.call(ws, 3, "call_service", domain=entity.domain, service=service,
                                  target={"entity_id": entity.id},
                                  **({"service_data": data} if data else {})), timeout=4,
                    )
                except (AppError, OSError, TimeoutError, WebSocketException, ValueError):
                    # A missing reply does not establish whether Core dispatched the command.
                    pass
            if watched and (result := await self._reported(entity, desired, service, updates)):
                return result
        # Without a report, read the state from Home Assistant itself.
        try:
            async with self.socket() as ws:
                for attempt in range(1 if watched else 4):
                    if attempt:
                        await asyncio.sleep(0.35)
                    rows = await self.call(ws, attempt + 1, "get_states")
                    row = next((row for row in rows if row["entity_id"] == entity.id), None)
                    if row and (outcome := change_outcome(row, desired, service)):
                        entry = await self.call(
                            ws, 5, "config/entity_registry/get", entity_id=entity.id)
                        if entry["id"] == entity.identity:
                            return {"outcome": outcome, "state": row["state"]}
                        break
        except AppError:
            pass
        return {"outcome": "unknown", "state": None}

    @contextmanager
    def _updates(self, entity_id: str):
        """Collect the state events of one entity while a change is under way."""
        queue = asyncio.Queue()
        self._waiters.setdefault(entity_id, set()).add(queue)
        try:
            yield queue
        finally:
            waiters = self._waiters[entity_id]
            waiters.discard(queue)
            if not waiters:
                del self._waiters[entity_id]

    async def _reported(self, entity: Entity, desired, service: str, updates) -> dict | None:
        """The outcome once a state event shows it, or None if none does in time."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.REPORT_SECONDS
        row = self._states.get(entity.id)
        while True:
            if (row and self._registry.get(entity.id, {}).get("id") == entity.identity
                    and (outcome := change_outcome(row, desired, service))):
                return {"outcome": outcome, "state": row["state"]}
            try:
                async with asyncio.timeout(deadline - loop.time()):
                    row = await updates.get()
            except TimeoutError:
                return None
