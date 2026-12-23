"""Changing devices through Home Assistant and verifying that the changes took effect."""

import asyncio
import json
from contextlib import contextmanager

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

    # Home Assistant answers a command once its integration has carried it out, and a device that
    # it polls has been read again by then. Any other device reports the change by itself: the
    # switches of Home Assistant's own pages give it this long from the answer on.
    REPORT_SECONDS = 2
    ANSWER_SECONDS = 4  # How long a conversation waits for the answer itself.

    def expected_change(self, entity: Entity, desired) -> dict | None:
        """What change() returns of a device that does as it is told, by the state it is in now,
        as control_home reports it; None when that is unclear. Reads and sends nothing."""
        row = self._states.get(self._identities.get(entity.identity, entity.id))
        if row is None:
            return None
        service, _ = service_plan(entity, desired)
        if unreachable(row, desired, service):
            return {"outcome": "blocked", "reason": NOT_SENT}
        return expected_outcome(row, desired, service)

    async def change(self, changes: list, is_allowed) -> list[dict]:
        """Make the changes, (entity, desired) each, at once over one connection. Returns what
        became of each once Home Assistant shows them all or the devices' time is up: a command
        that its device has not confirmed by then is "sent", and one that failed "unknown"."""
        results = dict.fromkeys(entity.id for entity, _ in changes)
        try:
            async with self.socket() as ws:
                entries = await self.call(ws, 1, "config/entity_registry/get_entries",
                                          entity_ids=list(results))
                if not self._watching:  # Else a live watcher keeps the states current.
                    await self.call(ws, 2, "subscribe_events", event_type="state_changed")
                    for row in await self.call(ws, 3, "get_states"):
                        self.apply_state_event({"entity_id": row["entity_id"], "new_state": row})
                if not is_allowed():
                    raise AppError("Write access to this device was revoked.", 403)
                with self._updates(results) as updates:
                    commands, waiting = {}, {}
                    for number, (entity, desired) in enumerate(changes, 4):
                        row = self._states.get(entity.id)
                        try:
                            service, data = self._admit(
                                entity, desired, entries.get(entity.id), row)
                        except AppError as error:
                            results[entity.id] = {"outcome": "blocked", "reason": str(error)}
                            continue
                        if state_matches(row, desired, service):
                            results[entity.id] = {"outcome": "already_set", "state": row["state"]}
                            continue
                        results[entity.id] = {"outcome": "unknown", "state": row["state"]}
                        commands[number], waiting[entity.id] = entity.id, (desired, service)
                        updates.put_nowait(row)  # A cover may already be on its way there.
                        await ws.send(json.dumps({
                            "id": number, "type": "call_service", "domain": entity.domain,
                            "service": service, "target": {"entity_id": entity.id},
                            **({"service_data": data} if data else {})}))
                    await self._reports(ws, commands, waiting, updates, results)
        except AppError as error:  # What has no result by now was never sent.
            blocked = {"outcome": "blocked", "reason": str(error)}
            results = {key: result or blocked for key, result in results.items()}
        return list(results.values())

    def _admit(self, entity: Entity, desired, entry: dict | None, row: dict | None) -> tuple:
        """The service and data of a change, if the device's latest registry entry, state and
        capabilities still allow it."""
        if (not entry or entry["id"] != entity.identity
                or entry.get("hidden_by") or entry.get("disabled_by")):
            raise AppError("The device changed. Start a new request.", 409)
        service, data = service_plan(entity, desired)
        if unreachable(row, desired, service):
            raise AppError(NOT_SENT, 409)
        # Re-admit capabilities from the latest state, including numeric feature flags.
        latest = entity_from_state(row, entry, self._devices, self._areas, self._services)
        if latest is None or service_plan(latest, desired) != (service, data):
            raise AppError("The device capabilities changed. Ask again.", 409)
        if (latest.area_id, set(latest.members)) != (entity.area_id, set(entity.members)):
            raise AppError("The device scope changed. Ask for the action again.", 409)
        return service, data

    async def _reports(self, ws, commands: dict, waiting: dict, updates, results: dict) -> None:
        """Note what Home Assistant shows of each change until it has shown them all or the last
        device's time is up. A command that it refuses is not waited for: it stays "unknown"."""
        loop = asyncio.get_running_loop()
        until = dict.fromkeys(waiting, loop.time() + self.ANSWER_SECONDS)

        async def listen():
            async for raw in ws:
                message = json.loads(raw)
                if message.get("type") == "event":
                    self.apply_state_event(message["event"].get("data") or {})
                elif message.get("id") in commands:
                    updates.put_nowait(message)

        listener = asyncio.create_task(listen())
        try:
            while waiting:
                async with asyncio.timeout_at(max(until[entity_id] for entity_id in waiting)):
                    update = await updates.get()
                if "success" not in update:  # A device's state.
                    entity_id = update["entity_id"]
                    if entity_id in waiting and (
                            outcome := change_outcome(update, *waiting[entity_id])):
                        del waiting[entity_id]
                        results[entity_id] = {"outcome": outcome, "state": update["state"]}
                elif update["success"]:
                    until[commands[update["id"]]] = loop.time() + self.REPORT_SECONDS
                else:
                    waiting.pop(commands[update["id"]], None)
        except TimeoutError:
            for entity_id in waiting:
                results[entity_id] = {"outcome": "sent",
                                      "state": self._states.get(entity_id, {}).get("state")}
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    @contextmanager
    def _updates(self, entity_ids):
        """Collect the state events of these entities while their changes are under way."""
        queue = asyncio.Queue()
        for entity_id in entity_ids:
            self._waiters.setdefault(entity_id, set()).add(queue)
        try:
            yield queue
        finally:
            for entity_id in entity_ids:
                waiters = self._waiters[entity_id]
                waiters.discard(queue)
                if not waiters:
                    del self._waiters[entity_id]
