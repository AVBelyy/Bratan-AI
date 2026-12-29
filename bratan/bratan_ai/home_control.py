"""Changing devices through Home Assistant and verifying that the changes took effect."""

import asyncio
import json
from collections import Counter
from contextlib import contextmanager
from itertools import chain, count

from .controls import (
    came_near,
    in_order,
    motions,
    native_value,
    service_data,
    service_for,
    setting_of,
    shown_label,
    state_matches,
)
from .entities import Entity, entity_from_state
from .errors import AppError

NOT_SENT = "The device is unavailable. No command was sent."
NOT_NOW = "The device cannot do that in its current state. No command was sent."
NOT_REACHED = "An earlier change of this device did not finish. No command was sent."


def blocked(reason) -> dict:
    return {"outcome": "blocked", "reason": str(reason)}


class DeviceControl:
    """HomeAssistant's device changes. Each change is checked against the latest registry entry
    and state first, and reported verified only once Home Assistant shows it."""

    # Home Assistant answers a command once its integration has carried it out, and a device that
    # it polls has been read again by then. Any other device reports the change by itself: the
    # switches of Home Assistant's own pages give it this long from the answer on.
    REPORT_SECONDS = 2
    ANSWER_SECONDS = 4  # How long a conversation waits for the answer itself,
    TURN_SECONDS = 10  # or for one without which the device does not get its next command.

    def expected_changes(self, changes: list) -> list[dict]:
        """What can be told of changes, as change() takes them, before they are made: a device is
        already so, cannot do that now, or sets out for it. Any other is "in_progress", as is one
        that gets several commands. Reads and sends nothing."""
        commands = Counter(entity_id for entity_id, _ in {
            (entity.id, service_for(entity, desired)) for entity, desired in changes})
        return [self._expected(entity, desired) if commands[entity.id] == 1
                else {"outcome": "in_progress"} for entity, desired in changes]

    def _expected(self, entity: Entity, desired) -> dict:
        key = self._identities.get(entity.identity, entity.id)
        row = self._states.get(key)
        try:
            asked, service = self._admit(entity, desired, self._registry.get(key), row)
        except AppError as error:
            return blocked(error)
        if state_matches(row, asked, service):
            return {"outcome": "already_set", "state": row["state"]}
        ways = motions(row, asked, service)
        return ({"outcome": "moving", "state": ways.pop()} if len(ways) == 1
                else {"outcome": "in_progress"})

    async def change(self, changes: list, is_allowed) -> list[dict]:
        """Make the changes, (entity, desired) each, over one connection: all devices at once, and
        several changes of one device in turn. Returns what became of each once Home Assistant
        shows them all or the devices' time is up: a command that its device has not confirmed by
        then is "sent", and one that failed "unknown"."""
        results, plan = [None] * len(changes), {}
        for position, (entity, desired) in enumerate(changes):
            plan.setdefault(entity.id, {})[position] = desired, service_for(entity, desired)
        plan = {entity_id: in_order(asked) for entity_id, asked in plan.items()}
        turns = max(map(len, plan.values()), default=1)
        try:
            async with self.socket(timeout=10 + (turns - 1) * (
                    self.TURN_SECONDS + self.REPORT_SECONDS)) as ws:
                entries = await self.call(ws, 1, "config/entity_registry/get_entries",
                                          entity_ids=list(plan))
                if not self._watching:  # Else a live watcher keeps the states current.
                    await self.call(ws, 2, "subscribe_events", event_type="state_changed")
                    for row in await self.call(ws, 3, "get_states"):
                        self.apply_state_event({"entity_id": row["entity_id"], "new_state": row})
                if not is_allowed():
                    raise AppError("Write access to this device was revoked.", 403)
                with self._updates(plan) as updates:
                    await self._carry_out(ws, changes, plan, entries, updates, results)
        except AppError as error:  # What has no result by now was never sent.
            results = [result or blocked(error) for result in results]
        return results

    def _admit(self, entity: Entity, desired, entry: dict | None, row: dict | None) -> tuple:
        """What a change asks in Home Assistant's own units, and its service, if the device's
        latest registry entry, state and capabilities still allow it."""
        if (not entry or entry["id"] != entity.identity
                or entry.get("hidden_by") or entry.get("disabled_by")):
            raise AppError("The device changed. Start a new request.", 409)
        service = service_for(entity, desired)
        # As in Home Assistant itself, one whose state is unknown takes commands: a shade that
        # reports nothing, or a room's choice of scenes while none of them is on.
        if not row or row["state"] == "unavailable":
            raise AppError(NOT_SENT, 409)
        latest = entity_from_state(row, entry, self._devices, self._areas, self._services,
                                   self.units)
        if latest is None or (
                latest.area_id, set(latest.members)) != (entity.area_id, set(entity.members)):
            raise AppError("The device scope changed. Ask for the action again.", 409)
        asked = native_value(desired, row, self.units.home_temperature)
        if not state_matches(row, asked, service):
            try:  # By the options and numeric feature flags that the device has right now.
                service_for(latest, desired)
            except AppError as error:
                raise AppError(NOT_NOW, 409) from error
        return asked, service

    async def _carry_out(self, ws, changes: list, plan: dict, entries: dict, updates,
                         results: list) -> None:
        """Send each device its commands, the next one when it shows the last or its time for that
        is up, and note what Home Assistant shows of each change, until it has shown them all or
        the last device's time is up. A command that it refuses is not waited for: it stays
        "unknown", and the device gets no more of them."""
        loop, numbers = asyncio.get_running_loop(), count(4)
        commands = {}  # What each command was: its device and the positions of its changes.
        waiting = {}  # What is asked, by the position of its change, with the state before.
        until = {}  # When the time of each device is up.
        begun, answered = set(), set()

        async def proceed(entity_id):
            """Send the device's next command, if it needs one more."""
            until.pop(entity_id, None)
            answered.discard(entity_id)
            row = self._states.get(entity_id)
            while plan[entity_id]:
                (service, positions), admitted, data = plan[entity_id][0], {}, {}
                for position in positions:
                    try:
                        admitted[position] = self._admit(*changes[position],
                                                         entries.get(entity_id), row)
                    except AppError as error:
                        results[position] = blocked(error)
                        return give_up(entity_id)
                plan[entity_id].pop(0)
                for position, (asked, by) in admitted.items():
                    # After a command, the device may be about to change what it shows.
                    if entity_id not in begun and state_matches(row, asked, by):
                        results[position] = {"outcome": "already_set", "state": row["state"]}
                        continue
                    results[position] = {"outcome": "unknown", "state": row["state"]}
                    waiting[position] = asked, by, row
                    data |= service_data(asked, by)
                if sent := [position for position in admitted if position in waiting]:
                    number = next(numbers)
                    commands[number] = entity_id, sent
                    begun.add(entity_id)
                    until[entity_id] = loop.time() + (
                        self.TURN_SECONDS if plan[entity_id] else self.ANSWER_SECONDS)
                    updates.put_nowait(row)  # A cover may already be on its way there.
                    await ws.send(json.dumps({
                        "id": number, "type": "call_service",
                        "domain": entity_id.partition(".")[0], "service": service,
                        "target": {"entity_id": entity_id},
                        **({"service_data": data} if data else {})}))
                    return None

        def give_up(entity_id):
            """Leave out what the device has not been told yet."""
            for position in chain(*(positions for _, positions in plan[entity_id])):
                results[position] = results[position] or blocked(NOT_REACHED)
            plan[entity_id].clear()
            until.pop(entity_id, None)

        async def listen():
            async for raw in ws:
                message = json.loads(raw)
                if message.get("type") == "event":
                    self.apply_state_event(message["event"].get("data") or {})
                elif message.get("id") in commands:
                    updates.put_nowait(message)

        for entity_id in plan:
            await proceed(entity_id)
        listener = asyncio.create_task(listen())
        try:
            while until:
                entity_id = min(until, key=until.get)
                try:
                    async with asyncio.timeout_at(until[entity_id]):
                        update = await updates.get()
                except TimeoutError:  # The device may still show the change while others work.
                    if entity_id in answered:
                        await proceed(entity_id)
                    else:
                        give_up(entity_id)
                    continue
                if "success" in update:
                    entity_id, sent = commands[update["id"]]
                    if update["success"] or waiting.keys().isdisjoint(sent):
                        answered.add(entity_id)
                        until[entity_id] = loop.time() + self.REPORT_SECONDS
                    else:
                        for position in sent:
                            waiting.pop(position, None)
                        give_up(entity_id)
                else:
                    entity_id = update["entity_id"]
                    for position, (asked, service, before) in list(waiting.items()):
                        if changes[position][0].id == entity_id and (outcome := self._outcome(
                                update, changes[position][1], asked, service, before)):
                            del waiting[position]
                            results[position] = outcome
                if entity_id in until and not any(
                        changes[position][0].id == entity_id for position in waiting):
                    if not plan[entity_id]:
                        del until[entity_id]
                    elif entity_id in answered:
                        await proceed(entity_id)
            for position, (asked, service, before) in waiting.items():
                entity, desired = changes[position]
                row = self._states.get(entity.id, before)
                results[position] = {"outcome": "sent", "state": row["state"],
                                     **shown_label(row, desired, asked, service)}
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)

    @staticmethod
    def _outcome(row: dict, desired, asked, service: str, before: dict) -> dict | None:
        """What a device's state says of a change: that it is so, as near as the device gets, or
        that a cover is on its way; None while it says nothing, as when that cover still moves the
        other way."""
        if state_matches(row, asked, service):
            return {"outcome": "verified", "state": row["state"]}
        if row["state"] in motions(row, asked, service):
            return {"outcome": "moving", "state": row["state"]}
        if came_near(before, row, asked, service):
            # A lamp shows the nearest color that it has, and nobody has to hear its code.
            shown = {} if setting_of(desired) == "color" else shown_label(
                row, desired, asked, service)
            return {"outcome": "verified", "state": row["state"], **shown}
        return None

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
