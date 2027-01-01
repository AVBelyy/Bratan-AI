"""Keeping promises (promises.py): noticing that their moment has come, and taking their steps.

One task sleeps until the next promise is due. While promises wait for something at home, it also
has a connection to Home Assistant of its own, on which Home Assistant evaluates their conditions
and triggers and reports the devices in them. What it says of a condition is compared with what
was last believed, which is stored: so a change that comes while Bratan or Home Assistant restarts
is still noticed, and one that was noticed before is not acted on again.

Homes are not reliable, so a value is believed only while its devices can be:

* A device that is unavailable says nothing: its last value holds until it is back.
* One whose state is unknown, and a phone that has just left a place, get as long as Home
  Assistant itself gives a phone (consider_home) before they are believed: phones and devices
  lose their connection for a moment and come back. So does a number that has crossed its
  threshold, before the next time it does so counts.

Steps run at most once for each time a promise comes due, one after the other, and go on where a
restart stopped them. A device that does not take its change gets a few more tries. An hour too
late, only words are still said. What could not be done goes to the person's phone.

Logs carry promise ids and outcomes, never what a promise says.
"""

import asyncio
import json
import logging
import time
from collections import deque
from contextlib import suppress
from datetime import UTC, datetime
from math import inf
from uuid import uuid4

from websockets.exceptions import WebSocketException

from . import prompts
from .assistant import HomeTools, change_batch, reply
from .conditions import (
    PLACES,
    Conditions,
    about_absence,
    alternatives,
    changed_at,
    kind,
    limits,
    nodes,
    numeric,
    split,
    truth,
)
from .controls import UNAVAILABLE
from .errors import AppError
from .promises import as_value
from .provider import DebugFrame
from .reminders import MAX_SLEEP, STALE, choose_person
from .speech import speech_text
from .store import SpendingTab, charged_to, insist

LOGGER = logging.getLogger("uvicorn.error").getChild("promises")
HOUR = STALE.total_seconds()  # So long after its moment, a home change is no longer expected.
DAY = 86400
COUNTS = {"total", "total_increasing"}  # Home Assistant's state classes for them.
MAX_ANSWER = 1000  # Characters: a push holds 4 KB.


def leaves_place(entity_id: str, before: str | None, state: str) -> bool:
    """Whether a phone, or the count of a zone's people, says that someone has left a place."""
    domain = entity_id.partition(".")[0]
    if domain == "zone":  # What it was before a connection is not known.
        return before is None or before.isdigit() and state.isdigit() and int(state) < int(before)
    if domain not in PLACES or state in ("home", before):
        return False
    return state == "not_home" or before not in {None, "not_home"} | UNAVAILABLE


class Devices:
    """What devices show, and from when on that is believed."""

    def __init__(self, doubt: float):
        self.doubt = doubt
        self.states = {}  # What each shows, since when, and for how long that is in doubt.

    def show(self, entity_id: str, state: str | None, since: float) -> None:
        before = self.states.get(entity_id, (None,))[0]
        doubt = (inf if state in (None, "unavailable") else
                 self.doubt if state == "unknown" or leaves_place(entity_id, before, state) else 0)
        self.states[entity_id] = state, since, doubt

    def report(self, event: dict) -> None:
        """States as subscribe_entities tells them: all at first, then what changes."""
        for entity_id, new in event.get("a", {}).items():
            self.show(entity_id, new["s"], new["lc"])
        for entity_id, change in event.get("c", {}).items():
            if "s" in (new := change.get("+", {})):
                self.show(entity_id, new["s"], new["lc"])
        for entity_id in event.get("r", ()):
            self.show(entity_id, None, time.time())

    def believed_from(self, entity_ids) -> float:
        """When a value that depends on these devices is believed. One that is unavailable is
        waited for, but if there are others beside it, only for an hour: it may be gone for good."""
        longest = HOUR if len(entity_ids) > 1 else inf
        return max((since + min(doubt, longest) for _, since, doubt in (
            self.states[entity_id] for entity_id in entity_ids)), default=0.0)

    def gone(self, watched_from: float) -> list[str]:
        """Those that have been unavailable for a day."""
        return [entity_id for entity_id, (state, since, _) in self.states.items()
                if state in (None, "unavailable")
                and time.time() - max(since, watched_from) > DAY]


class Part:
    """One condition of a promise, or its trigger, and what Home Assistant says of it."""

    def __init__(self, program: dict, held: bool, home: Conditions):
        self.native = home.native(program)
        self.numeric = kind(program) == "numeric_state"
        handles = home.handles_in(program)
        self.missing = any(handle not in home.entities for handle in handles)
        self.refused = None  # Whether Home Assistant does not take it any more, once it told.
        self.absence = about_absence(program)
        # Whether a device is there at all is believed as it is.
        self.entity_ids = [] if self.absence else [home.entity_id(handle) for handle in handles]
        self.limits = limits(self.native) if len(self.entity_ids) == 1 else None
        self.side = None  # On which side of these limits its number was last.
        self.value = None  # What Home Assistant says now; None while it cannot tell.
        self.flash = False  # It was true for a moment since the last look.
        self.held = held  # The last value that was believed,
        self.new = True  # which is from an earlier connection.

    def passed(self, event: dict) -> bool:
        """Whether its number went from one side of the limits to the other at once, as from 24.8
        to 25.2 if it has to be 25: so it was there, but Home Assistant did not see it."""
        if self.limits is None:
            return False
        [entity_id] = self.entity_ids
        new = (event.get("a", {}).get(entity_id)
               or event.get("c", {}).get(entity_id, {}).get("+", {}))
        attribute = self.native.get("attribute")
        value = new.get("s") if attribute is None else new.get("a", {}).get(attribute)
        if not numeric(value):
            return False
        above, below = self.limits
        before, self.side = self.side, (float(value) >= below) - (float(value) <= above)
        return bool(before) and before == -self.side


class Case:
    """What makes a promise come due when it turns true: its condition, or one of the like parts
    of an "or", such as one window of any."""

    def __init__(self, tree, was: bool, since: float | None):
        self.tree = tree
        self.was = was  # What it was when last looked at,
        self.since = since  # and since when, if it has to last.
        self.over_from = None  # When a number that has crossed back counts as having done so.

    def judge(self, held: list, flashes: list, clock: float, lasting, doubt: float) -> tuple:
        """Whether it has come true by now, and when to look at it again."""
        true, due, again = truth(self.tree, held), False, inf
        if not self.was and (true or truth(self.tree, flashes) and not lasting):
            self.was, self.since, due = True, clock if lasting else None, not lasting
        if true:
            self.over_from = None
        elif self.was:
            self.over_from = self.over_from or clock + doubt
            if self.over_from <= clock:
                self.was, self.since, self.over_from = False, None, None
            else:
                again = self.over_from
        if self.since and self.since + lasting <= clock:
            self.since, due = None, True
        elif self.since:
            again = min(again, self.since + lasting)
        return due, again


class Watch:
    """A promise that waits for the home."""

    def __init__(self, promise: dict, home: Conditions, doubt: float):
        self.id, plan = promise["id"], json.loads(promise["plan"])
        self.lasting, self.trigger, self.look_at = plan["lasting"], plan.get("trigger"), inf
        self.created = datetime.fromisoformat(promise["created"]).timestamp()
        # Nobody was looking for long: what is first told now may be old news. Not later, though: a
        # television may be away until it is turned on. What has to last counts from now anyway.
        missed = datetime.now(UTC) - datetime.fromisoformat(promise["seen"]) > STALE
        self.stale_until = time.time() + HOUR if missed and not self.lasting else 0.0
        self.saved, self.cases = promise["value"], []
        if self.trigger:
            programs, held = [self.trigger], [False]
        else:
            tree, programs = split(plan["condition"])
            value = json.loads(promise["value"])
            held = value["held"]
            self.cases = [Case(part, was, since and (
                time.time() if missed else datetime.fromisoformat(since).timestamp()))
                for part, was, since in zip(alternatives(tree, programs), value["was"],
                                            value["since"], strict=True)]
        self.parts = [Part(*part, home) for part in zip(programs, held, strict=True)]
        # Not one crossing after another, unless it has to last anyway.
        self.doubt = doubt if not self.lasting and any(part.numeric for part in self.parts) else 0
        self.names = {entity.id: entity.name for handle in home.handles_in(programs)
                      if (entity := home.entities.get(handle))}
        self.devices = Devices(doubt)
        for entity_id in self.names:  # Until Home Assistant reports them.
            self.devices.show(entity_id, None, inf)

    def believed_from(self, part: Part) -> float:
        return inf if part.missing else self.devices.believed_from(part.entity_ids)

    def changes(self) -> dict:
        """What a restart must not forget, if it is not what was saved last."""
        before, self.saved = self.saved, as_value(
            [part.held for part in self.parts], [case.was for case in self.cases],
            [case.since and datetime.fromtimestamp(case.since, UTC).isoformat()
             for case in self.cases])
        return {} if self.saved == before else {"value": self.saved}


class Connection:
    """A connection to Home Assistant with what is watched on it, which ends with it."""

    def __init__(self, ws, number: int):
        self.ws, self.number = ws, number
        self.watches = {}  # By the promise's id.
        self.topics = {}  # The watch of each subscription, and its part or None for its devices.

    async def send(self, command: str, topic: tuple | None = None, **fields) -> None:
        self.number += 1
        if topic is not None:
            self.topics[self.number] = topic
        await self.ws.send(json.dumps({"id": self.number, "type": command, **fields}))

    async def subscribe(self, watch: Watch) -> None:
        self.watches[watch.id] = watch
        if watch.trigger is None and watch.names:
            await self.send("subscribe_entities", (watch, None), entity_ids=list(watch.names))
        for part in watch.parts:
            if part.missing:
                continue
            if watch.trigger is None:
                await self.send("subscribe_condition", (watch, part), condition=part.native)
            else:
                await self.send("subscribe_trigger", (watch, part), trigger=part.native)

    async def drop(self, watch: Watch) -> None:
        del self.watches[watch.id]
        for number in [n for n, (other, _) in self.topics.items() if other is watch]:
            del self.topics[number]
            await self.send("unsubscribe_events", subscription=number)


class PromiseKeeper:
    """Waits for the moments of promises, and takes their steps, each promise in its own task."""

    SETTLE = 0.2  # Home Assistant tells a value, then the state it comes from, then the next one.
    DOUBT = 180  # Home Assistant's consider_home, unless told otherwise.
    RECONNECT = 5
    RETRY_SECONDS = 30
    TRIES = 6
    ASK_TRIES = 3
    ANSWER_SECONDS = 60
    # So many times within these seconds are too many, and a promise rests for an hour: two that
    # undo each other, or one whose requests would use up the day's budget. Hourly is all right.
    OFTEN, OFTEN_ASK = (20, 300), (24, 22 * HOUR)

    def __init__(self, app):
        self.app, self.promises = app, app.promises
        self.inbox = asyncio.Queue()  # A connection and its message, None when it has opened.
        self.connection, self.listener = None, None
        self.due = 0.0  # When to read the promises again.
        self.checked = 0.0
        self.tasks = {}  # The promises whose steps are being taken.
        self.times = {}  # When each promise came due lately.
        self.broken = {}  # Since when Home Assistant does not take a promise's condition.

    def poke(self):
        self.due = 0.0
        self.inbox.put_nowait((None, None))

    async def run(self):
        resumed = False
        while True:
            try:
                if not resumed:
                    for promise in self.promises.interrupted():
                        self.take_steps(promise, datetime.fromisoformat(promise["last"]))
                    resumed = True
                with suppress(TimeoutError):
                    async with asyncio.timeout(await self.look()):
                        self.hear(*await self.inbox.get())
                while not self.inbox.empty():
                    self.hear(*self.inbox.get_nowait())
            except Exception as error:
                # Whatever it is, promises must not be forgotten for it.
                if isinstance(error, (AppError, OSError, WebSocketException)):
                    LOGGER.warning("promises unavailable error=%s", type(error).__name__)
                else:
                    LOGGER.exception("promises could not be looked at")
                self.due = 0.0
                await asyncio.sleep(self.RECONNECT)

    async def close(self):
        tasks = [*self.tasks.values(), *([self.listener] if self.listener else ())]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    # Waiting.

    async def look(self) -> float:
        """Act on whatever is due by now. Returns for how many seconds nothing more is."""
        now = datetime.now(UTC)
        clock = now.timestamp()
        # Before follow() tries again what Home Assistant did not take.
        if (watches := self.watches()) and clock >= self.checked + MAX_SLEEP:
            self.checked = clock
            self.check(watches, now)
        if clock >= self.due:
            for promise in self.promises.due(now):
                self.come_due(promise["id"], datetime.fromisoformat(promise["due"]))
            self.promises.expire(now)
            following = self.promises.next_moment()
            self.due = clock + min(MAX_SLEEP, max(1, following.timestamp() - clock)
                                   if following else inf)
            await self.follow()
        for watch in (watches := self.watches()):
            if watch.look_at <= clock:
                self.judge(watch, now)
        return max(0.0, min([self.due, *(watch.look_at for watch in watches)]) - time.time())

    def watches(self) -> list[Watch]:
        return list(self.connection.watches.values()) if self.connection else []

    async def follow(self) -> None:
        """Have Home Assistant report what the promises of now wait for, and nothing else."""
        promises = {promise["id"]: promise for promise in self.promises.watching()}
        if promises and self.listener is None:
            self.listener = asyncio.create_task(self.listen())
        elif not promises and self.listener is not None:
            self.listener.cancel()
            self.listener = self.connection = None
        if (connection := self.connection) is None:
            return
        for watch in list(connection.watches.values()):
            if watch.id not in promises or watch.id in self.broken:
                await connection.drop(watch)
        if fresh := sorted(promises.keys() - connection.watches.keys()):
            watches = await self.prepared(promises, fresh)
            if any(part.missing for watch in watches if watch.id not in self.broken
                   for part in watch.parts):
                # The catalog learns a moment late of what comes up as Home Assistant starts.
                await self.app.home.refresh(force=True)
                watches = await self.prepared(promises, fresh)
            for watch in watches:
                await connection.subscribe(watch)

    async def prepared(self, promises: dict, identifiers: list[str]) -> list[Watch]:
        home = Conditions(self.app.home, await self.app.home.catalog())
        return [Watch(promises[identifier], home, self.DOUBT) for identifier in identifiers]

    async def listen(self) -> None:
        """The connection to Home Assistant, opened again whenever it ends."""
        home = self.app.home
        while True:
            try:
                async with home.socket(timeout=None) as ws:
                    number = 1  # What it says while it starts is not yet how things are.
                    while (await home.call(ws, number, "get_config"))["state"] != "RUNNING":
                        await asyncio.sleep(self.RECONNECT)
                        number += 1
                    connection = Connection(ws, number)
                    self.inbox.put_nowait((connection, None))
                    async for raw in ws:
                        self.inbox.put_nowait((connection, json.loads(raw)))
            except AppError:
                pass
            except Exception:  # It must be opened again whatever ended it.
                LOGGER.exception("promises lost their connection")
            self.connection = None
            await asyncio.sleep(self.RECONNECT)

    def hear(self, connection: Connection | None, message: dict | None) -> None:
        if message is None:
            if connection is not None:
                self.connection, self.due = connection, 0.0
            return
        watch, part = connection.topics.get(message.get("id"), (None, None))
        if watch is None:
            return
        if message["type"] == "result":
            if part is not None:
                part.refused = not message["success"]
                if part.refused:
                    LOGGER.info("promise id=%s refused code=%s", watch.id,
                                message["error"].get("code"))
            return
        if watch.trigger is not None:
            if part.absence or not self.no_event(watch.trigger, message["event"]):
                self.come_due(watch.id, datetime.now(UTC))
            return
        if part is None:
            watch.devices.report(message["event"])
            for item in watch.parts:  # What was true for a moment may come from an absence.
                item.flash |= item.passed(message["event"])
                item.flash &= watch.believed_from(item) <= time.time()
        else:
            part.value = message["event"].get("result")
            part.flash |= part.value is True
        watch.look_at = min(watch.look_at, time.time() + self.SETTLE)

    @staticmethod
    def no_event(trigger: dict, message: dict) -> bool:
        """Whether a trigger tells only that a device went away or came back, or that a count,
        such as that of a day, began again."""
        told = (message.get("variables") or {}).get("trigger") or {}
        # Not every trigger tells of states; an entity that is not there has none.
        before, now = ((told[key] or {"state": "unavailable"}) if key in told else {}
                       for key in ("from_state", "to_state"))
        # A button is unknown until its first press.
        button = str(told.get("entity_id")).startswith("event.")
        if now.get("state") in UNAVAILABLE or before.get("state") in (
                {"unavailable"} if button else UNAVAILABLE):
            return True
        return (not trigger.get("to") and now.get("state") in ("0", "0.0")
                and now["attributes"].get("state_class") in COUNTS)

    def judge(self, watch: Watch, now: datetime) -> None:
        """Compare what a condition is with what it was, as far as its devices are believed."""
        clock, flashes, live = now.timestamp(), [], False
        watch.look_at = inf
        for part in watch.parts:
            if part.value is None or (believed := watch.believed_from(part)) > clock:
                if part.value is not None:
                    watch.look_at = min(watch.look_at, believed)
                part.flash = False
            else:
                live = live or not part.new and (part.flash or part.value != part.held)
                part.held, part.new = part.value, False
            flashes.append(part.flash or part.held)
            part.flash = False
        held, due = [part.held for part in watch.parts], False
        for case in watch.cases:
            true, again = case.judge(held, flashes, clock, watch.lasting, watch.doubt)
            due, watch.look_at = due or true, min(watch.look_at, again)
        changes = watch.changes()
        if due:
            self.come_due(watch.id, now, late=clock < watch.stale_until and not live, **changes)
        elif changes:
            self.promises.save(watch.id, **changes)

    def check(self, watches: list[Watch], now: datetime) -> None:
        """Every few minutes: note that nothing was missed so far, and tell of promises that
        cannot be kept, as nobody would notice."""
        self.promises.seen([watch.id for watch in watches], now)
        for watch in watches:
            if any(part.missing or part.refused for part in watch.parts):
                # Something may still be starting: follow() tries again.
                if now.timestamp() - self.broken.setdefault(watch.id, now.timestamp()) > HOUR:
                    self.trouble(watch.id, "refused")
                continue
            if all(part.refused is False for part in watch.parts):
                self.broken.pop(watch.id, None)
            if gone := watch.devices.gone(watch.created):
                self.trouble(watch.id, "unavailable", {key: watch.names[key] for key in gone})

    def trouble(self, identifier: str, reason: str, devices=None) -> None:
        """Tell that a promise may not be kept, once for each reason, and because of which
        devices, by their IDs."""
        promise = self.promises.get(identifier)
        if promise is None or reason in promise["warned"]:
            return
        LOGGER.warning("promise id=%s trouble=%s", identifier, reason)
        problem = {"step": "condition", "reason": reason, "devices": list((devices or {}).values())}
        if self.promises.save(
                identifier, warned=f"{promise['warned']} {reason}",
                outcome=json.dumps({"problems": [problem]}, ensure_ascii=False)):
            key = f"{identifier} {reason}"
            self.tasks[key] = task = asyncio.create_task(
                self.warn(promise, problem, devices or {}))
            task.add_done_callback(lambda _: self.tasks.pop(key))

    async def warn(self, promise: dict, problem: dict, devices: dict) -> None:
        """Send it, unless all these devices are often away: that is no news to their owner."""
        with suppress(AppError):
            home = Conditions(self.app.home, await self.app.home.catalog())
            often = [await home.often_away(entity) for entity in home.entities.values()
                     if entity.id in devices]
            if devices and sum(often) == len(devices):
                return
        await self.report(promise, [problem], datetime.now(UTC))

    # Keeping.

    def come_due(self, identifier: str, moment: datetime, *, late=False, **changes) -> None:
        """Take a promise's steps, unless it is still at the last ones or comes due too often."""
        clock, promise = time.time(), self.promises.get(identifier)
        asks = promise and any(node.get("tool") == "ask"
                               for node in nodes(json.loads(promise["plan"])))
        most, seconds = self.OFTEN_ASK if asks else self.OFTEN
        times = self.times.setdefault(identifier, deque(maxlen=most))
        often = (len(times) == most and times[-1] - times[0] < seconds
                 and clock - times[-1] < HOUR)
        if not often and promise and self.promises.save(
                identifier, among=("waiting",), status="running", step=0,
                last=moment.isoformat(), **changes):
            times.append(clock)
            self.take_steps(promise, moment, late=late)
            return
        if changes:
            self.promises.save(identifier, **changes)
        if often:
            self.trouble(identifier, "too_often")

    def take_steps(self, promise: dict, moment: datetime, *, late=False) -> None:
        def done(_):
            del self.tasks[promise["id"]]
            self.poke()

        self.tasks[promise["id"]] = task = asyncio.create_task(self.keep(promise, moment, late))
        task.add_done_callback(done)

    async def keep(self, promise: dict, moment: datetime, late: bool) -> None:
        identifier, plan = promise["id"], json.loads(promise["plan"])
        problems, skipped = [], False
        try:
            await self.home_is_there()
            late = late or datetime.now(UTC) - moment > STALE
            if plan["only_if"] and not promise["step"] and not late:
                holds, unclear = await self.holds(promise, plan["only_if"])
                skipped = holds is False
                if holds is None:
                    problems.append({"step": "only_if", "reason": "unknown", "devices": unclear})
            steps = [] if skipped or problems else plan["do"][promise["step"]:]
            for number, step in enumerate(steps, promise["step"]):
                if not self.promises.save(identifier, among=("running",), step=number):
                    return  # It was cancelled meanwhile.
                if late and step["tool"] != "tell":
                    found = [{"reason": "too_late"}]
                else:
                    found = await getattr(self, step["tool"])(step["arguments"], promise, moment)
                problems += [{"step": step["tool"], **problem} for problem in found]
        except Exception as error:
            # A defect must not leave the promise marked as being kept.
            LOGGER.exception("promise id=%s failed", identifier)
            problems.append({"step": "promise", "reason": "error_" + type(error).__name__})
        if await insist(self.finish, promise, plan, problems, skipped,
                        pause=self.RETRY_SECONDS) and problems:
            await self.report(promise, problems, moment)
        LOGGER.info("promise id=%s kind=%s skipped=%s problems=%d late_s=%d", identifier,
                    promise["kind"], skipped, len(problems),
                    max(0, (datetime.now(UTC) - moment).total_seconds()))

    def finish(self, promise: dict, plan: dict, problems: list, skipped: bool) -> bool:
        """Wait for the next time, if there is one. Returns whether it was not cancelled."""
        due = self.promises.following(plan, datetime.now(UTC))
        if due and promise["until"] and due > promise["until"]:
            due = None
        # A condition that came true at a moment that does not count may do so again.
        again = due or promise["kind"] != "time" and (promise["repeats"] or skipped)
        outcome = {"skipped": True} if skipped else {"problems": problems} if problems else {}
        return self.promises.save(
            promise["id"], among=("running",), step=0, due=due,
            outcome=json.dumps(outcome, ensure_ascii=False),
            status="waiting" if again else "failed" if problems else "done",
            fired=promise["fired"] + (not skipped))

    async def home_is_there(self) -> None:
        """Wait while Home Assistant restarts, or for as long as it is away."""
        while True:
            with suppress(AppError):
                await self.app.home.refresh(force=not self.app.home.watching)
                return
            await asyncio.sleep(self.RETRY_SECONDS)

    async def attempts(self, promise: dict, count: int):
        """Tries of a step, by their number, with a pause between them. They end if the promise is
        cancelled."""
        for attempt in range(count):
            if attempt:
                await asyncio.sleep(self.RETRY_SECONDS)
                if self.promises.get(promise["id"])["status"] != "running":
                    return
            yield attempt

    async def holds(self, promise: dict, condition: dict) -> tuple[bool | None, list[str]]:
        """Whether a condition holds now. If that stays unclear, None and the devices that do not
        tell."""
        unclear = []
        async for _ in self.attempts(promise, self.TRIES + 1):
            with suppress(AppError):
                home = Conditions(self.app.home, await self.app.home.catalog())
                tree, programs = split(condition)
                known = [[home.entities[handle] for handle in home.handles_in(program)
                          if handle in home.entities] for program in programs]
                values = await home.as_told(programs, [
                    value if about_absence(program) or self.believed(devices) else None
                    for program, devices, value in zip(
                        programs, known, await home.values(programs), strict=True)],
                    since=time.time() - HOUR)
                if (result := truth(tree, values)) is not None:
                    return result, []
                unclear = [device.name for devices, value in zip(known, values, strict=True)
                           if value is None for device in devices]
        return None, unclear

    def believed(self, entities: list) -> bool:
        """Whether what these devices show now is believed by now."""
        devices = Devices(self.DOUBT)
        for entity in entities:
            devices.show(entity.id, entity.state, changed_at(entity))
        return devices.believed_from(devices.states) <= time.time()

    def tools(self, promise: dict, **options) -> HomeTools:
        """The agent's tools for the one who made the promise. When it answers a request then, it
        has only those that change nothing: what is changed was checked when it was promised."""
        app, origin, plan = self.app, promise["origin"], json.loads(promise["plan"])
        return HomeTools(app.home, app.store, promise["owner"], allow_memory=False,
                         speaker_entity=None if origin == "chat" else origin, unattended=True,
                         history_worker=app.history_worker, knowledge=app.knowledge,
                         promises=self.promises, language=plan.get("language"),
                         looks=plan.get("looks", {}), **options)

    async def control_home(self, arguments: dict, promise: dict, moment: datetime) -> list[dict]:
        """Change the devices that there are now, and try those that did not take it a few more
        times. Returns what was not done."""
        app, plan, done, problems = self.app, json.loads(promise["plan"]), set(), []
        async for attempt in self.attempts(promise, self.TRIES):
            tools = self.tools(promise)
            if not tools.enabled("control_home"):
                return [{"reason": "turned_off"}]
            try:
                batch, left = await tools.promised_changes(arguments["changes"], plan)
                batch = [change for change in batch if change[0].identity not in done]
                reports = await change_batch(app.home, app.store, batch) if batch else []
                # A device that took its command twice and shows nothing may have nothing to show.
                taken = {"already_set", "verified", "moving"} | ({"sent"} if attempt else set())
                home = Conditions(app.home, await tools.catalog())
                failed = {entity.identity: line["name"] for (entity, desired), line in zip(
                    batch, reports, strict=True) if line["outcome"] not in taken
                    and not await home.is_already(entity, desired)}
            except AppError as error:
                problems = [{"reason": str(error)}]
                continue
            done |= {entity.identity for entity, _ in batch} - failed.keys()
            if failed:
                left["not_done"] = list(dict.fromkeys(failed.values()))
            problems = [{"reason": reason, "devices": names} for reason, names in left.items()]
            if left.keys() <= {"not_allowed"}:  # Another try would not change that.
                break
        return problems

    async def tell(self, arguments: dict, promise: dict, moment: datetime) -> list[dict]:
        self.say(arguments["text"], arguments["to"], promise, moment)
        return []

    def say(self, text: str, to: dict, promise: dict, moment: datetime) -> None:
        """Reminders bring it, on a speaker or a phone, and it can be put off as one."""
        self.promises.reminders.add(text, moment, to, owner=promise["owner"],
                                    origin=promise["origin"], thread_id=promise["thread_id"])

    async def create_promise(self, arguments, promise: dict, moment: datetime) -> list[dict]:
        problems = []
        async for _ in self.attempts(promise, self.TRIES):
            try:
                async with charged_to(self.tab(promise)):
                    result = await self.promises.create(arguments, self.tools(promise))
                return [] if result["status"] == "scheduled" else [{"reason": result["status"]}]
            except AppError as error:
                problems = [{"reason": str(error)}]
        return problems

    @staticmethod
    def tab(promise: dict, turn_id: int | None = None) -> SpendingTab | None:
        """The conversation that a promise was made in pays for it."""
        return SpendingTab(promise["thread_id"], turn_id) if promise["thread_id"] else None

    async def ask(self, arguments: dict, promise: dict, moment: datetime) -> list[dict]:
        """Answer a request as if it had come now, and deliver the answer."""
        async for _ in self.attempts(promise, self.ASK_TRIES):
            tools = self.tools(promise, request_text=arguments["request"],
                               read_aloud=bool(arguments["to"]["speaker"]))
            try:
                answer = speech_text(await self.answer(tools, promise, arguments)).strip()
            except (AppError, TimeoutError) as error:
                LOGGER.info("promise id=%s answer failed error=%s", promise["id"],
                            type(error).__name__)
                continue
            if answer and prompts.NO_MESSAGE not in answer:
                self.say(answer[:MAX_ANSWER], {**arguments["to"], "spoken": answer}, promise,
                         moment)
            return []
        return [{"reason": "no_answer"}]

    async def answer(self, tools: HomeTools, promise: dict, arguments: dict) -> str:
        """The agent's answer, as a turn of the conversation that the promise was made in."""
        request, to = arguments["request"], arguments["to"]
        journal, thread_id, turn_id = self.app.journal, promise["thread_id"], None
        note = prompts.PROMISED + (prompts.PROMISED_SPEECH if to["speaker"]
                                   else prompts.PROMISED_PUSH)
        answer, complete = "", False
        async with self.app.text_slots, asyncio.timeout(self.ANSWER_SECONDS):
            if thread_id:
                with suppress(AppError):  # The conversation may be deleted, or busy.
                    turn_id, _ = journal.start(thread_id, promise["owner"], "promise", request,
                                               uuid4().hex)
            try:
                async with charged_to(self.tab(promise, turn_id)):
                    await tools.look(arguments.get("cameras", ()))
                    async for event, value in reply(self.app.provider, tools, [
                            {"role": "user", "content": request},
                            {"role": "developer", "content": note}], debug=turn_id is not None):
                        if event == "delta":
                            answer += value
                        else:
                            journal.append_trace(turn_id, value)
                complete = True
            except AppError as error:
                if turn_id is not None:
                    journal.append_trace(turn_id, DebugFrame(
                        "Request error", {"error": str(error)}).view())
                raise
            finally:
                if turn_id is not None:
                    journal.finish(turn_id, answer, completed=complete,
                                   observations=tools.observations)
        return answer

    async def report(self, promise: dict, problems: list[dict], moment: datetime) -> None:
        """Tell the one who made a promise what was not done, or everyone at home if that is not
        known: in their language only, the promise's own sentence and the devices' names."""
        try:
            people = await self.app.home.people()
        except AppError:
            return  # What came of it stays in the list of promises.
        person, _ = choose_person(None, promise["owner"], people)
        names = dict.fromkeys(name for problem in problems for name in problem.get("devices", ()))
        text = f"⚠️ {promise['summary']}" + (f" ({', '.join(names)})" if names else "")
        for reader in [person] if person else people:
            if reader["phones"]:
                self.say(text, {"person": reader["entity_id"], "person_name": reader["name"],
                                "speaker": None, "room": None, "urgency": "normal",
                                "icon": "mdi:alert-outline", "spoken": None}, promise, moment)
