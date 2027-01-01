"""Reminders: when they are due, whom and where they reach, and how each channel delivers them."""

import asyncio
import json
import logging
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from struct import pack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
from zoneinfo import ZoneInfo

import pytest
from bratan_ai.assistant import HomeTools, reply
from bratan_ai.errors import AppError
from bratan_ai.home import HomeAssistant, HomeBase
from bratan_ai.journal import HOUSEHOLD
from bratan_ai.options import Options
from bratan_ai.provider import ModelResult
from bratan_ai.reminders import (
    REMINDER_TOOLS,
    Courier,
    Reminders,
    chime,
    day_of,
    from_now,
    push_content,
    resolve_due,
    spoken_phrase,
)
from bratan_ai.store import Store
from bratan_ai.toolkit import names
from bratan_ai.tools import tool_definitions
from bratan_ai.voice import VoiceConversation
from bratan_ai.voice_session import MIC_BLOCK
from bratan_ai.web import create_app
from test_app import HTTP
from test_voice import spoken_turn
from websockets.exceptions import ConnectionClosed

ZONE = "Europe/Berlin"
KITCHEN = {"entity_id": "assist_satellite.kitchen_speaker", "name": "Kitchen speaker",
           "room": "Kitchen"}
STUDY = {"entity_id": "assist_satellite.study_speaker", "name": "Study speaker", "room": "Study"}
ALIASES = {KITCHEN["entity_id"]: ["Kitchen"], STUDY["entity_id"]: ["Study", "Кабинет"]}
PHONE = {"name": "Alex phone", "service": "mobile_app_alex_phone", "entity": "notify.alex_phone"}
SETTINGS = {"reminder_morning": "09:00", "reminder_afternoon": "13:00",
            "reminder_evening": "19:00", "reminder_night": "22:00"}
VOICE = pack("<h", 1000) * (MIC_BLOCK // 2)
QUIET = bytes(MIC_BLOCK)


def when(date=None, time=None, part_of_day=None, delay=None, delay_unit=None):
    return {"date": date, "time": time, "part_of_day": part_of_day, "delay": delay,
            "delay_unit": delay_unit}


def after(amount, unit="minutes"):
    return when(delay=amount, delay_unit=unit)


def person(entity_id, name, user_id=None, phones=(PHONE,)):
    return {"entity_id": entity_id, "name": name, "user_id": user_id, "state": "home",
            "phones": list(phones)}


ALEX = person("person.alex", "Alex", "user-alex")


class FakeHome(HomeBase):
    """The parts of Home Assistant that reminders use."""

    def __init__(self, people=(ALEX,), speakers=(KITCHEN, STUDY)):
        self.people_list = list(people)
        self.speakers = list(speakers)
        self.states = {KITCHEN["entity_id"]: "idle", STUDY["entity_id"]: "idle",
                       "person.alex": "home"}
        self.services = {("bratan_voice", "announce")}
        self.calls = []
        self.failing = set()
        self.on_announce = None

    def clock_context(self):
        return {"now": datetime.now(ZoneInfo(ZONE)).isoformat(), "timezone": ZONE}

    async def catalog(self):
        return []

    async def people(self):
        return [dict(item) for item in self.people_list]

    async def voice_speakers(self):
        return [dict(item) for item in self.speakers]

    def room_names(self, entity_id):
        return ALIASES.get(entity_id, [])

    def speaker_room(self, entity_id):
        return (ALIASES.get(entity_id) or [None])[0]

    def entity_state(self, entity_id):
        return self.states.get(entity_id)

    def service_available(self, domain, service):
        return (domain, service) in self.services

    async def call_service(self, domain, service, data=None, *, target=None):
        self.calls.append((domain, service, data, target))
        if (domain, service) in self.failing:
            raise AppError("Home Assistant declined a request.", 503)
        if (domain, service) == ("bratan_voice", "announce") and self.on_announce:
            self.on_announce(data)


class Speakers:
    """Paired speakers, as the satellite listener reports them."""

    def __init__(self, *entities, enabled=True):
        self.enabled = enabled
        self.rows = [{"id": f"pairing-{index}", "label": entity, "speaker_entity": entity}
                     for index, entity in enumerate(entities)]
        self.announcements = {}

    def paired(self):
        return self.rows


def book(tmp_path, home=None, speakers=None):
    store = Store(tmp_path)
    home = home or FakeHome()
    speakers = speakers or Speakers(KITCHEN["entity_id"], STUDY["entity_id"])
    return Reminders(store, home, speakers), store, home


def make_due(store, identifier, minutes_ago=0):
    due = datetime.now(UTC) - timedelta(minutes=minutes_ago)
    with store.connect() as db:
        db.execute("UPDATE reminder SET due=? WHERE id=?",
                   (due.isoformat(timespec="seconds"), identifier))


def row(store, identifier):
    with store.connect() as db:
        return dict(db.execute("SELECT * FROM reminder WHERE id=?", (identifier,)).fetchone())


async def created_id(reminders, **changes):
    result = await reminders.create(create_arguments(**changes), user="user-alex")
    return result["reminder"]["id"]


def create_arguments(text="buy milk", **changes):
    return {"text": text, "when": after(30), "person": None, "delivery": "push",
            "room": None, "urgency": "normal", "icon": None, "spoken": None, **changes}


def test_when_names_the_next_matching_local_moment():
    zone = ZoneInfo(ZONE)
    now = datetime(2026, 12, 13, 23, 30, tzinfo=zone)  # a Sunday night
    assert resolve_due(when(part_of_day="evening"), now, SETTINGS) == datetime(
        2026, 12, 14, 19, 0, tzinfo=zone)
    assert resolve_due(when(date="2026-12-18"), now, SETTINGS) == datetime(
        2026, 12, 18, 9, 0, tzinfo=zone)
    assert resolve_due(when(time="07:15"), now, SETTINGS) == datetime(
        2026, 12, 14, 7, 15, tzinfo=zone)
    assert resolve_due(when(date="2026-12-14", time="18:30", part_of_day="evening"), now,
                       SETTINGS) == datetime(2026, 12, 14, 18, 30, tzinfo=zone)
    assert resolve_due(after(45), now, SETTINGS) == datetime(2026, 12, 14, 0, 15, tzinfo=zone)
    # A delay keeps the unit it was said in: '30 секунд' is not 30 minutes.
    assert resolve_due(after(30, "seconds"), now, SETTINGS) == now + timedelta(seconds=30)
    assert resolve_due(after(0.5), now, SETTINGS) == now + timedelta(seconds=30)
    assert resolve_due(after(1.5, "hours"), now, SETTINGS) == now + timedelta(minutes=90)
    # Hours count real time across the change to summer time; days keep the clock time.
    spring = datetime(2026, 3, 29, 1, 30, tzinfo=zone)
    assert resolve_due(after(1, "hours"), spring, SETTINGS).isoformat() == (
        "2026-03-29T03:30:00+02:00")
    saturday = datetime(2026, 3, 28, 16, 45, tzinfo=zone)
    assert resolve_due(after(1, "days"), saturday, SETTINGS).isoformat() == (
        "2026-03-29T16:45:00+02:00")
    assert resolve_due(after(2, "weeks"), now, SETTINGS) == datetime(
        2026, 12, 27, 23, 30, tzinfo=zone)
    for invalid in (when(), when(date="2026-12-13", time="20:00"), when(time="7pm"),
                    when(date="13.12.2026", time="20:00"),
                    {**after(5), "time": "20:00"}, when(date="2028-01-01"),
                    after(0), after(0.5, "seconds"), after(9000, "hours"), after(53, "weeks"),
                    after(1e300, "hours"), after(2, "months"), after(True),
                    after(float("nan")), after("30"), when(delay=30),
                    when(delay_unit="minutes"), when(part_of_day="dawn"), None):
        with pytest.raises(AppError):
            resolve_due(invalid, now, SETTINGS)


@pytest.mark.parametrize(("date", "time", "due"), [
    ("2026-12-13", "00:00", "2026-12-14T00:00"), ("2026-12-13", "04:59", "2026-12-14T04:59"),
    ("2026-12-14", "00:00", "2026-12-14T00:00"), ("2026-12-13", "23:00", "2026-12-13T23:00"),
    ("2026-12-13", "05:00", None), ("2026-12-12", "00:30", None),
])
def test_midnight_today_is_the_coming_one(date, time, due):
    now = datetime(2026, 12, 13, 18, 5, tzinfo=ZoneInfo(ZONE))
    if due is None:
        with pytest.raises(AppError, match="That moment has passed"):
            resolve_due(when(date=date, time=time), now, SETTINGS)
    else:
        assert f"{resolve_due(when(date=date, time=time), now, SETTINGS):%Y-%m-%dT%H:%M}" == due


def test_a_confirmation_can_say_how_far_ahead_a_reminder_is():
    now = datetime(2026, 12, 13, 16, 35, 48, tzinfo=ZoneInfo(ZONE))
    expected = {timedelta(seconds=30): "30 s", timedelta(seconds=119): "119 s",
                timedelta(minutes=30): "30 min", timedelta(minutes=90): "90 min",
                timedelta(hours=2): "2 h", timedelta(hours=26, minutes=25): "26 h 25 min",
                timedelta(days=3): "3 d", timedelta(days=3, hours=2): "3 d 2 h",
                timedelta(seconds=-5): "0 s"}
    for ahead, text in expected.items():
        assert from_now(now + ahead, now) == text


@pytest.mark.parametrize("evening", ["2026-10-24T23:00", "2027-03-27T23:00"])
@pytest.mark.parametrize(("delay", "said"), [(after(8, "hours"), "8 h"), (after(3, "days"), "3 d")])
def test_a_change_of_the_clocks_leaves_a_delay_as_long_as_it_is(evening, delay, said):
    now = datetime.fromisoformat(evening).replace(tzinfo=ZoneInfo(ZONE))
    assert from_now(resolve_due(delay, now, SETTINGS), now) == said


@pytest.mark.parametrize(("due", "day"), [
    ("2026-12-28T23:59", "Monday"), ("2026-12-29T00:00", "yesterday, Tuesday"),
    ("2026-12-30T19:30", "today, Wednesday"), ("2026-12-31T19:30", "tomorrow, Thursday"),
    ("2027-01-01T00:00", "Friday")])
def test_a_day_that_is_near_is_named_as_people_name_it(due, day):
    evening = datetime(2026, 12, 30, 19, 22, tzinfo=ZoneInfo(ZONE))
    assert day_of(datetime.fromisoformat(due).replace(tzinfo=evening.tzinfo), evening) == day


def test_people_reach_companion_phones_through_their_device_trackers():
    async def scenario():
        home = HomeAssistant("fixture")
        home.refresh = AsyncMock()
        home._services = {"notify": {"mobile_app_alex_phone": {}, "mobile_app_kims_phone": {},
                                     "send_message": {}}}
        home._states = {
            "person.alex": {"state": "home", "attributes": {
                "friendly_name": "Alex", "user_id": "user-alex",
                "device_trackers": ["device_tracker.alex_phone", "device_tracker.alex_gps"]}},
            "person.sam": {"state": "not_home", "attributes": {
                "friendly_name": "Sam", "device_trackers": ["device_tracker.sams_tablet"]}},
            "person.kim": {"state": "home", "attributes": {
                "friendly_name": "Kim", "device_trackers": ["device_tracker.kim_watch"]}},
            "person.lee": {"state": "unknown", "attributes": {"friendly_name": "Lee"}},
            "sensor.example": {"state": "1", "attributes": {}},
        }
        home._registry = {
            "device_tracker.alex_phone": {"platform": "mobile_app", "device_id": "phone"},
            "notify.alex_phone": {"platform": "mobile_app", "device_id": "phone"},
            "device_tracker.alex_gps": {"platform": "gpslogger", "device_id": "gps"},
            "device_tracker.sams_tablet": {"platform": "mobile_app", "device_id": "tablet"},
            "notify.sams_tablet": {"platform": "mobile_app", "device_id": "tablet"},
            "device_tracker.kim_watch": {"platform": "mobile_app", "device_id": "kim"},
        }
        home._devices = {"phone": {"name": "Alex phone"}, "gps": {"name": "GPS"},
                         "tablet": {"name": "Sam’s Tablet", "name_by_user": "Tablet"},
                         "kim": {"name": "Kim's Phone"}}
        people = {item["name"]: item for item in await home.people()}
        assert list(people) == ["Alex", "Kim", "Lee", "Sam"]
        assert people["Alex"]["user_id"] == "user-alex"
        assert people["Alex"]["phones"] == [{"name": "Alex phone",
                                             "service": "mobile_app_alex_phone",
                                             "entity": "notify.alex_phone"}]
        # Without the Companion app service, the device's notify entity still takes a message.
        assert people["Sam"]["phones"] == [{"name": "Tablet", "service": None,
                                            "entity": "notify.sams_tablet"}]
        # The service name can also come from the device's own name.
        assert people["Kim"]["phones"] == [{"name": "Kim's Phone",
                                            "service": "mobile_app_kims_phone", "entity": None}]
        assert people["Lee"]["phones"] == []
        home._config = {"time_zone": ZONE}
        clock = home.clock_context()
        assert clock["weekday"] == datetime.fromisoformat(clock["now"]).strftime("%A")

    asyncio.run(scenario())


def test_a_reminder_goes_to_the_requester_and_a_speaker_only_when_asked(tmp_path):
    async def scenario():
        reminders, store, home = book(tmp_path)
        result = await reminders.create(create_arguments("  buy   milk "), user="user-alex")
        assert result["status"] == "scheduled"
        assert result["delivery"] == {"push_to": ["Alex phone"]}
        assert result["from_now"] == "30 min"
        soon = await reminders.create(create_arguments(when=after(30, "seconds")),
                                      user="user-alex")
        assert soon["from_now"] == "30 s"
        due = datetime.fromisoformat(row(store, soon["reminder"]["id"])["due"])
        assert timedelta(seconds=28) <= due - datetime.now(UTC) <= timedelta(seconds=30)
        assert soon["reminder"]["day"].endswith(f"{due.astimezone(ZoneInfo(ZONE)):%A}")
        stored = row(store, result["reminder"]["id"])
        assert (stored["text"], stored["person"], stored["speaker"], stored["origin"]) == (
            "buy milk", "person.alex", None, "chat")
        assert re.fullmatch(r"r_[a-z0-9]{6}", stored["id"])

        # "На колонке" from a speaker means that speaker.
        spoken = await reminders.create(create_arguments(delivery="speaker"), user=HOUSEHOLD,
                                        speaker_entity=KITCHEN["entity_id"])
        assert spoken["delivery"] == {"speaker_room": "Kitchen", "then_push": "quiet",
                                      "if_speaker_unavailable": "push"}
        assert row(store, spoken["reminder"]["id"])["speaker"] == KITCHEN["entity_id"]
        # A named room wins over the speaker the user talks to, and room aliases count.
        for room in ("study", "Кабинет"):
            moved = await reminders.create(create_arguments(room=room), user=HOUSEHOLD,
                                           speaker_entity=KITCHEN["entity_id"])
            assert row(store, moved["reminder"]["id"])["speaker"] == STUDY["entity_id"]

        count = len(reminders.rows("upcoming", 50))
        missing = await reminders.create(create_arguments(room="Bathroom"), user="user-alex")
        assert missing["status"] == "no_speaker_in_room"
        assert missing["rooms_with_speakers"] == ["Kitchen", "Study"]
        ambiguous = await reminders.create(create_arguments(delivery="speaker"), user="user-alex")
        assert ambiguous["status"] == "needs_room"
        assert len(reminders.rows("upcoming", 50)) == count  # Questions create nothing.

        capped = await reminders.create(create_arguments(urgency="urgent", icon="mdi:cart"),
                                        user="user-alex")
        assert capped["reminder"]["urgency"] == "urgent"
        assert row(store, capped["reminder"]["id"])["icon"] == "mdi:cart"
        store.save_settings(reminder_urgency_limit="normal")
        capped = await reminders.create(create_arguments(urgency="urgent", icon="cart"),
                                        user="user-alex")
        assert capped["urgency_capped"] == "normal"
        assert row(store, capped["reminder"]["id"])["icon"] is None

    asyncio.run(scenario())


def test_the_recipient_is_asked_for_when_a_speaker_cannot_tell(tmp_path):
    async def scenario():
        sam = person("person.sam", "Sam Taylor", "user-sam",
                     phones=[{"name": "Sam phone", "service": "mobile_app_sam", "entity": None}])
        lee = person("person.lee", "Lee", phones=())
        reminders, store, _ = book(tmp_path, FakeHome(people=[ALEX, sam, lee]))
        asked = await reminders.create(create_arguments(), user=HOUSEHOLD,
                                       speaker_entity=KITCHEN["entity_id"])
        assert asked["status"] == "needs_person"
        assert asked["people"] == ["Alex", "Sam Taylor", "Lee"]
        for name in ("sam", "Sam Taylor", "person.sam"):
            named = await reminders.create(create_arguments(person=name), user=HOUSEHOLD)
            assert row(store, named["reminder"]["id"])["person"] == "person.sam"
        # The dashboard user is the person linked to their Home Assistant user.
        mine = await reminders.create(create_arguments(), user="user-sam")
        assert row(store, mine["reminder"]["id"])["person"] == "person.sam"
        unknown = await reminders.create(create_arguments(person="Robin"), user=HOUSEHOLD)
        assert unknown["status"] == "needs_person" and unknown["reason"] == "unknown_person"
        # Without a phone only a speaker can say it.
        phoneless = await reminders.create(create_arguments(person="Lee"), user=HOUSEHOLD)
        assert phoneless["status"] == "no_phone"
        spoken = await reminders.create(create_arguments(person="Lee", room="Kitchen"),
                                        user=HOUSEHOLD)
        assert spoken["delivery"]["if_speaker_unavailable"] == "none"

    asyncio.run(scenario())


def test_reminders_snooze_finish_and_cancel_without_losing_a_snooze(tmp_path):
    async def scenario():
        reminders, store, _ = book(tmp_path)
        identifier = await created_id(reminders)
        changes = {"when": None, "text": None, "delivery": None, "room": None, "urgency": None}

        make_due(store, identifier)
        [claimed] = reminders.claim_due(datetime.now(UTC))
        assert claimed["id"] == identifier and row(store, identifier)["status"] == "delivering"
        # The listener postpones the reminder while it is being said.
        snoozed = await reminders.update(
            {"id": identifier, "operation": "change", **changes, "when": after(10)},
            user=HOUSEHOLD)
        assert (snoozed["status"], snoozed["from_now"]) == ("updated", "10 min")
        reminders.settle(identifier, "delivered", {"push": ["Alex phone"]})
        stored = row(store, identifier)
        assert (stored["status"], stored["repeats"]) == ("scheduled", 1)
        delay = datetime.fromisoformat(stored["due"]) - datetime.now(UTC)
        assert timedelta(minutes=9) < delay <= timedelta(minutes=10)

        moved = await reminders.update(
            {"id": identifier, "operation": "change", **changes, "text": "buy oat milk",
             "room": "Study"}, user="user-alex")
        assert moved["reminder"]["where"] == "speaker: Study" and "from_now" not in moved
        assert row(store, identifier)["text"] == "buy oat milk"
        back = await reminders.update(
            {"id": identifier, "operation": "change", **changes, "delivery": "push"},
            user="user-alex")
        assert back["reminder"]["where"] == "push"

        assert (await reminders.update({"id": identifier, "operation": "done", **changes},
                                       user="user-alex"))["status"] == "done"
        assert (await reminders.update({"id": identifier, "operation": "done", **changes},
                                       user="user-alex"))["status"] == "already_done"
        with pytest.raises(AppError, match="no longer upcoming"):
            await reminders.update({"id": identifier, "operation": "change", **changes,
                                    "text": "later"}, user="user-alex")
        assert (await reminders.update({"id": identifier, "operation": "cancel", **changes},
                                       user="user-alex"))["status"] == "cancelled"
        assert reminders.list({"scope": "recent"})["reminders"][0]["status"] == "cancelled"
        assert reminders.list({"scope": "upcoming"})["reminders"] == []
        with pytest.raises(AppError, match="No reminder"):
            await reminders.update({"id": "r_missing", "operation": "done", **changes},
                                   user="user-alex")

    asyncio.run(scenario())


def test_the_agent_sees_reminder_tools_and_upcoming_reminders_after_the_clock(tmp_path):
    class Provider:
        async def stream(self, items, allowed, **kwargs):
            self.items, self.allowed = items, allowed
            yield ModelResult([])

    async def scenario():
        reminders, store, home = book(tmp_path)
        reminder_tools = names(REMINDER_TOOLS)
        assert {item["name"] for item in tool_definitions()} >= reminder_tools
        assert not HomeTools(home, store, "user-alex").allowed() & reminder_tools
        tools = HomeTools(home, store, "user-alex", reminders=reminders)
        assert reminder_tools <= tools.allowed()
        provider = Provider()
        assert [event async for event in reply(provider, tools, [])] == []
        assert not any("Upcoming reminders" in str(item["content"]) for item in provider.items)

        created = await tools.run("create_reminder", create_arguments(
            "купить хлеб", when=when(part_of_day="evening")))
        identifier = created["reminder"]["id"]
        assert [event async for event in reply(provider, tools, [])] == []
        contents = [str(item.get("content")) for item in provider.items]
        clock = next(index for index, text in enumerate(contents) if "Home Assistant time" in text)
        assert identifier in contents[clock + 1] and "купить хлеб" in contents[clock + 1]
        listed = await tools.run("list_reminders", {"scope": "upcoming"})
        assert listed["reminders"][0]["id"] == identifier
        assert listed["reminders"][0]["due"].endswith("T19:00+01:00")

    asyncio.run(scenario())


def test_a_speaker_says_the_agents_sentence_and_a_push_adds_no_words():
    zone = ZoneInfo(ZONE)
    now = datetime(2026, 12, 14, 18, 0, tzinfo=UTC)
    reminder = {"id": "r_abc234", "text": "вынуть пирог из духовки.", "person_name": "Alex Kim",
                "urgency": "normal", "repeats": 0, "icon": None, "spoken": None,
                "due": now.isoformat(timespec="seconds")}
    # The agent writes the sentence in the conversation's language; Bratan adds nothing to it.
    for sentence in ("Алекс, пора вынуть пирог из духовки.", "Алексе, час вийняти пиріг.",
                     "王伟，该把派从烤箱里拿出来了。", "Alex, time to take the pie out."):
        assert spoken_phrase({**reminder, "spoken": sentence}) == sentence
    # A reminder without one, such as one created before, says the first name and its text.
    assert spoken_phrase(reminder) == "Alex, вынуть пирог из духовки."
    assert spoken_phrase({**reminder, "person_name": ""}) == "вынуть пирог из духовки."

    content = push_content(reminder, zone, now)
    assert content["title"] == "Братан"
    assert content["message"] == "Вынуть пирог из духовки."
    data = content["data"]
    assert data["push"] == {"interruption-level": "active", "sound": "default"}
    assert (data["tag"], data["group"], data["notification_icon"]) == (
        "bratan-r_abc234", "bratan-reminders", "mdi:bell-ring-outline")
    assert "subtitle" not in data
    # Only the time it was due and the room that said it: no words in any language.
    late = now + timedelta(minutes=5)
    quiet = push_content(reminder, zone, late, quiet=True, spoken_in="Кухня")["data"]
    assert quiet["push"] == {"interruption-level": "passive"}
    assert quiet["subtitle"] == "⏰ 19:00 · 🔊 Кухня"
    assert quiet["importance"] == "low"
    next_day = push_content(reminder, zone, now + timedelta(days=1))["data"]
    assert next_day["subtitle"] == "⏰ 2026-12-14 19:00"
    urgent = push_content({**reminder, "text": "take the pie out", "urgency": "urgent"},
                          zone, now)["data"]
    assert urgent["push"] == {"interruption-level": "time-sensitive", "sound": "default"}
    assert (urgent["priority"], urgent["ttl"]) == ("high", 0) and "subtitle" not in urgent
    assert len(chime()) % 2 == 0 and max(chime()) > 0


def test_the_agents_sentence_stays_until_the_text_changes(tmp_path):
    async def scenario():
        reminders, store, _ = book(tmp_path)
        sentence = "Alex, time to take the pie out."
        created = await reminders.create(create_arguments(
            "take the pie out", room="Kitchen", spoken=f"  {sentence} "), user="user-alex")
        identifier = created["reminder"]["id"]
        assert row(store, identifier)["spoken"] == sentence
        assert row(store, await created_id(reminders, spoken="   "))["spoken"] is None
        with pytest.raises(AppError, match="spoken sentence"):
            await reminders.create(create_arguments(spoken="x" * 301), user="user-alex")

        changes = {"when": None, "text": None, "delivery": None, "room": None, "urgency": None,
                   "spoken": None}
        await reminders.update({"id": identifier, "operation": "change", **changes,
                                "when": after(5)}, user="user-alex")
        assert row(store, identifier)["spoken"] == sentence
        # The old sentence said the old text.
        await reminders.update({"id": identifier, "operation": "change", **changes,
                                "text": "take the bread out"}, user="user-alex")
        assert row(store, identifier)["spoken"] is None
        await reminders.update({"id": identifier, "operation": "change", **changes,
                                "text": "take the cake out", "spoken": "Alex, the cake is ready."},
                               user="user-alex")
        stored = row(store, identifier)
        assert (stored["text"], stored["spoken"]) == (
            "take the cake out", "Alex, the cake is ready.")
        # The Reminders page shows what the speaker will say.
        [item] = [item for item in reminders.view()["upcoming"] if item["id"] == identifier]
        assert item["spoken"] == "Alex, the cake is ready."

    asyncio.run(scenario())


def test_reminders_stored_before_spoken_sentences_still_play(tmp_path):
    # A database from the release before `spoken`, which had no schema version.
    with closing(sqlite3.connect(tmp_path / "bratan.sqlite3")) as db, db:
        db.execute("""CREATE TABLE reminder (
            id TEXT PRIMARY KEY, text TEXT NOT NULL, due TEXT NOT NULL,
            person TEXT NOT NULL, person_name TEXT NOT NULL, speaker TEXT, room TEXT,
            urgency TEXT NOT NULL, icon TEXT, status TEXT NOT NULL, origin TEXT NOT NULL,
            owner TEXT NOT NULL, thread_id TEXT, created TEXT NOT NULL, updated TEXT NOT NULL,
            delivered TEXT, outcome TEXT, repeats INTEGER NOT NULL DEFAULT 0)""")
        db.execute("INSERT INTO reminder (id, text, due, person, person_name, urgency, status, "
                   "origin, owner, created, updated) VALUES ('r_old234', 'buy milk', "
                   "'2030-01-01T00:00:00+00:00', 'person.alex', 'Alex', 'normal', 'scheduled', "
                   "'chat', 'user-alex', 'x', 'x')")
    store = Store(tmp_path)
    stored = Reminders(store, FakeHome(), Speakers()).get("r_old234")
    assert stored["spoken"] is None and spoken_phrase(stored) == "Alex, buy milk"


def test_due_reminders_reach_the_phone_at_their_urgency(tmp_path, caplog):
    async def scenario():
        reminders, store, home = book(tmp_path)
        app = SimpleNamespace(store=store, home=home, reminders=reminders,
                              satellites=reminders.satellites, voice_slot=asyncio.Lock(),
                              options=Options())
        courier = Courier(app)
        reminders.on_change = courier.poke
        ids = {}
        for urgency in ("quiet", "normal", "urgent"):
            created = await reminders.create(create_arguments(f"{urgency} task", urgency=urgency),
                                             user="user-alex")
            ids[urgency] = created["reminder"]["id"]
        later = (await reminders.create(create_arguments("later task"), user="user-alex"))
        runner = asyncio.create_task(courier.run())
        try:
            for identifier in ids.values():
                make_due(store, identifier, minutes_ago=0)
            courier.poke()
            async with asyncio.timeout(2):
                while any(row(store, identifier)["status"] != "delivered"
                          for identifier in ids.values()):
                    await asyncio.sleep(0.01)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)
            await courier.close()
        levels = {data["message"]: data["data"]["push"]["interruption-level"]
                  for _, service, data, _ in home.calls if service == "mobile_app_alex_phone"}
        assert levels == {"Quiet task": "passive", "Normal task": "active",
                          "Urgent task": "time-sensitive"}
        assert row(store, later["reminder"]["id"])["status"] == "scheduled"
        assert json.loads(row(store, ids["normal"])["outcome"]) == {"push": ["Alex phone"]}

    with caplog.at_level(logging.INFO, logger="uvicorn.error.reminders"):
        asyncio.run(scenario())
    lines = [record.getMessage() for record in caplog.records]
    assert sum("status=delivered speaker=none pushes=1" in line for line in lines) == 3
    assert not any("task" in line for line in lines)  # Reminder text stays out of the logs.


def test_a_push_falls_back_to_the_plain_notify_entity_and_reports_failures(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr("bratan_ai.reminders.PUSH_RETRY_SECONDS", 0)
        reminders, store, home = book(tmp_path)
        app = SimpleNamespace(store=store, home=home, reminders=reminders,
                              satellites=reminders.satellites, voice_slot=asyncio.Lock(),
                              options=Options())
        courier = Courier(app)
        identifier = await created_id(reminders)
        home.failing = {("notify", "mobile_app_alex_phone")}
        make_due(store, identifier)
        [claimed] = reminders.claim_due(datetime.now(UTC))
        await courier.deliver(claimed)
        assert [call[:2] for call in home.calls] == [
            ("notify", "mobile_app_alex_phone"), ("notify", "send_message")]
        assert home.calls[1][2] == {"title": "Братан", "message": "Buy milk"}
        assert home.calls[1][3] == {"entity_id": "notify.alex_phone"}
        assert row(store, identifier)["status"] == "delivered"

        home.calls.clear()
        home.failing.add(("notify", "send_message"))
        identifier = await created_id(reminders)
        make_due(store, identifier)
        [claimed] = reminders.claim_due(datetime.now(UTC))
        await courier.deliver(claimed)
        assert len(home.calls) == 12  # Six attempts, each trying both ways.
        stored = row(store, identifier)
        assert stored["status"] == "failed"
        assert json.loads(stored["outcome"]) == {"push": [], "push_failure": "notify_failed"}

    asyncio.run(scenario())


@pytest.mark.parametrize(("change", "reason"), [
    ({"late_minutes": 90}, "too_late"),
    ({"service": False}, "integration_missing"),
    ({"speaker_state": "unavailable"}, "speaker_offline"),
    ({"person_state": "not_home"}, "person_away"),
    ({"paired": False}, "not_paired"),
    ({"busy": True}, "speaker_busy"),
    ({"announce_fails": True}, "speaker_unavailable"),
    ({"no_callback": True}, "no_callback"),
    ({"speech": OSError("offline")}, "speech_failed"),
    ({"speech": RuntimeError("defect")}, "error_RuntimeError"),
])
def test_a_speaker_that_cannot_say_a_reminder_hands_it_to_the_phone_with_sound(
        tmp_path, monkeypatch, caplog, change, reason):
    async def scenario():
        monkeypatch.setattr("bratan_ai.reminders.SPEAKER_WAIT", 0.05)
        monkeypatch.setattr("bratan_ai.reminders.CALLBACK_SECONDS", 0.05)
        monkeypatch.setattr("bratan_ai.reminders.synthesize", AsyncMock(
            return_value=b"\0\0", side_effect=change.get("speech")))
        reminders, store, home = book(tmp_path)
        if change.get("service") is False:
            home.services.clear()
        home.states[KITCHEN["entity_id"]] = change.get("speaker_state", "idle")
        home.states["person.alex"] = change.get("person_state", "home")
        if change.get("announce_fails"):
            home.failing = {("bratan_voice", "announce")}
        app = SimpleNamespace(store=store, home=home, reminders=reminders,
                              satellites=reminders.satellites, voice_slot=asyncio.Lock(),
                              options=Options())
        if change.get("busy"):
            await app.voice_slot.acquire()
        courier = Courier(app)
        identifier = (await reminders.create(create_arguments(room="Kitchen"),
                                             user="user-alex"))["reminder"]["id"]
        if change.get("paired") is False:  # The speaker's pairing was revoked since.
            reminders.satellites.rows = reminders.satellites.rows[1:]
        make_due(store, identifier, minutes_ago=change.get("late_minutes", 0))
        [claimed] = reminders.claim_due(datetime.now(UTC))
        await courier.deliver(claimed)
        stored = row(store, identifier)
        assert stored["status"] == "delivered"
        assert json.loads(stored["outcome"]) == {"push": ["Alex phone"], "speaker": reason}
        [push] = [data for _, service, data, _ in home.calls if service == "mobile_app_alex_phone"]
        assert push["data"]["push"] == {"interruption-level": "active", "sound": "default"}
        assert app.voice_slot.locked() == bool(change.get("busy"))
        assert reminders.satellites.announcements == {}

    asyncio.run(scenario())
    assert ("could not be said" in caplog.text) is reason.startswith("error_")  # A defect.


class BridgeSocket:
    """The Home Assistant bridge's end of a speaker call to Bratan."""

    def __init__(self):
        self.inbound = asyncio.Queue()
        self.outbound = asyncio.Queue()
        self.audio = bytearray()
        self.closed = None

    async def recv(self):
        message = await self.inbound.get()
        if message is None:
            raise ConnectionClosed(None, None)
        return message

    async def send(self, message):
        if isinstance(message, bytes):
            self.audio.extend(message)
        else:
            self.outbound.put_nowait(json.loads(message))

    async def close(self, code=1000, reason=""):
        self.closed = code

    async def event(self, kind):
        async with asyncio.timeout(3):
            while (event := await self.outbound.get())["type"] != kind:
                pass
        return event["value"]

    def speak(self):
        self.inbound.put_nowait(VOICE * 4)
        for _ in range(10):
            self.inbound.put_nowait(QUIET * 10)


def voice_fixtures(transcript, spoken):
    class Transcriber:
        def __init__(self, store, key, mark, *, model):
            self.available = False
            self.failure = None

        async def open(self):
            self.available = True

        async def begin(self):
            pass

        async def append(self, pcm):
            pass

        async def commit(self):
            return transcript

        def settle(self):
            pass

        async def close(self):
            pass

    class Speech:
        def __init__(self, store, key, mark, voice="cedar", *, model, max_seconds,
                     connect_timeout):
            pass

        async def open(self):
            pass

        async def speak(self, script, emit):
            spoken.append(script)
            await emit(b"ab" * len(script))

        async def finish(self):
            pass

        async def close(self):
            pass

    return Transcriber, Speech


SENTENCE = "Алекс, пора вынуть пирог из духовки."


def test_a_speaker_says_a_due_reminder_then_listens_for_a_snooze(tmp_path, caplog):
    class Model:
        def __init__(self):
            self.note = None

        async def stream(self, items, allowed, **kwargs):
            if any(item.get("type") == "function_call_output" for item in items):
                yield "Хорошо, напомню через десять минут."
                yield ModelResult([])
                return
            self.note = next(item["content"] for item in items if item.get("role") == "developer"
                             and "announcing a due reminder" in str(item["content"]))
            identifier = re.search(r'"id": "(r_[a-z0-9]+)"', self.note)[1]
            yield ModelResult([{"type": "function_call", "name": "update_reminder",
                                "call_id": "snooze", "arguments": json.dumps({
                                    "id": identifier, "operation": "change",
                                    "when": after(10), "text": None, "delivery": None,
                                    "room": None, "urgency": None})}])

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.store.save_settings(daily=1_000_000, monthly=10_000_000, live_pause_ms=2000)
            home = FakeHome(speakers=[KITCHEN])
            runtime.home = home
            runtime.satellites.enabled = True
            pairing = runtime.satellites.pair("Kitchen", speaker_entity=KITCHEN["entity_id"])
            runtime.reminders = Reminders(runtime.store, home, runtime.satellites)
            runtime.provider = model = Model()
            courier = Courier(runtime)
            created = await runtime.reminders.create(create_arguments(
                "вынуть пирог из духовки", room="Kitchen", spoken=SENTENCE), user=HOUSEHOLD)
            identifier = created["reminder"]["id"]
            make_due(runtime.store, identifier)
            [claimed] = runtime.reminders.claim_due(datetime.now(UTC))

            socket, calls, phrases, spoken = BridgeSocket(), [], [], []

            def call_back(data):
                # The integration opens a call that asks for this announcement.
                calls.append(asyncio.create_task(runtime.satellites.announce(
                    socket, runtime, {"id": pairing["id"], "speaker_entity": data["satellite"]},
                    {"type": "announce", "announcement": data["announcement"],
                     "call_id": "0123456789abcdef", "speaker_entity": data["satellite"]})))

            home.on_announce = call_back

            async def synthesized(store, key, text, emit, voice, *, model, max_seconds):
                phrases.append(text)
                await emit(b"\1\0" * 200)

            Transcriber, Speech = voice_fixtures("Отложи на десять минут", spoken)
            with (
                patch("bratan_ai.speech_providers.stream_reply", synthesized),
                patch("bratan_ai.speech_providers.LiveTranscriber", Transcriber),
                patch("bratan_ai.speech_providers.SpeechStream", Speech),
                patch.dict("os.environ", {"OPENAI_API_KEY": "fixture"}),
            ):
                delivery = asyncio.create_task(courier.deliver(claimed))
                await socket.event("ready")
                assert await socket.event("reply") == SENTENCE
                await socket.event("audio_end")
                assert bytes(socket.audio) == chime() + b"\1\0" * 200
                assert runtime.voice_slot.locked()
                for control in ("playback_started", "playback_finished", "listen"):
                    socket.inbound.put_nowait(control)
                async with asyncio.timeout(3):
                    await delivery
                # The listener answers the reminder within the same call.
                socket.speak()
                await socket.event("audio_end")
                for control in ("playback_finished", "listen", "stop"):
                    socket.inbound.put_nowait(control)
                async with asyncio.timeout(3):
                    await calls[0]

            assert phrases == [SENTENCE]
            assert spoken == ["Хорошо, напомню через десять минут."]
            assert identifier in model.note
            [push] = [data for _, service, data, _ in home.calls
                      if service == "mobile_app_alex_phone"]
            assert push["data"]["push"] == {"interruption-level": "passive"}
            assert push["data"]["subtitle"] == "🔊 Kitchen"
            stored = runtime.reminders.get(identifier)
            assert (stored["status"], stored["repeats"]) == ("scheduled", 1)
            assert timedelta(minutes=9) < due_in(stored) <= timedelta(minutes=10)
            assert not runtime.voice_slot.locked()
            assert runtime.satellites.announcements == {}

    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        asyncio.run(scenario())
    lines = [record.getMessage() for record in caplog.records]
    assert any("event=announcement_sent" in line for line in lines)
    assert any("event=closed" in line and "outcomes=announced,answered" in line for line in lines)
    assert any("status=delivered speaker=played pushes=1" in line for line in lines)
    assert not any("пирог" in line for line in lines)


@pytest.mark.parametrize("asked", ["on a speaker", "on a speaker, unsaved", "in a chat"])
def test_saying_a_reminder_is_charged_to_the_conversation_that_set_it(
        tmp_path, monkeypatch, asked):
    class Model:
        async def stream(self, items, allowed, **kwargs):
            if any(item.get("type") == "function_call_output" for item in items):
                yield "Готово."
                yield ModelResult([])
                return
            yield ModelResult([{"type": "function_call", "name": "create_reminder",
                                "call_id": "remind",
                                "arguments": json.dumps(create_arguments(room="Kitchen"))}])

    async def say(app, text):
        app.store.reserve(billing="speech-reserved")
        return b""

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            runtime = app.state.runtime
            runtime.store.save_settings(save_household_voice=int(asked != "on a speaker, unsaved"))
            runtime.home = home = FakeHome(speakers=[KITCHEN])
            home.failing = {("bratan_voice", "announce")}  # What it is to say is ready by then.
            runtime.satellites.enabled = True
            runtime.satellites.pair("Kitchen", speaker_entity=KITCHEN["entity_id"])
            runtime.reminders = Reminders(runtime.store, home, runtime.satellites)
            runtime.provider = Model()
            if asked == "in a chat":
                client = HTTP(app)
                thread = json.loads((await client.post("/api/threads", {}))[1])["id"]
                await client.post("/api/chat", {"thread_id": thread, "request_id": "a",
                                                "text": "Напомни купить молоко"})
            else:  # Its conversation opens only once this first turn is confirmed.
                await spoken_turn(VoiceConversation(None, runtime, HOUSEHOLD, household=True),
                                  "Напомни купить молоко")
            [reminder] = runtime.reminders.rows("upcoming", 2)
            await Courier(runtime).deliver(reminder)
            with runtime.store.connect() as db:
                [(charged,)] = db.execute("SELECT thread_id FROM usage")
                conversations = [row["id"] for row in db.execute("SELECT id FROM thread")]
            assert len(conversations) == (asked != "on a speaker, unsaved")
            assert [charged] == (conversations or [None])

    monkeypatch.setattr("bratan_ai.reminders.synthesize", say)
    asyncio.run(scenario())


def due_in(reminder):
    return datetime.fromisoformat(reminder["due"]) - datetime.now(UTC)


def test_a_speaker_call_for_an_unknown_reminder_is_turned_away(tmp_path):
    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            satellites = app.state.runtime.satellites
            pairing = {"id": "pairing", "speaker_entity": KITCHEN["entity_id"]}
            socket = BridgeSocket()
            await satellites.announce(socket, app.state.runtime, pairing, {
                "type": "announce", "announcement": "0" * 16,
                "speaker_entity": KITCHEN["entity_id"]})
            assert (await socket.event("skip")) is None
            other = BridgeSocket()
            await satellites.announce(other, app.state.runtime, pairing, {
                "type": "announce", "announcement": "0" * 16,
                "speaker_entity": STUDY["entity_id"]})
            assert other.closed == 1008

    asyncio.run(scenario())


def test_the_dashboard_lists_reminders_and_saves_delivery_settings(tmp_path):
    async def request(app, path, payload=None):
        body = json.dumps(payload).encode() if payload is not None else b""
        headers = [(b"x-bratan-request", b"1"), (b"content-type", b"application/json")]
        queue = asyncio.Queue()
        queue.put_nowait({"type": "http.request", "body": body, "more_body": False})
        events = []

        async def send(event):
            events.append(event)

        await app({"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                   "http_version": "1.1", "method": "POST" if payload is not None else "GET",
                   "scheme": "http", "path": path, "query_string": b"", "root_path": "",
                   "headers": headers, "client": ("127.0.0.1", 12345),
                   "server": ("testserver", 80)}, queue.get, send)
        content = b"".join(event.get("body", b"") for event in events[1:])
        return events[0]["status"], json.loads(content) if content else None

    async def scenario():
        app = create_app(tmp_path, demo=True)
        async with app.router.lifespan_context(app):
            assert await request(app, "/api/reminders") == (
                200, {"available": False, "upcoming": [], "recent": []})
            status, _ = await request(app, "/api/reminders", {"id": "r_x", "operation": "done"})
            assert status == 400
            runtime = app.state.runtime
            runtime.reminders = Reminders(runtime.store, FakeHome(), Speakers())
            created = await runtime.reminders.create(create_arguments(), user="user-alex")
            status, listed = await request(app, "/api/reminders")
            assert status == 200 and listed["available"] and listed["timezone"] == ZONE
            assert [item["id"] for item in listed["upcoming"]] == [created["reminder"]["id"]]
            assert await request(app, "/api/reminders", {
                "id": created["reminder"]["id"], "operation": "cancel"}) == (204, None)
            status, listed = await request(app, "/api/reminders")
            assert listed["upcoming"] == [] and listed["recent"][0]["status"] == "cancelled"

            status, overview = await request(app, "/api/settings", {
                "reminder_evening": "20:30", "reminder_urgency_limit": "normal",
                "reminder_after_speaker": "none"})
            assert status == 200
            assert {key: overview["settings"][key] for key in (
                "reminder_morning", "reminder_evening", "reminder_urgency_limit",
                "reminder_after_speaker")} == {
                "reminder_morning": "09:00", "reminder_evening": "20:30",
                "reminder_urgency_limit": "normal", "reminder_after_speaker": "none"}
            for invalid in ({"reminder_night": "24:00"}, {"reminder_morning": "9:00"},
                            {"reminder_urgency_limit": "critical"},
                            {"reminder_after_speaker": "loud"}):
                assert (await request(app, "/api/settings", invalid))[0] == 400

    asyncio.run(scenario())


@pytest.mark.parametrize(("changes", "refusal"), [
    ({"text": " "}, "Write the reminder in"),
    ({"urgency": "huge"}, "valid urgency and delivery"),
    ({"room": "x" * 81}, "at most 80 characters"),
    ({"person": " "}, "Name the person to remind"),
    ({"when": when(date="2026-02-31", time="09:00")}, "Use a local date")])
def test_a_reminder_with_a_field_that_makes_no_sense_is_refused(tmp_path, changes, refusal):
    reminders, *_ = book(tmp_path)
    with pytest.raises(AppError, match=refusal):
        asyncio.run(created_id(reminders, **changes))


@pytest.mark.parametrize(("changes", "refusal"), [
    ({"id": 7}, "by its id"), ({"operation": "postpone"}, "Choose change, done or cancel"),
    ({"text": ""}, "Write the reminder in"), ({"urgency": "huge"}, "quiet, normal or urgent"),
    ({"room": "x" * 81}, "at most 80 characters"), ({"delivery": "letter"}, "push or speaker"),
    ({}, "Give the fields to change")])
def test_a_change_that_makes_no_sense_leaves_the_reminder(tmp_path, changes, refusal):
    async def scenario():
        reminders, store, _ = book(tmp_path)
        identifier = await created_id(reminders)
        before = row(store, identifier)
        with pytest.raises(AppError, match=refusal):
            await reminders.update({"id": identifier, "operation": "change", **changes},
                                   user="user-alex")
        assert row(store, identifier) == before
        with pytest.raises(AppError, match="upcoming or recent"):
            reminders.list({"scope": "all"})

    asyncio.run(scenario())


def test_a_reminder_gets_more_urgent_and_asks_which_speaker_to_use(tmp_path):
    async def scenario():
        reminders, store, _ = book(tmp_path)
        change = {"id": await created_id(reminders), "operation": "change"}
        await reminders.update({**change, "urgency": "quiet"}, user="user-alex")
        assert row(store, change["id"])["urgency"] == "quiet"
        question = await reminders.update({**change, "delivery": "speaker"}, user="user-alex")
        assert question["status"] == "needs_room"
        assert row(store, change["id"])["speaker"] is None

    asyncio.run(scenario())


@pytest.mark.parametrize(("home", "speakers", "changes", "answer"), [
    ({"people": ()}, None, {}, "needs_person"),
    ({}, Speakers(enabled=False), {"delivery": "speaker"}, "no_speakers"),
    ({}, Speakers(), {"delivery": "speaker"}, "no_speakers"),
    ({}, Speakers(STUDY["entity_id"]), {"delivery": "speaker"}, "scheduled")])
def test_a_home_without_a_choice_needs_no_question(tmp_path, home, speakers, changes, answer):
    reminders, *_ = book(tmp_path, FakeHome(**home), speakers)
    result = asyncio.run(reminders.create(create_arguments(**changes), user="user-alex"))
    assert result["status"] == answer


def test_only_so_many_reminders_wait_each_under_its_own_id(tmp_path, monkeypatch):
    reminders, *_ = book(tmp_path)
    monkeypatch.setattr("bratan_ai.reminders.secrets.choice", lambda letters: letters[0])
    asyncio.run(created_id(reminders))
    with pytest.raises(AppError, match="could not be saved"):
        asyncio.run(created_id(reminders))
    monkeypatch.setattr("bratan_ai.reminders.MAX_UPCOMING", 1)
    with pytest.raises(AppError, match="too many upcoming reminders"):
        asyncio.run(created_id(reminders))


@pytest.mark.parametrize(("people", "failure"), [
    (AppError("Offline.", 503), "home_unavailable"), ([], "person_missing"),
    ([person("person.alex", "Alex", phones=())], "no_phone"),
    ([person("person.alex", "Alex", phones=({**PHONE, "entity": None},))], "notify_failed"),
    (RuntimeError("defect"), "error_RuntimeError")])
def test_a_push_that_reaches_no_phone_says_why(tmp_path, monkeypatch, people, failure):
    async def scenario():
        monkeypatch.setattr("bratan_ai.reminders.PUSH_RETRY_SECONDS", 0)
        reminders, store, home = book(tmp_path)
        identifier = await created_id(reminders)
        make_due(store, identifier)
        [claimed] = reminders.claim_due(datetime.now(UTC))
        home.failing = {("notify", "mobile_app_alex_phone")}
        home.people = AsyncMock(**{
            "side_effect" if isinstance(people, Exception) else "return_value": people})
        await Courier(SimpleNamespace(store=store, home=home, reminders=reminders)).deliver(claimed)
        stored = row(store, identifier)
        assert stored["status"] == "failed"
        assert json.loads(stored["outcome"])["push_failure"] == failure

    asyncio.run(scenario())


def test_a_push_waits_for_a_home_that_is_still_starting(tmp_path, monkeypatch):
    async def scenario():
        monkeypatch.setattr("bratan_ai.reminders.PUSH_RETRY_SECONDS", 0)
        reminders, store, home = book(tmp_path)
        identifier = await created_id(reminders)
        make_due(store, identifier)
        [claimed] = reminders.claim_due(datetime.now(UTC))
        home.people = AsyncMock(side_effect=[
            *[AppError("Offline.", 503)] * 100, [], [{**ALEX, "phones": []}], [ALEX]])
        await Courier(SimpleNamespace(store=store, home=home, reminders=reminders)).deliver(claimed)
        assert row(store, identifier)["status"] == "delivered"

    asyncio.run(scenario())


@pytest.mark.parametrize("step", ["recover", "claim_due"])
@pytest.mark.parametrize(("error", "said"), [
    (AppError("Bratan's database is not available.", 503), ""),
    (TypeError("defect"), "could not be looked at")])
def test_the_courier_outlives_any_failure_and_ends_its_deliveries(
        tmp_path, caplog, step, error, said):
    async def scenario():
        reminders, store, home = book(tmp_path)
        courier = Courier(SimpleNamespace(store=store, home=home, reminders=reminders))
        reminders.recover = Mock()
        reminders.claim_due = Mock(side_effect=[[{"id": "r_example"}], []])
        failing = getattr(reminders, step)
        failing.side_effect = [error, *(failing.side_effect or [None])]
        started, ended = asyncio.Event(), asyncio.Event()

        async def deliver(_):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                ended.set()

        courier.deliver = deliver
        running = asyncio.create_task(courier.run())
        await asyncio.sleep(0)
        courier.poke()  # Rather than wait for its next try.
        await asyncio.wait_for(started.wait(), 20)
        running.cancel()
        await courier.close()
        assert ended.is_set()
        # A delivery under way is taken for an interrupted one only when the app starts.
        assert reminders.recover.call_count == (2 if step == "recover" else 1)

    asyncio.run(scenario())
    assert said in caplog.text and bool(said) == bool(caplog.text)
