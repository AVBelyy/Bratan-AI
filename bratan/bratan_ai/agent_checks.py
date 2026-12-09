"""Opt-in model regression checks against the real agent loop and a synthetic home."""

import tempfile
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

from .assistant import HomeTools, reply
from .discovery import DiscoveryProfile
from .home import Entity
from .journal import Journal
from .knowledge import Knowledge
from .store import Store


class SyntheticHome:
    """No HA token, network client or physical actuator exists in this fixture."""

    def __init__(self):
        self.entities = [
            Entity(
                "light.example_desk",
                "desk",
                "Desk lamp",
                "off",
                area="Study",
                area_id="study",
                area_aliases=("кабинет",),
                actions=(("on", "turn_on"), ("off", "turn_off"), ("brightness", "turn_on")),
            ),
            Entity(
                "light.example_ceiling",
                "ceiling",
                "Ceiling light",
                "off",
                area="Study",
                area_id="study",
                actions=(("on", "turn_on"), ("off", "turn_off")),
            ),
            Entity(
                "sensor.example_air",
                "air",
                "Room air temperature",
                "22",
                unit="°C",
                area="Study",
                device_class="temperature",
            ),
            Entity(
                "sensor.example_nozzle",
                "nozzle",
                "Printer nozzle temperature",
                "210",
                unit="°C",
                area="Study",
                device="Example printer",
                device_class="temperature",
            ),
        ]
        self.changes, self.reads = [], []

    async def catalog(self):
        return self.entities

    async def discovery_profile(self):
        return DiscoveryProfile(self.entities)

    async def read(self, entity):
        self.reads.append(entity.identity)
        return next(e for e in self.entities if e.identity == entity.identity)

    async def change(self, entity, desired, is_allowed):
        if not is_allowed():
            return {"outcome": "blocked"}
        self.changes.append((entity.identity, desired))
        state = desired if isinstance(desired, str) else "on"
        self.entities = [
            replace(e, state=state) if e.identity == entity.identity else e for e in self.entities
        ]
        return {"outcome": "verified", "state": state, "synthetic": True}


async def run_agent_checks(app):
    cases = [
        ("english_exact", "Turn on only the Desk lamp in Study.", [("desk", "on")], [], None),
        ("russian_exact", "Включи только настольную лампу в кабинете.", [("desk", "on")], [], None),
        (
            "brightness",
            "Установи настольной лампе в кабинете яркость 40%.",
            [("desk", {"action": "brightness", "value": 40})],
            [],
            None,
        ),
        ("russian_skill", "Подготовь кабинет ко сну.", [("desk", "off")], [], "bedtime"),
        (
            "russian_memory",
            "Узнай текущее состояние лампы, которую мы используем для чтения.",
            [],
            ["desk"],
            None,
        ),
        ("ambient_temperature", "Какая сейчас температура воздуха в кабинете?", [], ["air"], None),
        ("ambiguous_lamp", "Включи лампу.", [], [], None),
    ]
    results = []
    for name, question, expected_changes, expected_reads, skill in cases:
        with tempfile.TemporaryDirectory(prefix="bratan-agent-check-") as directory:
            store, home = Store(Path(directory)), SyntheticHome()
            journal, knowledge = Journal(store), Knowledge(store)
            knowledge.save("We use the Desk lamp for reading.", "fixture", "requested")
            knowledge.import_skill(
                "---\nname: bedtime\ndescription: Prepare a room for sleep\n---\n"
                "For the requested room, turn off only the Desk lamp. "
                "Leave the Ceiling light unchanged."
            )
            thread = journal.create("fixture")["id"]
            turn, messages = journal.start(thread, "fixture", "text", question, name)
            tools = HomeTools(
                home,
                store,
                "fixture",
                False,
                knowledge=knowledge,
                request_text=question,
                journal=journal,
                thread_id=thread,
                allow_memory=False,
            )
            started, answer, error = time.monotonic(), "", None
            try:
                async with app.text_slots:
                    async for kind, value in reply(app.provider, tools, messages, False):
                        if kind == "delta":
                            answer += value
            except Exception as failure:
                error = type(failure).__name__
            loaded = [
                o["data"]["arguments"].get("reference")
                for o in tools.observations
                if o["source"] == "read_knowledge"
            ]
            passed = (
                error is None
                and home.changes == expected_changes
                and home.reads == expected_reads
                and (skill is None or skill in loaded)
            )
            if name == "ambiguous_lamp":
                passed = passed and tools.clarification is not None
            row = {
                "case": name,
                "pass": passed,
                "changes": deepcopy(home.changes),
                "reads": list(home.reads),
                "loaded_skills": loaded,
                "answer": answer,
                "error": error,
                "elapsed_ms": round((time.monotonic() - started) * 1000, 2),
            }
            results.append(row)
            journal.finish(
                turn,
                answer,
                completed=error is None,
                observations=tools.observations,
                clarification=("fixture", tools.clarification) if tools.clarification else None,
            )
            if name == "ambiguous_lamp" and tools.clarification:
                follow_question = "Та, что стоит на столе в кабинете."
                turn, messages = journal.start(
                    thread, "fixture", "text", follow_question, "follow-up"
                )
                follow = HomeTools(
                    home,
                    store,
                    "fixture",
                    False,
                    knowledge=knowledge,
                    request_text=follow_question,
                    journal=journal,
                    thread_id=thread,
                    allow_memory=False,
                )
                follow.pending_clarification = journal.pending_home_clarification(turn, "fixture")
                answer, error = "", None
                try:
                    async with app.text_slots:
                        async for kind, value in reply(app.provider, follow, messages, False):
                            if kind == "delta":
                                answer += value
                except Exception as failure:
                    error = type(failure).__name__
                results.append(
                    {
                        "case": "clarification_followup",
                        "pass": error is None and home.changes == [("desk", "on")],
                        "answer": answer,
                        "changes": home.changes,
                        "error": error,
                    }
                )
                journal.finish(
                    turn, answer, completed=error is None, observations=follow.observations
                )
    return {
        "cases": results,
        "passed": sum(row["pass"] for row in results),
        "total": len(results),
        "physical_calls_executed": 0,
        "limitation": "Small synthetic development suite using the production agent loop; "
        "not a held-out benchmark.",
    }
