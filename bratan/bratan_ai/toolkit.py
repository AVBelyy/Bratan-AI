"""What agent tools are made of: the JSON schemas the model sees and the Tool record.

Each feature declares its own tools (setup.py, reminders.py, history.py, tools.py); tools.py
puts them in the one order every request lists them in.
"""

from dataclasses import dataclass, field


def object_schema(properties: dict, required: list | None = None) -> dict:
    """A strict object: every property required unless listed otherwise, no others allowed."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties) if required is None else required,
        "additionalProperties": False,
    }


def function(name: str, description: str, properties: dict, *, required=None) -> dict:
    """A strict function tool definition for the Responses API."""
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": object_schema(properties, required),
        "strict": True,
    }


def enum(*values: str) -> dict:
    return {"type": "string", "enum": list(values)}


STRING = {"type": "string"}
NULL_STRING = {"type": ["string", "null"]}
OFFSET = {"type": ["integer", "null"], "minimum": 0}
OBJECT = {"type": "object"}
# What a speaker says while a lookup runs (Tool.aside).
ASIDE = {**NULL_STRING, "description": "In a voice conversation, what you say while the search "
         "runs: three to six words in the user's language that name what you are looking up. "
         "Null in a text chat."}


@dataclass(frozen=True)
class Tool:
    """An agent tool: the schema the model sees, and what the backend needs to know of it.

    HomeTools runs it with its method of the same name."""

    definition: dict
    # Changes the home, its setup, memories or reminders. These wait for a confirmed voice
    # turn and run one at a time; other tools are reads that may run in parallel.
    writes: bool = False
    # What a turn must have for the tool to be offered at all (HomeTools.capabilities).
    requires: tuple[str, ...] = ()
    # A lookup that takes seconds: a speaker says its `spoken` argument meanwhile.
    aside: bool = False
    output: dict = field(default_factory=lambda: OBJECT)  # Result schema for Settings → Tools.

    @property
    def name(self) -> str:
        return self.definition["name"]


def names(tools, *, writes: bool | None = None) -> frozenset[str]:
    return frozenset(tool.name for tool in tools if writes is None or tool.writes == writes)
