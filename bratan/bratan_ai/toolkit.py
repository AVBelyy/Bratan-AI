"""What agent tools are made of: the JSON schemas the model sees and the Tool record.

Each feature declares its own tools (setup.py, reminders.py, history.py, tools.py); tools.py
puts them in the one order every request lists them in.
"""

from dataclasses import dataclass, field

from .controls import ACTIONS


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
HANDLES = {"type": ["array", "null"], "items": {"type": "string"}, "minItems": 1,
           "maxItems": 32}
CHANGES = {
    "type": "array",
    "minItems": 1,
    "maxItems": 8,
    "items": object_schema({
        "targets": HANDLES,
        "action": enum(*ACTIONS),
        "value": {"type": ["number", "string", "null"]},
    }),
}
# What an answer at a later moment has to see.
CAMERAS = {"type": "array", "items": STRING, "maxItems": 4,
           "description": "The handles of the cameras that you have to look through for that "
           "answer, else []. You get a new frame from each at that moment: request none now."}
# What a speaker says while a lookup runs (Tool.aside).
ASIDE = {**NULL_STRING, "description": "In a voice conversation, what you say while the search "
         "runs: three to six words in the user's language that name what you are looking up. "
         "Null in a text chat."}
# What a public search is told about the words it is made from.
TRANSCRIPT = ("The request may be a speech transcript with errors: fix those whose meaning is "
              "clear from context, leave anything else as it is, and add nothing of your own.")


# The purpose of the public searches (Tool.purpose).
LOOKUP = ("a fact about the outside world to look up, such as news, people, companies, products, "
          "prices or events")


@dataclass(frozen=True)
class Tool:
    """An agent tool: the schema the model sees, and what the backend needs to know of it.

    HomeTools runs it with its method of the same name."""

    definition: dict
    # Changes the home, its setup, memories, reminders or promises. These wait for a confirmed
    # voice turn and run one at a time; other tools are reads that may run in parallel.
    writes: bool = False
    # What a turn must have for the tool to be offered at all (HomeTools.capabilities).
    requires: tuple[str, ...] = ()
    # Listed in requests only while the turn has all of that. The other tools are always listed,
    # so that the cached prompt stays the same.
    optional: bool = False
    # Whether it works until Settings → Prompt and tools says otherwise.
    on: bool = True
    # Asks a public service: runs alone, without waiting for a confirmed voice turn or for devices.
    public: bool = False
    # A lookup that takes seconds: a speaker says its `spoken` argument meanwhile.
    aside: bool = False
    # Its text is the whole reply, which the model neither sees nor continues (assistant.reply).
    final: bool = False
    # What a request needs it for, as selection.py asks about it, in words that go on after "Is
    # this necessary to do what the user asks: ". Tools with the same purpose come together.
    purpose: str = ""
    brings: tuple[str, ...] = ()  # Other tools that its rules send the agent to.
    # Whether it is about devices, and so needs their rows of the catalog.
    home: bool = False
    output: dict = field(default_factory=lambda: OBJECT)  # Result schema for Settings → Tools.

    @property
    def name(self) -> str:
        return self.definition["name"]


def names(tools, **facts) -> frozenset[str]:
    """The names of the tools with these facts, such as writes=True."""
    return frozenset(tool.name for tool in tools
                     if all(getattr(tool, fact) == value for fact, value in facts.items()))
