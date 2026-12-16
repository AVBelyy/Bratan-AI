"""The app's options from Home Assistant: defaults, validation and config.yaml agree."""

import logging
import re
from datetime import timedelta
from pathlib import Path

from bratan_ai.options import Options

CONFIG = Path(__file__).parents[1] / "bratan" / "config.yaml"


def section(name: str) -> dict[str, str]:
    """One top-level mapping of config.yaml (flat `key: value` lines)."""
    text = CONFIG.read_text()
    block = re.search(rf"^{name}:\n((?:  .*\n)+)", text, re.MULTILINE).group(1)
    return dict(line.strip().split(": ", 1) for line in block.splitlines())


def test_config_yaml_offers_every_option_with_the_app_default():
    defaults, options, schema = Options(), section("options"), section("schema")
    assert options.keys() == schema.keys() == set(Options.__dataclass_fields__)
    assert Options.load({**options, "satellite_listener": options["satellite_listener"] == "true",
                         **{name: int(value) for name, value in options.items()
                            if value.isdigit()}}) == defaults


def test_valid_options_apply_and_invalid_ones_keep_their_default(caplog):
    chosen = Options.load({"trace_ttl": "12h", "usage_ttl": "400d", "snooze_minutes": 15,
                           "satellite_listener": True, "unknown": 1})
    assert (chosen.trace_ttl, chosen.usage_ttl) == (timedelta(hours=12), timedelta(days=400))
    assert chosen.snooze_minutes == 15 and chosen.satellite_listener
    with caplog.at_level(logging.WARNING):
        kept = Options.load({"usage_ttl": "7d", "conversation_ttl": "soon",
                             "reply_speech_seconds": 5000, "tentative_pause_ms": True,
                             "answer_timeout_seconds": "25"})
    assert kept == Options()
    assert caplog.text.count("is invalid") == 5

