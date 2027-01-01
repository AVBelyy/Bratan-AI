"""The app's options from Home Assistant: defaults, validation and config.yaml agree."""

import logging
import re
import shlex
import subprocess
from datetime import timedelta
from pathlib import Path

from bratan_ai.options import Options
from bratan_ai.store import BACKING_UP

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
                            if value.isdigit()},
                         **{name: float(value) for name, value in options.items()
                            if re.fullmatch(r"[0-9]+\.[0-9]+", value)}}) == defaults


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



def test_each_wake_word_judge_has_a_mode_and_a_threshold(caplog):
    chosen = Options.load({"wake_check_speech": "enforce", "wake_check_speech_threshold": 0.7,
                           "wake_check_peak_threshold": 1, "wake_clip_ttl": "7d",
                           "wake_check_oww": "enforce"})  # A removed option is ignored.
    assert (chosen.wake_check_speech, chosen.wake_check_speech_threshold) == ("enforce", 0.7)
    assert chosen.wake_check_peak_threshold == 1.0 and chosen.wake_clip_ttl == timedelta(days=7)
    assert chosen.wake_check_peak == "shadow"
    with caplog.at_level(logging.WARNING):
        kept = Options.load({"wake_check_speech": "on", "wake_check_speech_threshold": 1.5,
                             "wake_check_peak_threshold": True, "wake_clip_ttl": "0d"})
    assert kept == Options()
    assert caplog.text.count("is invalid") == 4


def test_a_backup_is_marked_where_the_app_looks_for_it(tmp_path):
    mark = tmp_path / "mark"
    text = CONFIG.read_text().replace(str(BACKING_UP), str(mark))
    for moment, marked in (("pre", True), ("post", False)):
        # As the Supervisor runs them: without a shell.
        command = re.search(rf"^backup_{moment}: (.+)$", text, re.MULTILINE).group(1)
        subprocess.run(shlex.split(command), check=True)
        assert mark.exists() is marked
