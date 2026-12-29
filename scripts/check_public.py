#!/usr/bin/env python3
"""Catch common installation artifacts and credentials before they enter Git."""

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
from collections.abc import Iterator
from pathlib import PurePosixPath

RUNTIME_NAMES = {"options.json", "configuration.yaml", "secrets.yaml",
                 "install.toml", "inventory.toml", "openai.enc"}
RUNTIME_DIRS = {".local", ".storage", "data", "config", "secrets"}
RUNTIME_FILE = re.compile(r"\.(?:db|sqlite\d*|pem|key|log|zip|tar)(?:[-.].*)?$", re.I)
CONTENT_RULES = {
    "private hostname": r"\b(?:[\w-]+\.)+(?:ts\.net|local|lan|internal)\b",
    "OpenAI project key": r"\bsk-(?:proj-|svcacct-)?[a-zA-Z0-9_-]{20,}\b",
    "GitHub credential": r"\b(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}\b",
    "private key material": r"-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----",
    "JWT credential": r"\beyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b",
    "literal IP address": (
        r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
    ),
}
RULES = {message: re.compile(pattern) for message, pattern in CONTENT_RULES.items()}
# Checked wherever they stand before a dot, also inside a longer name.
STRICT_TYPES = "binary_sensor camera input_boolean light lock media_player sensor switch".split()
# Modules and attributes share these names, so they count at the start of a name or after "states.".
OTHER_TYPES = """
    ai_task air_quality alarm_control_panel assist_satellite automation button calendar climate
    cover date datetime device_tracker event fan geo_location humidifier image input_button
    input_datetime input_number input_select input_text lawn_mower notify number person remote scene
    script select siren text time todo update vacuum valve water_heater weather
""".split()
# In a web page's code these are tags and variables.
WEB_WORDS = {"button", "date", "event", "image", "number", "script", "select", "text", "time"}
WEB_FILES = {".cjs", ".css", ".html", ".js"}


def entity_id(others: list[str]) -> re.Pattern:
    return re.compile(rf"(?:\b(?:{'|'.join(STRICT_TYPES)})|(?:(?<![\w.])|(?<=\bstates\.))"
                      rf"(?:{'|'.join(others)}))\.[a-z0-9_]+\b")


ENTITY_ID = entity_id(OTHER_TYPES)
WEB_ENTITY_ID = entity_id([kind for kind in OTHER_TYPES if kind not in WEB_WORDS])
FIXTURE_ENTITY = re.compile(r"[a-z_]+\.example(?:_[a-z0-9_]+)?\Z")
# Made-up names in the tests, the prefix of every phone's notification service, a trigger, and what
# Mistral's speech is sent.
FIXTURES = {
    "assist_satellite.bedroom", "assist_satellite.kitchen_speaker", "assist_satellite.study",
    "assist_satellite.study_speaker", "assist_satellite.unknown", "automation.other",
    "device_tracker.alex_gps", "device_tracker.alex_phone", "device_tracker.kim_watch",
    "device_tracker.sams_tablet", "event.received", "input_text.append", "input_text.end",
    "input_text.flush", "notify.alex_phone", "notify.mobile_app_", "notify.sams_tablet",
    "person.alex", "person.kim", "person.lee", "person.sam",
}
# An old version of tests/test_discovery.py, from before the check knew shades and selects.
REVIEWED_BLOBS = {"3a590da14110c991dc0323813fb819be3d60645d"}
ESPHOME_ACTION = re.compile(
    r"(?m)^[ \t]*(?:-[ \t]+)?(?:light\.(?:turn_on|turn_off|is_on)|script\.(?:execute|stop))"
    r"(?=[ \t]*:)"
)
# The files that have held the ingress peer constant: --history checks the older commits too.
INGRESS_PEER_FILES = {"bratan/bratan_ai/runtime.py", "bratan/bratan_ai/web.py"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args])


def source_errors(path: str, source: bytes) -> set[str]:
    entry = PurePosixPath(path)
    if (
        RUNTIME_FILE.search(entry.name)
        or entry.name.lower() in RUNTIME_NAMES
        or entry.name.startswith(".env")
        or RUNTIME_DIRS.intersection(entry.parts[:-1])
    ):
        return {"installation data path"}
    try:
        contents = source.decode("utf-8")
    except UnicodeDecodeError:
        return {"binary file requires review"}
    if path in INGRESS_PEER_FILES:
        # The published, fixed HA Supervisor ingress peer is the same for every install.
        ingress_peer = ".".join(("172", "30", "32", "2"))
        contents = contents.replace(f'SUPERVISOR_PEER = "{ingress_peer}"', "")
    if path == "bratan/bratan_ai/static/vendor/echarts-6.1.0.min.js":
        # The vendored ZRender bundle reads the local flag on its text config object.
        contents = contents.replace("this.textConfig,i=n." "local,r=e.innerTransformable",
                                    'this.textConfig,i=n["local"],r=e.innerTransformable', 1)
    violations = {message for message, pattern in RULES.items() if pattern.search(contents)}
    literal_contents = contents
    if entry.suffix == ".py":
        try:
            # Attribute access is code, not a literal HA identifier.
            tree = ast.parse(contents)
        except SyntaxError:
            violations.add("invalid Python source requires review")
        else:
            literal_contents = "\n".join(
                node.value.decode("utf-8", errors="replace")
                if isinstance(node.value, bytes) else node.value
                for node in ast.walk(tree) if isinstance(node, ast.Constant)
                and isinstance(node.value, (str, bytes))
            )
            tokens = tokenize.generate_tokens(io.StringIO(contents).readline)
            comments = (token.string for token in tokens if token.type == tokenize.COMMENT)
            literal_contents += "\n" + "\n".join(comments)
    if entry.parts[:2] == ("satellite", "voice_pe") and entry.suffix == ".yaml":
        # These YAML keys are ESPHome actions and conditions, never Home Assistant entity IDs.
        literal_contents = ESPHOME_ACTION.sub("", literal_contents)
    web = entry.suffix in WEB_FILES or "vendor" in entry.parts
    names = (WEB_ENTITY_ID if web else ENTITY_ID).findall(literal_contents)
    if any(name not in FIXTURES and not FIXTURE_ENTITY.fullmatch(name) for name in names):
        violations.add("literal HA entity ID")
    return violations


def versions(history: bool) -> dict[tuple[str, str], str]:
    """Each version of each file once: its path and blob, and the newest commit that has it."""
    found = {}
    if not history:
        for row in git("ls-files", "-s", "-z").decode().split("\0")[:-1]:
            details, path = row.split("\t", 1)
            found[path, details.split()[1]] = ""
        return found
    for ref in git("rev-list", "--all").decode().split():
        for row in git("ls-tree", "-r", "-z", ref).decode().split("\0")[:-1]:
            details, path = row.split("\t", 1)
            found.setdefault((path, details.split()[2]), ref[:12])
    return found


def sources(found: dict[tuple[str, str], str]) -> Iterator[tuple[str, str, str, bytes]]:
    """Path, blob, commit and contents of these versions, read by one git process."""
    output = subprocess.run(
        ["git", "cat-file", "--batch"], input="\n".join(blob for _, blob in found).encode(),
        stdout=subprocess.PIPE, check=True).stdout
    start = 0
    for (path, blob), ref in found.items():
        header = output.index(b"\n", start)
        size = int(output[start:header].split()[2])
        yield path, blob, ref, output[header + 1:header + 1 + size]
        start = header + size + 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true", help="Check all reachable commits.")
    args = parser.parse_args()
    violations = {
        (ref, path, message)
        for path, blob, ref, source in sources(versions(args.history)) if blob not in REVIEWED_BLOBS
        for message in source_errors(path, source)
    }
    for ref, path, error in sorted(violations):
        print(f"{ref + ' ' if ref else ''}{path}: {error}", file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
