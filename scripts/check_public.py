#!/usr/bin/env python3
"""Catch common installation artifacts and credentials before they enter Git."""

import argparse
import ast
import io
import re
import subprocess
import sys
import tokenize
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
ENTITY_ID = re.compile(
    r"\b(?:sensor|binary_sensor|light|switch|camera|lock|input_boolean|media_player)\.[a-z0-9_]+\b"
)
FIXTURE_ENTITY = re.compile(r"[a-z_]+\.example(?:_[a-z0-9_]+)?\Z")
ESPHOME_LIGHT_ACTION = re.compile(
    r"(?m)^[ \t]*(?:-[ \t]+)?light\.(?:turn_on|turn_off|is_on)(?=[ \t]*:)"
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
        literal_contents = ESPHOME_LIGHT_ACTION.sub("", literal_contents)
    if any(not FIXTURE_ENTITY.fullmatch(value) for value in ENTITY_ID.findall(literal_contents)):
        violations.add("literal HA entity ID")
    return violations


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", action="store_true", help="Check all reachable commits.")
    args = parser.parse_args()
    refs = git("rev-list", "--all").decode().splitlines() if args.history else [""]
    violations = set()
    for ref in refs:
        names = git("ls-tree", "-r", "-z", "--name-only", ref) if ref else git("ls-files", "-z")
        for path in names.decode().split("\0"):
            if not path:
                continue
            for message in source_errors(path, git("show", f"{ref}:{path}")):
                violations.add((ref[:12], path, message))
    for ref, path, error in sorted(violations):
        print(f"{ref + ' ' if ref else ''}{path}: {error}", file=sys.stderr)
    return int(bool(violations))


if __name__ == "__main__":
    raise SystemExit(main())
