"""Bratan works in any language: outside the tests, its only Cyrillic text is the name."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CYRILLIC_WORD = re.compile("[\u0400-\u04ff]+")
NAME = "Братан"


def test_the_name_is_the_only_cyrillic_text_outside_the_tests():
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    ).stdout.split("\0")
    found = []
    for name in listed:
        if (not name or name.startswith("tests/") or "/vendor/" in name
                or not (ROOT / name).is_file()):
            continue
        try:
            lines = (ROOT / name).read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        found += [f"{name}:{number}: {line.strip()}" for number, line in enumerate(lines, 1)
                  if any(word != NAME for word in CYRILLIC_WORD.findall(line))]
    assert not found, "\n".join(found)
