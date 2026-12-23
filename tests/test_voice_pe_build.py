"""Voice PE firmware build script: release pinning and the ESPHome version it builds with."""

import json
import os
import re
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "satellite/voice_pe/build.sh"
COMPONENTS = """external_components:
  - source:
      type: git
      url: https://github.com/esphome/home-assistant-voice-pe
      ref: dev
    components:
      - voice_kit
    refresh: 0s
  # Wake word audio (esphome/esphome#21885) until an ESPHome release includes it
  - source:
      type: git
      url: https://github.com/esphome/esphome
      ref: 92723c905c72b39a60a56bfc3f110284f0a72e6c
    components:
      - api
      - micro_wake_word
      - voice_assistant

audio_dac:
  - platform: aic3204
"""
RELEASE = f"""esphome:
  name: home-assistant-voice
  min_version: 2026.9.0

{COMPONENTS}
file: https://github.com/esphome/home-assistant-voice-pe/raw/dev/sounds/wake_word_triggered.flac
"""
WORKFLOW = """jobs:
  build:
    with:
      esphome-version: 2026.11.0b4
  later:
    with:
      esphome-version: 2099.1.0
"""
CURL = """#!/bin/sh
out=
url=
while [ $# -gt 0 ]; do
  case "$1" in
    -o) out=$2; shift ;;
    *://*) url=$1 ;;
  esac
  shift
done
file="$FIXTURES/$(basename "$url")"
[ -f "$file" ] || exit 22
if [ -n "$out" ]; then cp "$file" "$out"; else cat "$file"; fi
"""
UV = """#!/bin/sh
case "$1" in
  venv)
    mkdir -p "$4/bin"
    cat > "$4/bin/esphome" <<'EOF'
#!/bin/sh
echo "$@" >> "$FIXTURES/esphome-calls"
cp stock/home-assistant-voice.yaml "$FIXTURES/compiled.yaml"
EOF
    chmod +x "$4/bin/esphome"
    ;;
  pip) echo "$@" >> "$FIXTURES/installs" ;;
esac
"""


@pytest.fixture
def build(tmp_path):
    fixtures, tools = tmp_path / "fixtures", tmp_path / "bin"
    fixtures.mkdir()
    tools.mkdir()
    (fixtures / "home-assistant-voice.yaml").write_text(RELEASE)
    (fixtures / "home-assistant-voice.factory.yaml").write_text("packages: {}\n")
    (fixtures / "build.yml").write_text(WORKFLOW)
    for name, body in (("curl", CURL), ("uv", UV)):
        (tools / name).write_text(body)
        (tools / name).chmod(0o755)
    model = tmp_path / "model" / "ey_bratan.json"
    model.parent.mkdir()
    (model.parent / "ey_bratan.tflite").write_bytes(b"model")
    model.write_text(json.dumps({"type": "micro", "model": "ey_bratan.tflite",
                                 "wake_word": "Эй Братан", "micro": {"probability_cutoff": 0.32}}))

    def run(**variables):
        env = {key: value for key, value in os.environ.items() if key != "ESPHOME_VERSION"}
        env.update(PATH=f"{tools}{os.pathsep}{os.environ['PATH']}", FIXTURES=str(fixtures),
                   BRATAN_VOICE_PE_CACHE=str(tmp_path / "cache"), VOICE_PE_TAG="26.11.0",
                   **variables)
        result = subprocess.run(["sh", str(SCRIPT), str(model)], env=env, capture_output=True,
                                text=True, timeout=60, check=False)
        return result, fixtures

    return run


def read(fixtures, name):
    return (fixtures / name).read_text()


def test_the_release_builds_with_the_esphome_version_its_workflow_names_first(build):
    result, fixtures = build()
    assert result.returncode == 0, result.stderr
    assert read(fixtures, "installs").split()[-1] == "esphome==2026.11.0b4"
    compiled = read(fixtures, "compiled.yaml")
    assert "url: https://github.com/esphome/esphome\n" in compiled  # the pinned commit stays
    assert "ref: dev" not in compiled and "/raw/26.11.0/sounds/" in compiled
    assert read(fixtures, "esphome-calls") == (
        "-s firmware_version 26.11.0+bratan compile bratan-voice-pe.yaml\n")


def test_the_build_has_every_header_that_the_firmware_includes(build, tmp_path):
    result, _ = build()
    assert result.returncode == 0, result.stderr
    overlay = SCRIPT.with_name("bratan-voice-pe.yaml").read_text()
    headers = re.findall(r"^    - (\w+\.h)$", overlay, re.MULTILINE)
    assert len(headers) == 2
    for name in headers:
        assert (tmp_path / "cache/build-26.11.0" / name).read_text() == SCRIPT.with_name(
            name).read_text()


def test_another_esphome_release_replaces_the_components_pinned_to_a_commit(build):
    result, fixtures = build(ESPHOME_VERSION="2026.12.0")
    assert result.returncode == 0, result.stderr
    assert read(fixtures, "installs").split()[-1] == "esphome==2026.12.0"
    assert ("Components api, micro_wake_word, voice_assistant now come from ESPHome 2026.12.0"
            in result.stdout)
    assert """external_components:
  - source:
      type: git
      url: https://github.com/esphome/home-assistant-voice-pe
      ref: 26.11.0
    components:
      - voice_kit
    refresh: 0s

audio_dac:
""" in read(fixtures, "compiled.yaml")


@pytest.mark.parametrize("version", ["latest", "2026.12.0; true", "2026..1", "2026.12."])
def test_the_esphome_version_must_name_a_release(build, version):
    result, fixtures = build(ESPHOME_VERSION=version)
    assert result.returncode == 2 and "ESPHOME_VERSION" in result.stderr
    assert not (fixtures / "installs").exists()


def test_an_esp_idf_version_is_pinned_in_a_package_override(build, tmp_path):
    result, fixtures = build(ESPHOME_VERSION="2026.12.1", ESP_IDF_VERSION="5.5.6")
    assert result.returncode == 0, result.stderr
    assert "ESP-IDF 5.5.6 instead of the version ESPHome 2026.12.1 recommends." in result.stdout
    assert read(fixtures, "esphome-calls") == (
        "-s firmware_version 26.11.0+bratan compile bratan-voice-pe-idf.yaml\n")
    override = (tmp_path / "cache/build-26.11.0/bratan-voice-pe-idf.yaml").read_text()
    assert "  bratan: !include bratan-voice-pe.yaml\n" in override
    assert override.endswith("esp32:\n  framework:\n    version: 5.5.6\n")
    # Without the variable the next build uses ESPHome's own choice again.
    result, fixtures = build(ESPHOME_VERSION="2026.12.1")
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "cache/build-26.11.0/bratan-voice-pe-idf.yaml").exists()
    assert read(fixtures, "esphome-calls").splitlines()[-1].endswith(" bratan-voice-pe.yaml")


@pytest.mark.parametrize("version", ["6.1", "v5.5.6", "5.5.6; true", "latest"])
def test_the_esp_idf_version_must_name_a_release(build, version):
    result, fixtures = build(ESP_IDF_VERSION=version)
    assert result.returncode == 2 and "ESP_IDF_VERSION" in result.stderr
    assert not (fixtures / "installs").exists()
