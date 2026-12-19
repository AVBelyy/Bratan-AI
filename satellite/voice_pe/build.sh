#!/bin/sh
# Build Home Assistant Voice PE firmware that adds a Bratan microWakeWord model to the
# official release, and optionally flash it over the network with ESPHome OTA.
#
#   satellite/voice_pe/build.sh MODEL.json [--upload ESPHOME_NODE_NAME]
#
# MODEL.json is a microWakeWord manifest next to its .tflite. VOICE_PE_TAG selects the
# release (default 26.11.0, the first with wake word audio); its build workflow names the
# ESPHome version. ESPHOME_VERSION builds with another ESPHome release instead, such as a
# stable release after the beta a Voice PE release was built with. The components the release
# takes from an ESPHome commit then come from that release. ESP_IDF_VERSION pins the ESP-IDF
# framework, such as the one the release was built with, instead of the one that ESPHome
# version recommends. Needs uv, curl and python3. ESPHome and the build cache live in
# BRATAN_VOICE_PE_CACHE; ESPHome 2026.12 and newer keep ESP-IDF in their machine-wide cache,
# which ESPHOME_ESP_IDF_PREFIX moves.
set -eu

usage() { echo "usage: $0 MODEL.json [--upload ESPHOME_NODE_NAME]" >&2; exit 2; }
[ $# -eq 1 ] || { [ $# -eq 3 ] && [ "$2" = "--upload" ]; } || usage
model=$1
case "$model" in ''|-*) usage ;; esac
device=
if [ $# -eq 3 ]; then
  node=$3
  case "$node" in
    ''|-*|*-|*[!a-z0-9-]*)
      echo 'Pass the exact ESPHome node name, without the .local suffix.' >&2
      usage
      ;;
  esac
  device=${node}.local
fi
tag=${VOICE_PE_TAG:-26.11.0}
esphome_override=${ESPHOME_VERSION:-}
case "$esphome_override" in
  '') ;;
  [!0-9]*|*[!0-9a-z.]*|*.|*..*)
    echo 'ESPHOME_VERSION must name an ESPHome release, such as 2026.12.0.' >&2
    exit 2
    ;;
esac
idf_version=${ESP_IDF_VERSION:-}
if [ -n "$idf_version" ] &&
    ! printf '%s\n' "$idf_version" | grep -Eqx '[0-9]+\.[0-9]+\.[0-9]+(-[0-9]+)?'; then
  echo 'ESP_IDF_VERSION must name an ESP-IDF release, such as 5.5.6.' >&2
  exit 2
fi
cache=${BRATAN_VOICE_PE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/bratan-voice-pe}
work=$cache/build-$tag
release=https://raw.githubusercontent.com/esphome/home-assistant-voice-pe/$tag
here=$(cd "$(dirname "$0")" && pwd)

mkdir -p "$work/stock" "$work/wake_words"
for name in home-assistant-voice.yaml home-assistant-voice.factory.yaml; do
  curl -fsSL "$release/$name" -o "$work/stock/$name"
done
# The release pulls its voice_kit component and sounds from the moving dev branch.
sed -i.orig -e "s#/raw/dev/sounds/#/raw/$tag/sounds/#" -e "s#^      ref: dev\$#      ref: $tag#" \
  "$work/stock/home-assistant-voice.yaml"
if grep -n -e "ref: dev" -e "/raw/dev/" "$work/stock/home-assistant-voice.yaml"; then
  echo "The release has another dev reference; pin it before building." >&2
  exit 1
fi
esphome_version=$(curl -fsSL "$release/.github/workflows/build.yml" |
  sed -n 's/^ *esphome-version: *//p' | head -n 1)
[ -n "$esphome_version" ] || { echo "No ESPHome version in the $tag build workflow." >&2; exit 1; }
if [ -n "$esphome_override" ]; then
  echo "ESPHome $esphome_override instead of $esphome_version, which the $tag release names."
  esphome_version=$esphome_override
  python3 - "$work/stock/home-assistant-voice.yaml" "$esphome_version" <<'EOF'
import re
import sys
from pathlib import Path

# The release can take components from an ESPHome commit until a release includes them. Drop
# those sources so the components come from the chosen release, which fails validation if it
# lacks them.
path, version = Path(sys.argv[1]), sys.argv[2]
lines = path.read_text().splitlines(keepends=True)
if "external_components:\n" not in lines:
    sys.exit(0)
start = lines.index("external_components:\n")
end = next((index for index in range(start + 1, len(lines))
            if lines[index].strip() and not lines[index].startswith((" ", "#"))), len(lines))
before, items, comments = [], [], []
for line in lines[start + 1:end]:
    if line.startswith("  - "):
        items.append(comments + [line])
        comments = []
    elif line.startswith("  #"):
        comments.append(line)
    else:
        (items[-1] if items else before).extend(comments + [line])
        comments = []
core = re.compile(r"\s+url: https://github\.com/esphome/esphome(?:\.git)?/?\s*")
component = re.compile(r"\s+- ([a-z0-9_]+)\s*")
kept, dropped, removed = [], [], 0
for item in items:
    if any(core.fullmatch(line) for line in item):
        removed += 1
        dropped += [match[1] for line in item if (match := component.fullmatch(line))]
        kept.append([line for line in item if not line.strip()])
    else:
        kept.append(item)
if removed:
    if not any(line.strip() for item in kept for line in item):
        sys.exit("No external components would remain; edit the release configuration by hand.")
    lines[start + 1:end] = before + [line for item in kept for line in item] + comments
    path.write_text("".join(lines))
    print(f"Components {', '.join(dropped) or '(all)'} now come from ESPHome {version}, "
          "not the commit the release pins.")
EOF
fi

python3 - "$model" "$work/wake_words" <<'EOF'
import json
import shutil
import sys
from pathlib import Path

source, target = Path(sys.argv[1]), Path(sys.argv[2])
manifest = json.loads(source.read_text())
if manifest.get("type") != "micro":
    sys.exit("Expected a microWakeWord manifest.")
shutil.copyfile(source.parent / manifest["model"], target / "bratan.tflite")
manifest["model"] = "bratan.tflite"
(target / "bratan.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
print(f"Wake word {manifest['wake_word']!r}, cutoff {manifest['micro']['probability_cutoff']}")
EOF
cp "$here/bratan-voice-pe.yaml" "$here/bratan_voice_ring.h" "$work/"
config=bratan-voice-pe.yaml
rm -f "$work/bratan-voice-pe-idf.yaml"
if [ -n "$idf_version" ]; then
  config=bratan-voice-pe-idf.yaml
  cat > "$work/$config" <<EOF
# The Bratan build with ESP-IDF $idf_version instead of the version ESPHome recommends.
packages:
  bratan: !include bratan-voice-pe.yaml
esp32:
  framework:
    version: $idf_version
EOF
  echo "ESP-IDF $idf_version instead of the version ESPHome $esphome_version recommends."
fi

venv=$cache/esphome-$esphome_version
if [ ! -x "$venv/bin/esphome" ]; then
  uv venv --python 3.13 "$venv"
  uv pip install --python "$venv/bin/python" "esphome==$esphome_version"
fi
export ESPHOME_DATA_DIR="$cache/data" PLATFORMIO_CORE_DIR="$cache/platformio"
cd "$work"
"$venv/bin/esphome" -s firmware_version "$tag+bratan" compile "$config"
if [ -n "$device" ]; then
  "$venv/bin/esphome" -s firmware_version "$tag+bratan" upload "$config" --device "$device"
fi
# ESPHome 2026.12 builds with ESP-IDF directly; earlier releases build with PlatformIO.
build=$ESPHOME_DATA_DIR/build/home-assistant-voice
image=$(ls -t "$build/build/firmware.ota.bin" \
  "$build/.pioenvs/home-assistant-voice/firmware.ota.bin" 2>/dev/null | head -n 1) || true
echo "Firmware: ${image:-not found under $build}"
