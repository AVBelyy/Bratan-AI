"""The clarity of a wake word as the Bratan Voice PE firmware measures it, against the app's own."""

import re
import shutil
import subprocess
from array import array
from math import isnan
from pathlib import Path
from random import Random

import pytest
from bratan_ai.voice_session import WAKE_WORD_MS
from bratan_ai.wake_check import frame_levels, rise, samples, wake_levels

FIRMWARE = Path(__file__).resolve().parents[1] / "satellite/voice_pe"
MAIN = """#include "bratan_wake_clarity.h"
#include <cstdio>
#include <iostream>
#include <iterator>
#include <string>

int main(int, char **argv) {
  const std::vector<uint8_t> audio((std::istreambuf_iterator<char>(std::cin)), {});
  const size_t chunk = std::stoul(argv[1]);
  for (size_t at = 0; at < audio.size(); at += chunk) {
    const size_t end = std::min(at + chunk, audio.size());
    bratan::wake_clarity.add({audio.begin() + at, audio.begin() + end});
  }
  std::printf("%.3f", bratan::wake_clarity.value());
}
"""


@pytest.fixture(scope="module")
def device(tmp_path_factory):
    """The firmware's measure, compiled for this machine: what it says after hearing `raw`."""
    folder = tmp_path_factory.mktemp("clarity")

    def compiled(source, name) -> subprocess.CompletedProcess:
        (folder / f"{name}.cpp").write_text(source)
        result = subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-O1",
                                 f"-I{FIRMWARE}", f"{name}.cpp", "-o", name], cwd=folder,
                                capture_output=True, text=True, check=False)
        return result

    if shutil.which("c++") is None or compiled("#include <vector>\nint main() {}\n",
                                               "probe").returncode:
        pytest.skip("needs a C++ compiler with its standard library")
    result = compiled(MAIN, "clarity")
    assert not result.returncode, result.stderr

    def hear(raw: array, chunk=2048) -> float:
        result = subprocess.run([str(folder / "clarity"), str(chunk)], input=raw.tobytes(),
                                capture_output=True, check=True)
        return float(result.stdout)

    return hear


def microphone(channel, other=0) -> array:
    """The microphone's 32-bit samples: something else on the first channel, `channel`, before the
    gain of 16 that the wake word audio has, on the second."""
    raw = array("i", bytes(8 * len(channel)))
    raw[0::2] = array("i", [other]) * len(channel)
    raw[1::2] = array("i", channel)
    return raw


def app_clarity(channel) -> float:
    """What the app measures in the channel as the device sends it: louder by its gain, in 16
    bits, cut at full scale."""
    sent = array("h", (max(-32768, min(32767, (value * 16 + 0x8000) >> 16)) for value in channel))
    return rise(wake_levels(frame_levels(sent.tobytes())))


def speech(seconds, *, quiet=300_000, loud=30_000_000, seed=1) -> list:
    """Noise at the background's level, and louder in half-second words."""
    random, limit = Random(seed), 2**31 - 1
    return [max(-limit, min(limit, round(random.gauss(0, loud if at % 16_000 > 9_000 else quiet))))
            for at in range(round(seconds * 16_000))]


@pytest.mark.parametrize("channel", [
    speech(2), speech(2, quiet=20_000, loud=400_000),  # a quiet room, a word from afar
    speech(2, loud=900_000_000),  # so loud that the gain cuts it off
    [0] * 32_000,  # muted
])
@pytest.mark.parametrize("chunk", [2048, 4096, 1000])
def test_the_device_measures_a_word_as_the_app_does(device, channel, chunk):
    assert device(microphone(channel, other=2**30), chunk) == pytest.approx(
        app_clarity(channel), abs=0.02)


def test_only_the_last_two_seconds_count(device):
    word = speech(2, seed=2)
    before = speech(3.4, quiet=5_000_000, loud=5_000_000)
    assert device(microphone(before + word)) == pytest.approx(app_clarity(word), abs=0.02)


def test_a_device_that_just_started_says_nothing(device):
    assert isnan(device(microphone(speech(1.9))))


def test_the_window_is_the_audio_that_the_device_sends():
    header = (FIRMWARE / "bratan_wake_clarity.h").read_text()
    overlay = (FIRMWARE / "bratan-voice-pe.yaml").read_text()
    [window] = re.findall(r"WINDOW_MS = (\d+);", header)
    assert re.findall(r"buffer_duration: (\d+)ms", overlay) == [window] == [str(WAKE_WORD_MS)]
    assert samples(b"\x01\x00") == array("h", [1])
