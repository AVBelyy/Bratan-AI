#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace bratan {

// How clearly this speaker heard a wake word: how far the word rose over the background on the
// microphone channel without automatic gain control, in dB. Bratan measures the wake word audio the
// same way (wake_levels in wake_check.py), but that audio can be held up on its way.
class WakeClarity {
 public:
  static constexpr uint32_t WINDOW_MS = 2000;  // The wake word audio's buffer_duration.

  // The microphone's task: 32-bit samples at 16 kHz, the two channels interleaved.
  void add(const std::vector<uint8_t> &data) {
    constexpr size_t SAMPLE = sizeof(int32_t);
    for (size_t at = SAMPLE; at + SAMPLE <= data.size(); at += 2 * SAMPLE) {
      int32_t raw;
      std::memcpy(&raw, &data[at], SAMPLE);
      // The gain and the 16 bits of the wake word audio.
      const int64_t sample =
          std::clamp<int64_t>((int64_t{raw} * GAIN + 0x8000) >> 16, INT16_MIN, INT16_MAX);
      energy_ += sample * sample;
      if (++samples_ == FRAME_SAMPLES) {
        const uint32_t frame = frames_.load(std::memory_order_relaxed);
        powers_[frame % FRAMES].store(static_cast<float>(energy_) / FRAME_SAMPLES,
                                      std::memory_order_relaxed);
        frames_.store(frame + 1, std::memory_order_release);
        energy_ = 0;
        samples_ = 0;
      }
    }
  }

  // The main loop, right after a detection; NAN until there is a whole window of audio.
  float value() const {
    if (frames_.load(std::memory_order_acquire) < FRAMES)
      return NAN;
    std::array<float, FRAMES> powers;
    std::transform(powers_.begin(), powers_.end(), powers.begin(),
                   [](const std::atomic<float> &power) { return power.load(std::memory_order_relaxed); });
    std::sort(powers.begin(), powers.end());
    return percentile(powers, 90) - percentile(powers, 10);
  }

 private:
  static constexpr int GAIN = 16;  // The stock voice_assistant's gain_factor for this channel.
  static constexpr uint32_t FRAME_SAMPLES = 320;  // 20 ms
  static constexpr uint32_t FRAMES = WINDOW_MS / 20;

  static float level(float power) { return 20.0f * std::log10(std::sqrt(power) / 32768.0f + 1e-9f); }

  // Between the closest ranks, as numpy does it.
  static float percentile(const std::array<float, FRAMES> &sorted, int percent) {
    const float position = (FRAMES - 1) * percent / 100.0f;
    const auto low = static_cast<size_t>(position);
    const float below = level(sorted[low]);
    return below + (level(sorted[low + 1]) - below) * (position - low);
  }

  uint64_t energy_{0};
  uint32_t samples_{0};
  std::array<std::atomic<float>, FRAMES> powers_{};
  std::atomic<uint32_t> frames_{0};
};

inline WakeClarity wake_clarity;

}  // namespace bratan
