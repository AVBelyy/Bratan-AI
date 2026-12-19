#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace bratan {

enum class RingPhase { idle, waiting, listening, thinking, synthesizing, replying };

class VoiceRing {
 public:
  static constexpr int LEDS = 12;

  void reset(uint32_t now) {
    phase_ = RingPhase::idle;
    started_ = last_frame_ = now;
    position_ = last_speed_ = 0.0f;
    from_ = {};
  }

  std::array<float, LEDS> frame(uint32_t now, RingPhase phase, float idle_level) {
    if (phase != phase_) {
      from_ = parameters(now - started_);
      phase_ = phase;
      started_ = now;
    }
    const auto visual = parameters(now - started_);
    const auto elapsed = std::min(now - last_frame_, uint32_t{50});
    position_ = wrap(position_ + (last_speed_ + visual.speed) * elapsed / 2000.0f);
    last_frame_ = now;
    last_speed_ = visual.speed;

    std::array<float, LEDS> levels;
    float energy = 0.0f;
    for (int pixel = 0; pixel < LEDS; ++pixel) {
      const float angle = static_cast<float>(pixel) / LEDS;
      const float forward = trail(position_ - angle);
      const float reverse = trail(angle - position_);
      const float spin = lerp(forward, reverse, visual.reverse);
      levels[pixel] = lerp(spin, arc(angle, position_ - START_FILL, visual.fill), visual.arc);
      energy += levels[pixel] * levels[pixel];
    }

    // Use the listening ring's peak and limit the total light to its two three-pixel trails.
    // A wider arc reads as progress without flooding the room when the ring closes.
    constexpr float listening_energy = 2.0f * (1.0f + 0.75f * 0.75f + 0.5f * 0.5f);
    const float scale = energy > listening_energy ? std::sqrt(listening_energy / energy) : 1.0f;
    for (float &level : levels)
      level = lerp(idle_level, level * scale, visual.opacity);
    return levels;
  }

 private:
  static constexpr float START_FILL = 0.15f;
  static constexpr float WAIT_SPEED = 1.0f / 1.2f;
  static constexpr float LISTEN_SPEED = 1.0f / 0.6f;
  static constexpr float THINK_SPEED = 1.0f / 2.25f;

  struct Visual {
    float speed = WAIT_SPEED;
    float fill = START_FILL;
    float arc = 0.0f;
    float reverse = 0.0f;
    float opacity = 0.0f;
  };

  static float wrap(float turns) { return turns - std::floor(turns); }
  static float lerp(float from, float to, float progress) { return from + (to - from) * progress; }

  static float ease(float progress) {
    const float t = std::clamp(progress, 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
  }

  static Visual blend(Visual from, Visual to, float progress) {
    const float t = ease(progress);
    return {lerp(from.speed, to.speed, t), lerp(from.fill, to.fill, t),
            lerp(from.arc, to.arc, t), lerp(from.reverse, to.reverse, t),
            lerp(from.opacity, to.opacity, t)};
  }

  static float trail(float distance) {
    constexpr std::array<float, 6> pixel_levels{1.0f, 0.75f, 0.5f, 0.0f, 0.0f, 0.0f};
    // Two opposing trails. Interpolating their positions avoids whole-LED jumps.
    const float offset = wrap(distance * 2.0f) * pixel_levels.size();
    const auto index = static_cast<unsigned>(offset) % pixel_levels.size();
    return lerp(pixel_levels[index], pixel_levels[(index + 1) % pixel_levels.size()],
                ease(offset - std::floor(offset)));
  }

  static float arc(float angle, float tail, float fill) {
    constexpr float edge = 0.065f;
    const float distance = wrap(angle - tail);
    const auto body = [fill](float offset) {
      return ease((offset + edge) / (2.0f * edge)) * ease((fill - offset + edge) / (2.0f * edge));
    };
    const float tip = wrap(distance - fill);
    const float highlight = 1.0f - ease(std::min(tip, 1.0f - tip) / 0.14f);
    const float lit = 0.65f * std::max({body(distance), body(distance - 1.0f), body(distance + 1.0f)});
    return lerp(lit + 0.35f * highlight, 0.65f, ease((fill - 0.88f) / 0.12f));
  }

  Visual parameters(uint32_t elapsed) const {
    const float ms = static_cast<float>(elapsed);
    switch (phase_) {
      case RingPhase::idle:
        return blend(from_, {from_.speed, from_.fill, from_.arc, from_.reverse, 0.0f}, ms / 230.0f);
      case RingPhase::waiting:
        return blend(from_, {WAIT_SPEED, START_FILL, 0.0f, 0.0f, 1.0f}, ms / 320.0f);
      case RingPhase::listening:
        return blend(from_, {LISTEN_SPEED, START_FILL, 0.0f, 0.0f, 1.0f}, ms / 260.0f);
      case RingPhase::thinking:
        return blend(from_, {THINK_SPEED, 0.26f, 1.0f, 0.0f, 1.0f}, ms / 380.0f);
      case RingPhase::synthesizing:
        return blend(from_, {THINK_SPEED, 0.72f, 1.0f, 0.0f, 1.0f}, ms / 750.0f);
      case RingPhase::replying: {
        constexpr Visual reply{-LISTEN_SPEED, START_FILL, 0.0f, 1.0f, 1.0f};
        if (from_.arc == 0.0f)
          return blend(from_, reply, ms / 320.0f);
        // Close the progress arc while the reply starts. Then blend into the stock reply's
        // counterclockwise motion, carrying the angle through both transitions.
        constexpr Visual closed{THINK_SPEED, 1.0f, 1.0f, 0.0f, 1.0f};
        constexpr float close_ms = 420.0f;
        if (ms < close_ms)
          return blend(from_, closed, ms / close_ms);
        constexpr Visual reply_after_closing{-LISTEN_SPEED, 1.0f, 0.0f, 1.0f, 1.0f};
        return blend(closed, reply_after_closing, (ms - close_ms) / 320.0f);
      }
    }
    return from_;
  }

  RingPhase phase_{RingPhase::idle};
  uint32_t started_{0};
  uint32_t last_frame_{0};
  float position_{0.0f};
  float last_speed_{0.0f};
  Visual from_{};
};

}  // namespace bratan
