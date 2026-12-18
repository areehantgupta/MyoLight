#pragma once
#include <stdint.h>
#include <math.h>

// brightness byte -> 16 bit pwm level.
// eyes see brightness roughly as a power law, so equal pwm steps look like huge
// jumps at the bottom and nothing at the top. level = (b/255)^gamma * top.
// 2.2 is the usual sRGB-ish number; CIE L* would be a bit more exact at the
// very bottom but the difference is hard to see on an led strip
struct GammaLut {
  uint16_t lut[256];

  void build(float gamma, uint16_t top) {
    lut[0] = 0;
    for (int i = 1; i < 256; i++) {
      float v = powf(i / 255.0f, gamma) * top;
      uint32_t q = (uint32_t)(v + 0.5f);
      // the bottom few would round to 0 and the led would look off while the
      // lamp is "on". 1 count is still visible through the transistor
      if (q < 1) q = 1;
      if (q > top) q = top;
      lut[i] = (uint16_t)q;
    }
  }
  uint16_t operator[](uint8_t b) const { return lut[b]; }
};

// a write is only applied if it's exactly one byte. anything else is dropped
// and counted, the lamp keeps its last good value
inline bool brightness_valid(const uint8_t *buf, uint16_t len) {
  return buf != nullptr && len == 1;
}
