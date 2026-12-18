#include "emgfilt.h"
#include <math.h>

// RBJ cookbook formulas with Q = 1/sqrt(2) -> butterworth
static const float Q_BW = 0.70710678f;

void Biquad::lowpass(float fc, float fs) {
  float w = 2.0f * (float)M_PI * fc / fs;
  float c = cosf(w), al = sinf(w) / (2.0f * Q_BW);
  float a0 = 1.0f + al;
  b0 = (1.0f - c) * 0.5f / a0;
  b1 = (1.0f - c) / a0;
  b2 = b0;
  a1 = -2.0f * c / a0;
  a2 = (1.0f - al) / a0;
}

void Biquad::highpass(float fc, float fs) {
  float w = 2.0f * (float)M_PI * fc / fs;
  float c = cosf(w), al = sinf(w) / (2.0f * Q_BW);
  float a0 = 1.0f + al;
  b0 = (1.0f + c) * 0.5f / a0;
  b1 = -(1.0f + c) / a0;
  b2 = b0;
  a1 = -2.0f * c / a0;
  a2 = (1.0f - al) / a0;
}

void Biquad::reset(float x0) {
  // settle as if x0 had been the input forever (dc gain)
  float g = (b0 + b1 + b2) / (1.0f + a1 + a2);
  x1 = x2 = x0;
  y1 = y2 = x0 * g;
}

void EmgChain::init(float fs, float hp_hz, float env_hz, float offset_guess) {
  hpf.highpass(hp_hz, fs);
  lpf.lowpass(env_hz, fs);
  // starting the HP at the mid-rail guess avoids a big step at power up,
  // otherwise the first ~100ms of envelope is junk and calibration sees it
  hpf.reset(offset_guess);
  lpf.reset(0);
}

float EmgChain::push(int16_t raw) {
  last_hp = hpf.step((float)raw);
  float r = last_hp < 0 ? -last_hp : last_hp;
  return lpf.step(r);
}
