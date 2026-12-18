#pragma once
#include <stdint.h>

// direct form 1 biquad. DF2T would save two floats but DF1 behaves better
// when the coefficients are recomputed on the fly (not that we do yet)
struct Biquad {
  float b0 = 1, b1 = 0, b2 = 0, a1 = 0, a2 = 0;
  float x1 = 0, x2 = 0, y1 = 0, y2 = 0;

  void lowpass(float fc, float fs);
  void highpass(float fc, float fs);
  void reset(float x0 = 0);
  float step(float x) {
    float y = b0 * x + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
    x2 = x1; x1 = x;
    y2 = y1; y1 = y;
    return y;
  }
};

// raw adc -> envelope. runs at the full sample rate (called from the timer isr)
class EmgChain {
 public:
  void init(float fs, float hp_hz, float env_hz, float offset_guess);
  // returns envelope in adc counts. hp() gives the offset-removed sample
  float push(int16_t raw);
  float hp() const { return last_hp; }

 private:
  Biquad hpf, lpf;
  float last_hp = 0;
};
