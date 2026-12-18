#pragma once
#include <stdint.h>

// 1kHz emg sampling off a hardware timer, filtering done inside the isr so the
// envelope keeps going even if loop() is stuck (serial, i2c, ble callbacks).
// loop() drains a ring buffer of finished 200Hz ticks.

struct TickBlock {
  uint32_t idx;        // tick number since boot
  int16_t raw[5];      // the 5 adc samples of this tick
  float hp[5];         // offset-removed samples (for the learned decoder features)
  float env;           // envelope at the last sample
};

void adc_begin(uint8_t ain, float offset_guess);
bool adc_pop(TickBlock &out);
uint32_t adc_overruns();
