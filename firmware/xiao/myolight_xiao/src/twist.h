#pragma once
#include <stdint.h>

// gyro -> wrist angle -> brightness.
//
// angle only exists during a hold. gyro bias drifts, so integrating all the
// time would walk off by tens of degrees a minute; integrating for the few
// seconds of a hold and throwing it away on release keeps the error small.
class Twist {
 public:
  float bias[3] = {0, 0, 0};
  float axis[3] = {1, 0, 0};   // unit vector, the forearm roll axis in board coords
  float C[6] = {0, 0, 0, 0, 0, 0};  // xx xy xz yy yz zz, ema of w w^T while twisting
  float sign = 1;              // +1 / -1, which way is "brighter"
  float angle = 0;             // deg, relative to hold start
  bool holding = false;

  // average of a still period (calibration rest phase)
  void set_bias(const float b[3]) { for (int i = 0; i < 3; i++) bias[i] = b[i]; }

  // call every tick. still_ok = emg says the arm is at rest (not holding)
  void update(const float g[3], float dt, bool still_ok);

  void start_hold();
  void end_hold() { holding = false; angle = 0; }
  // used by calibration: after twisting "towards brighter", flip sign if needed
  void learn_direction() { if (angle * sign < 0) sign = -sign; }

  float w_axis = 0;  // last bias-corrected rate along the axis (logging)

 private:
  void refine_axis();
};

// lamp on/off + level, and what to send over ble
struct Lamp {
  bool on = false;
  uint8_t level = 128;   // remembered brightness when on
  uint8_t base = 128;    // level at hold start

  void click() { on = !on; }
  void hold_start() { on = true; base = level; }
  void hold_angle(float angle_deg, float deg_full);
  uint8_t out() const { return on ? (level ? level : 1) : 0; }
};

// decides whether a brightness byte needs sending. avoids flooding the link
// while still always ending up at the latest value
class TxGate {
 public:
  uint32_t min_ms;
  explicit TxGate(uint32_t m = 20) : min_ms(m) {}
  void link_up() { last = -1; }   // force a resend so the lamp catches up after reconnect
  bool want(uint32_t now_ms, uint8_t v, bool connected) {
    if (!connected) return false;
    if ((int)v == last) return false;
    if (last >= 0 && now_ms - t_last < min_ms) return false;
    return true;
  }
  void sent(uint32_t now_ms, uint8_t v) { last = v; t_last = now_ms; }

 private:
  int last = -1;
  uint32_t t_last = 0;
};
