#include "twist.h"
#include "cfg.h"
#include <math.h>

void Twist::update(const float g[3], float dt, bool still_ok) {
  float w[3];
  for (int i = 0; i < 3; i++) w[i] = g[i] - bias[i];

  if (!holding && still_ok) {
    // slow bias tracking, only when the board is really not moving
    bool still = true;
    for (int i = 0; i < 3; i++)
      if (fabsf(w[i]) > cfg::STILL_DPS) still = false;
    if (still)
      for (int i = 0; i < 3; i++) bias[i] += cfg::BIAS_ALPHA * w[i];
  }

  if (!holding) { w_axis = 0; return; }

  float mag2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
  if (mag2 > cfg::AXIS_MOTION_DPS * cfg::AXIS_MOTION_DPS) {
    const float b = cfg::AXIS_BETA;
    float o[6] = {w[0] * w[0], w[0] * w[1], w[0] * w[2], w[1] * w[1], w[1] * w[2], w[2] * w[2]};
    for (int i = 0; i < 6; i++) C[i] += b * (o[i] - C[i]);
    refine_axis();
  }

  float p = w[0] * axis[0] + w[1] * axis[1] + w[2] * axis[2];
  if (fabsf(p) < cfg::DEADBAND_DPS) p = 0;
  w_axis = p;
  angle += sign * p * dt;
}

void Twist::start_hold() {
  holding = true;
  angle = 0;
}

// two steps of power iteration on C, started from the current axis.
// starting from the old estimate keeps the sign stable between holds (a fresh
// eigen solve could hand back -axis and the brightness direction would flip)
void Twist::refine_axis() {
  float v[3] = {axis[0], axis[1], axis[2]};
  for (int it = 0; it < 2; it++) {
    float n[3] = {
      C[0] * v[0] + C[1] * v[1] + C[2] * v[2],
      C[1] * v[0] + C[3] * v[1] + C[4] * v[2],
      C[2] * v[0] + C[4] * v[1] + C[5] * v[2],
    };
    float len = sqrtf(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    if (len < 1e-6f) {
      // old axis is perpendicular to the real one (board mounted sideways
      // compared to the default). restart from the busiest gyro axis
      int k = 0;
      if (C[3] > C[0]) k = 1;
      if (C[5] > (k ? C[3] : C[0])) k = 2;
      v[0] = v[1] = v[2] = 0;
      v[k] = 1;
      continue;
    }
    for (int i = 0; i < 3; i++) v[i] = n[i] / len;
  }
  for (int i = 0; i < 3; i++) axis[i] = v[i];
}

void Lamp::hold_angle(float angle_deg, float deg_full) {
  float v = base + angle_deg * (255.0f / deg_full);
  if (v < 1) v = 1;    // a hold means "on", don't let it twist to off
  if (v > 255) v = 255;
  level = (uint8_t)(v + 0.5f);
}
