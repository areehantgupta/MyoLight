// replays recorded raw emg + gyro through the exact firmware code (same .cpp
// files the XIAO compiles), so offline state machine results can't drift away
// from what the device does. driven by analysis/myo/replay.py
//
// stdin, whitespace separated:
//   cal <rest_mu> <rest_sd> <contr> <on> <off>       (once, before ticks)
//   t <tick> <s0> <s1> <s2> <s3> <s4> <gx> <gy> <gz>   (one per 200Hz tick, in order)
// stdout:
//   ev <tick> <EVENT> <lamp_out>
//   end <ticks>
#include <stdio.h>
#include <string.h>
#include "../xiao/myolight_xiao/src/cfg.h"
#include "../xiao/myolight_xiao/src/emgfilt.h"
#include "../xiao/myolight_xiao/src/gesture.h"
#include "../xiao/myolight_xiao/src/twist.h"

int main(int argc, char **argv) {
  bool dump = argc > 1 && strcmp(argv[1], "--dump") == 0;   // also print state/angle every tick
  EmgChain ch;
  ch.init(cfg::FS_HZ, cfg::HP_HZ, cfg::ENV_HZ, 2048);
  Gesture g;
  g.init(GParams::from_ms(cfg::TICK_HZ));
  Calib cal;
  Twist tw;
  Lamp lamp;
  char kind[8];
  unsigned long n = 0, first = 1;
  float bsum[3] = {0, 0, 0};
  int bn = 0;

  while (scanf("%7s", kind) == 1) {
    if (!strcmp(kind, "cal")) {
      if (scanf("%f %f %f %f %f", &cal.rest_mu, &cal.rest_sd, &cal.contr, &cal.on, &cal.off) != 5) return 2;
      cal.ok = true;
      continue;
    }
    if (strcmp(kind, "t")) return 2;
    unsigned long tick;
    int s[5];
    float gy[3];
    if (scanf("%lu %d %d %d %d %d %f %f %f", &tick, &s[0], &s[1], &s[2], &s[3], &s[4], &gy[0], &gy[1], &gy[2]) != 9)
      return 2;
    float env = 0;
    for (int i = 0; i < 5; i++) env = ch.push((int16_t)s[i]);
    n++;
    if (n <= 200) {
      // first second: filters settle and the gyro bias gets a starting value,
      // like the calibration rest phase does on the device
      for (int k = 0; k < 3; k++) bsum[k] += gy[k];
      bn++;
      if (n == 200) {
        float b[3] = {bsum[0] / bn, bsum[1] / bn, bsum[2] / bn};
        tw.set_bias(b);
      }
      first = 0;
      continue;
    }
    GEvent ev = g.step(cal.norm(env), cal);
    tw.update(gy, cfg::DT, g.state() == G_REST);
    if (ev == EV_CLICK) lamp.click();
    if (ev == EV_HOLD_START) { lamp.hold_start(); tw.start_hold(); }
    if (ev == EV_HOLD_END || ev == EV_LONG) tw.end_hold();
    if (tw.holding) lamp.hold_angle(tw.angle, cfg::DEG_FULL);
    if (ev != EV_NONE) printf("ev %lu %s %d\n", tick, gevent_name(ev), lamp.out());
    if (dump) printf("d %lu %.3f %d %.2f %d\n", tick, cal.norm(env), (int)g.state(), tw.angle, lamp.out());
  }
  (void)first;
  printf("end %lu\n", n);
  return 0;
}
