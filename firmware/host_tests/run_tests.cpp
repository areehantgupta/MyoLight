// host-side tests of the portable firmware code with synthetic signals.
// these test the LOGIC, nothing here says anything about the real sensor.
//
//   make -C firmware/host_tests && ./firmware/host_tests/run_tests
#include <stdio.h>
#include <string.h>
#include <vector>
#include <string>
#include <math.h>

#include "../xiao/myolight_xiao/src/cfg.h"
#include "../xiao/myolight_xiao/src/emgfilt.h"
#include "../xiao/myolight_xiao/src/gesture.h"
#include "../xiao/myolight_xiao/src/twist.h"
#include "../xiao/myolight_xiao/src/feats.h"
#include "../xiao/myolight_xiao/src/logline.h"
#include "../pico/gamma.h"
#include "synth.h"

static int n_fail = 0, n_check = 0;
#define CHECK(c, ...) do { n_check++; if (!(c)) { n_fail++; printf("  FAIL %s:%d  ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// ---------------------------------------------------------------------------
// runs the same chain as the firmware: 1kHz samples -> envelope -> every 5th
// sample one fsm step. returns events with the tick they happened on
struct Ev { uint32_t tick; GEvent e; };

struct Sim {
  EmgChain ch;
  Gesture g;
  Calib cal;
  EmgSynth syn;
  std::vector<Ev> evs;
  std::vector<float> env200;   // envelope at tick rate, handy for checks
  std::vector<GState> states;

  explicit Sim(uint64_t seed) : syn(seed) {
    ch.init(cfg::FS_HZ, cfg::HP_HZ, cfg::ENV_HZ, 2048);
    g.init(GParams::from_ms(cfg::TICK_HZ));
  }
  float tick_env(double amp) {
    float e = 0;
    for (uint32_t k = 0; k < cfg::DECIM; k++) e = ch.push(syn.sample(amp));
    return e;
  }
  // calibrate on 3s rest + 4s of clench at clench_amp
  bool calibrate(double clench_amp) {
    Calibrator c;
    for (int i = 0; i < 100; i++) tick_env(0);   // let the filters settle
    c.begin_rest();
    for (int i = 0; i < 600; i++) c.add_rest(tick_env(0));
    c.begin_clench();
    // three 1s clenches with gaps, like the prompt asks for
    for (int rep = 0; rep < 3; rep++) {
      for (int i = 0; i < 200; i++) c.add_clench(tick_env(clench_amp));
      for (int i = 0; i < 67; i++) c.add_clench(tick_env(0));
    }
    const char *why;
    bool ok = c.finish(cal, &why);
    if (!ok) printf("  (cal failed: %s)\n", why);
    for (int i = 0; i < 100; i++) tick_env(0);   // let the envelope fall back
    return ok;
  }
  void run(const std::vector<double> &amp_ms) {
    for (size_t i = 0; i + cfg::DECIM <= amp_ms.size(); i += cfg::DECIM) {
      float e = 0;
      for (uint32_t k = 0; k < cfg::DECIM; k++) e = ch.push(syn.sample(amp_ms[i + k]));
      env200.push_back(e);
      GEvent ev = g.step(cal.norm(e), cal);
      states.push_back(g.state());
      if (ev != EV_NONE) evs.push_back({g.now(), ev});
    }
  }
  int count(GEvent e) const {
    int n = 0;
    for (auto &x : evs) n += x.e == e;
    return n;
  }
};

static const double CLENCH = 120;   // adc noise-sd units during a deliberate clench

static void test_filter_offset() {
  printf("filter: offset removal + envelope\n");
  EmgChain ch;
  ch.init(1000, cfg::HP_HZ, cfg::ENV_HZ, 2048);
  // constant input at a DIFFERENT offset than the guess: HP must still take it out
  float e = 0;
  for (int i = 0; i < 3000; i++) e = ch.push(1900);
  CHECK(fabsf(ch.hp()) < 0.5f, "hp output %.3f should be ~0 for dc", ch.hp());
  CHECK(e < 1.0f, "envelope %.3f should be ~0 for dc", e);

  // sine of amplitude A: rectified mean = 2A/pi
  EmgChain c2;
  c2.init(1000, cfg::HP_HZ, cfg::ENV_HZ, 2048);
  double acc = 0; int n = 0;
  for (int i = 0; i < 4000; i++) {
    float v = c2.push((int16_t)lrint(2048 + 100 * sin(2 * M_PI * 80 * i / 1000.0)));
    if (i > 2000) { acc += v; n++; }
  }
  double want = 200 / M_PI;
  CHECK(fabs(acc / n - want) < 0.05 * want, "env of 80Hz sine %.1f, want ~%.1f", acc / n, want);
}

static void test_calibration() {
  printf("calibration\n");
  Sim s(1);
  CHECK(s.calibrate(CLENCH), "should calibrate");
  CHECK(s.cal.contr > s.cal.rest_mu + 10 * s.cal.rest_sd, "contraction above rest");
  CHECK(s.cal.on > s.cal.off, "hysteresis: on %.3f > off %.3f", s.cal.on, s.cal.off);

  // different user: weaker muscle / worse contact. thresholds in adc units must scale
  Sim w(2);
  w.calibrate(CLENCH / 4);
  float on_s = s.cal.rest_mu + s.cal.on * (s.cal.contr - s.cal.rest_mu);
  float on_w = w.cal.rest_mu + w.cal.on * (w.cal.contr - w.cal.rest_mu);
  CHECK(on_w < 0.5f * on_s, "weak user threshold %.1f should be well under strong %.1f", on_w, on_s);

  // no clench at all -> must refuse
  Sim f(3);
  Calibrator c;
  for (int i = 0; i < 100; i++) f.tick_env(0);
  c.begin_rest();
  for (int i = 0; i < 600; i++) c.add_rest(f.tick_env(0));
  c.begin_clench();
  for (int i = 0; i < 800; i++) c.add_clench(f.tick_env(0));
  Calib cc;
  const char *why = "";
  CHECK(!c.finish(cc, &why) && !cc.ok, "calibration without a clench must fail");
}

static void test_rest() {
  printf("rest: no events from 60s of baseline noise\n");
  for (uint64_t seed = 10; seed < 15; seed++) {
    Sim s(seed);
    s.calibrate(CLENCH);
    s.run(script({{60000, 0}}));
    CHECK(s.evs.empty(), "seed %llu: %zu events at rest", (unsigned long long)seed, s.evs.size());
  }
}

static void test_click() {
  printf("click: one 250ms clench -> exactly one CLICK\n");
  Sim s(20);
  s.calibrate(CLENCH);
  s.run(script({{1000, 0}, {250, CLENCH}, {1500, 0}}));
  CHECK(s.count(EV_CLICK) == 1, "clicks %d", s.count(EV_CLICK));
  CHECK(s.count(EV_HOLD_START) == 0, "no hold for a short clench");
  if (s.count(EV_CLICK) == 1) {
    // decided on release: after the clench ended (1250ms), not long after
    double t_ms = s.evs[0].tick * 5.0;
    CHECK(t_ms > 1250 && t_ms < 1250 + 250, "click at %.0fms, expected shortly after release at 1250", t_ms);
  }
  CHECK(s.states.back() == G_REST, "back to REST after");
}

static void test_spike() {
  printf("spikes: short bursts are rejected\n");
  Sim s(30);
  s.calibrate(CLENCH);
  // 15ms bursts, much bigger than a clench, every 700ms
  std::vector<double> a;
  for (int k = 0; k < 20; k++) {
    for (int i = 0; i < 685; i++) a.push_back(0);
    for (int i = 0; i < 15; i++) a.push_back(CLENCH * 3);
  }
  s.run(a);
  CHECK(s.count(EV_CLICK) == 0, "spikes made %d clicks", s.count(EV_CLICK));
  CHECK(s.count(EV_HOLD_START) == 0, "spikes made a hold");

  // and to show it's the duration not the size that matters:
  // a 25ms burst crosses the on threshold (so a bare threshold detector WOULD fire)
  Sim t(31);
  t.calibrate(CLENCH);
  t.run(script({{1000, 0}, {25, CLENCH * 3}, {1000, 0}}));
  bool crossed = false;
  for (float e : t.env200) crossed |= t.cal.norm(e) >= t.cal.on;
  CHECK(crossed, "test setup: the spike should cross the on threshold");
  CHECK(t.count(EV_CLICK) == 0 && t.count(EV_SPIKE) >= 1, "crossing spike -> SPIKE not CLICK (clicks %d spikes %d)",
        t.count(EV_CLICK), t.count(EV_SPIKE));
}

static void test_hysteresis() {
  printf("hysteresis: a dip between on and off doesn't end the contraction\n");
  Sim s(40);
  s.calibrate(CLENCH);
  // ramp up to a clench, then a long section around half way between off and on
  double mid = 0.5 * (s.cal.on + s.cal.off);   // normalised
  // amplitude giving that envelope: envelope ~ (rest_sd+amp)*sqrt(2/pi)
  double k = sqrt(2 / M_PI);
  double amp_mid = (s.cal.rest_mu + mid * (s.cal.contr - s.cal.rest_mu)) / k - 6;
  s.run(script({{1000, 0}, {200, CLENCH}, {1500, amp_mid}, {1500, 0}}));
  CHECK(s.count(EV_HOLD_START) == 1, "should become a hold (hold starts %d)", s.count(EV_HOLD_START));
  CHECK(s.count(EV_CLICK) == 0, "no click while held in the hysteresis band");
  CHECK(s.count(EV_HOLD_END) == 1, "one hold end after the real release");
}

static void test_hold_no_repeat() {
  printf("hold: 5s clench -> one HOLD_START, no clicks, one HOLD_END\n");
  Sim s(50);
  s.calibrate(CLENCH);
  s.run(script({{1000, 0}, {5000, CLENCH}, {1500, 0}}));
  CHECK(s.count(EV_CLICK) == 0, "clicks during hold: %d", s.count(EV_CLICK));
  CHECK(s.count(EV_HOLD_START) == 1, "hold starts %d", s.count(EV_HOLD_START));
  CHECK(s.count(EV_HOLD_END) == 1, "hold ends %d", s.count(EV_HOLD_END));
  if (s.count(EV_HOLD_START) == 1) {
    double t = s.evs[0].tick * 5.0 - 1000;
    CHECK(t >= cfg::HOLD_MS && t < cfg::HOLD_MS + 150, "hold declared %.0fms into the clench", t);
  }
  CHECK(s.states.back() == G_REST, "released -> REST");
}

static void test_refractory() {
  printf("refractory: double clench inside refract window -> one click\n");
  Sim s(60);
  s.calibrate(CLENCH);
  // gap of 80ms between clenches: envelope falls, rises again within REFRACT_MS
  s.run(script({{1000, 0}, {200, CLENCH}, {80, 0}, {200, CLENCH}, {2000, 0}}));
  CHECK(s.count(EV_CLICK) == 1, "clicks %d (want 1)", s.count(EV_CLICK));

  // and two clenches 1s apart are two clicks
  Sim t(61);
  t.calibrate(CLENCH);
  t.run(script({{1000, 0}, {200, CLENCH}, {1000, 0}, {200, CLENCH}, {1500, 0}}));
  CHECK(t.count(EV_CLICK) == 2, "well separated clenches: clicks %d (want 2)", t.count(EV_CLICK));
}

static void test_slow_ramp() {
  printf("slow ramp (lifting): no click, no hold\n");
  Sim s(70);
  s.calibrate(CLENCH);
  std::vector<double> a(1000, 0);
  for (int i = 0; i < 2000; i++) a.push_back(CLENCH * i / 2000.0);   // 2s ramp
  for (int i = 0; i < 3000; i++) a.push_back(CLENCH);
  for (int i = 0; i < 1500; i++) a.push_back(0);
  s.run(a);
  CHECK(s.count(EV_SLOW) == 1, "slow onsets %d", s.count(EV_SLOW));
  CHECK(s.count(EV_CLICK) == 0 && s.count(EV_HOLD_START) == 0, "clicks %d holds %d",
        s.count(EV_CLICK), s.count(EV_HOLD_START));
}

static void test_many_clicks() {
  printf("50 deliberate clenches, random lengths 150-350ms\n");
  Sim s(80);
  s.calibrate(CLENCH);
  Rng r(81);
  std::vector<double> a(1000, 0);
  for (int k = 0; k < 50; k++) {
    int len = 150 + (int)(200 * r.uni());
    double amp = CLENCH * (0.7 + 0.6 * r.uni());
    for (int i = 0; i < len; i++) a.push_back(amp);
    int gap = 800 + (int)(800 * r.uni());
    for (int i = 0; i < gap; i++) a.push_back(0);
  }
  s.run(a);
  CHECK(s.count(EV_CLICK) == 50, "detected %d of 50", s.count(EV_CLICK));
  CHECK(s.count(EV_HOLD_START) == 0, "holds %d", s.count(EV_HOLD_START));
}

// ---------------------------------------------------------------------------
// gyro

static void rot_about(const float ax[3], float rate, float out[3]) {
  for (int i = 0; i < 3; i++) out[i] = ax[i] * rate;
}

static void test_bias() {
  printf("gyro bias: tracked at rest, frozen during holds\n");
  Twist tw;
  float b[3] = {0, 0, 0};
  tw.set_bias(b);
  float true_b[3] = {1.2f, -0.7f, 0.4f};
  Rng r(90);
  for (int i = 0; i < 200 * 20; i++) {
    float g[3];
    for (int k = 0; k < 3; k++) g[k] = true_b[k] + 0.2f * (float)r.gauss();
    tw.update(g, cfg::DT, true);
  }
  for (int k = 0; k < 3; k++)
    CHECK(fabsf(tw.bias[k] - true_b[k]) < 0.05f, "axis %d bias %.3f want %.3f", k, tw.bias[k], true_b[k]);

  // during a hold a steady rotation must not leak into the bias
  float before = tw.bias[0];
  tw.start_hold();
  for (int i = 0; i < 400; i++) {
    float g[3] = {true_b[0] + 2.0f, true_b[1], true_b[2]};   // slow 2dps turn, under STILL_DPS
    tw.update(g, cfg::DT, true);
  }
  CHECK(fabsf(tw.bias[0] - before) < 1e-6f, "bias moved during hold");
  tw.end_hold();
}

static void test_angle_and_reset() {
  printf("angle: integrates only during hold, resets on release\n");
  Twist tw;
  float b[3] = {0.5f, 0.5f, 0.5f};
  tw.set_bias(b);
  float ax[3] = {1, 0, 0};
  // 60 dps for 1 s during a hold -> 60 deg
  tw.start_hold();
  for (int i = 0; i < 200; i++) {
    float g[3];
    rot_about(ax, 60, g);
    for (int k = 0; k < 3; k++) g[k] += b[k];
    tw.update(g, cfg::DT, false);
  }
  CHECK(fabsf(tw.angle - 60) < 1.0f, "angle %.2f want 60", tw.angle);
  tw.end_hold();
  CHECK(tw.angle == 0, "angle reset on release");
  // rotating at rest does nothing to the angle
  for (int i = 0; i < 200; i++) {
    float g[3] = {60 + b[0], b[1], b[2]};
    tw.update(g, cfg::DT, false);
  }
  CHECK(tw.angle == 0, "no integration outside a hold (%.2f)", tw.angle);

  // drift: residual 0.8 dps bias error. over a 3s hold that's 2.4 deg, over a
  // minute of always-on integration it would have been 48 deg
  Twist d;
  float wrong[3] = {0, 0, 0};
  d.set_bias(wrong);
  d.start_hold();
  for (int i = 0; i < 600; i++) {
    float g[3] = {0.8f, 0, 0};   // under the 1dps deadband...
    d.update(g, cfg::DT, false);
  }
  CHECK(fabsf(d.angle) < 0.01f, "deadband swallows small bias error (%.3f)", d.angle);
  Twist d2;
  d2.set_bias(wrong);
  d2.start_hold();
  for (int i = 0; i < 600; i++) {
    float g[3] = {1.5f, 0, 0};   // ...a bigger one gets through: 3s x 1.5 = 4.5 deg
    d2.update(g, cfg::DT, false);
  }
  CHECK(fabsf(d2.angle - 4.5f) < 0.1f, "3s hold with 1.5dps error -> %.2f deg", d2.angle);
  d2.end_hold();
  CHECK(d2.angle == 0, "and it's gone after release");
}

static void test_axis_detect() {
  printf("axis detection: board mounted at odd angles\n");
  Rng r(100);
  for (int trial = 0; trial < 6; trial++) {
    // random true roll axis
    float ax[3] = {(float)r.gauss(), (float)r.gauss(), (float)r.gauss()};
    float n = sqrtf(ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]);
    for (int k = 0; k < 3; k++) ax[k] /= n;
    if (trial == 0) { ax[0] = 0; ax[1] = 0; ax[2] = 1; }   // the case the default axis can't see at all

    Twist tw;
    float z[3] = {0, 0, 0};
    tw.set_bias(z);
    // a few holds of back and forth twisting, with some off-axis wobble
    for (int h = 0; h < 4; h++) {
      tw.start_hold();
      for (int i = 0; i < 400; i++) {
        float rate = 120 * sinf(2 * (float)M_PI * i / 200.0f);
        float g[3];
        rot_about(ax, rate, g);
        for (int k = 0; k < 3; k++) g[k] += 4 * (float)r.gauss();
        tw.update(g, cfg::DT, false);
      }
      tw.end_hold();
    }
    float dot = fabsf(tw.axis[0] * ax[0] + tw.axis[1] * ax[1] + tw.axis[2] * ax[2]);
    CHECK(dot > 0.99f, "trial %d: |axis . true| = %.4f", trial, dot);

    // after learning, a 45 deg twist reads as 45 deg (up to sign)
    tw.start_hold();
    for (int i = 0; i < 200; i++) {
      float g[3];
      rot_about(ax, 45, g);
      tw.update(g, cfg::DT, false);
    }
    CHECK(fabsf(fabsf(tw.angle) - 45) < 2, "trial %d: measured %.2f deg for a 45 deg twist", trial, tw.angle);
    tw.end_hold();
  }
}

static void test_direction() {
  printf("direction learning from the calibration twist\n");
  Twist tw;
  float z[3] = {0, 0, 0};
  tw.set_bias(z);
  tw.start_hold();
  for (int i = 0; i < 200; i++) {
    float g[3] = {-50, 0, 0};   // user turns "the other way" for brighter
    tw.update(g, cfg::DT, false);
  }
  CHECK(tw.angle < 0, "angle negative before learning");
  tw.learn_direction();
  tw.end_hold();
  tw.start_hold();
  for (int i = 0; i < 200; i++) {
    float g[3] = {-50, 0, 0};
    tw.update(g, cfg::DT, false);
  }
  CHECK(tw.angle > 0, "same turn now counts as brighter (%.1f)", tw.angle);
}

static void test_lamp() {
  printf("lamp + brightness mapping\n");
  Lamp l;
  CHECK(l.out() == 0, "starts off");
  l.click();
  CHECK(l.out() == 128, "click -> on at remembered level");
  l.click();
  CHECK(l.out() == 0, "click again -> off");
  l.hold_start();
  CHECK(l.on, "hold turns it on");
  l.hold_angle(cfg::DEG_FULL / 2, cfg::DEG_FULL);
  CHECK(l.level == 255, "half range up from 128 saturates at 255 (%d)", l.level);
  l.hold_angle(-cfg::DEG_FULL * 2, cfg::DEG_FULL);
  CHECK(l.level == 1 && l.out() == 1, "twisting all the way down stays on at 1 (%d)", l.level);
  l.click();
  l.click();
  CHECK(l.out() == 1, "level remembered through off/on");
}

static void test_txgate() {
  printf("ble tx gate\n");
  TxGate g(20);
  CHECK(!g.want(0, 10, false), "nothing when not connected");
  CHECK(g.want(0, 10, true), "first value goes");
  g.sent(0, 10);
  CHECK(!g.want(5, 10, true), "same value not resent");
  CHECK(!g.want(5, 11, true), "rate limited inside 20ms");
  CHECK(g.want(25, 11, true), "after 20ms the new value goes");
  g.sent(25, 11);
  // simulate a 2s twist changing every tick: writes capped at 50/s and the final
  // value always gets out
  int writes = 0;
  uint8_t v = 11;
  for (uint32_t t = 30; t < 2030; t += 5) {
    v = (uint8_t)(11 + (t - 30) / 10);
    if (g.want(t, v, true)) { g.sent(t, v); writes++; }
  }
  for (uint32_t t = 2030; t < 2100; t += 5)
    if (g.want(t, v, true)) { g.sent(t, v); writes++; }
  CHECK(writes <= 2000 / 20 + 2, "writes %d", writes);
  CHECK(!g.want(3000, v, true), "final value %d was sent", v);
  g.link_up();
  CHECK(g.want(3001, v, true), "reconnect forces a resend");
}

static void test_gamma() {
  printf("gamma lut\n");
  GammaLut l;
  l.build(2.2f, 65535);
  CHECK(l[0] == 0 && l[255] == 65535, "ends 0 / top");
  bool mono = true;
  for (int i = 1; i < 256; i++) mono &= l[i] >= l[i - 1];
  CHECK(mono, "monotonic");
  CHECK(l[1] >= 1, "1 is not off");
  // perceptual check: half the byte should be ~22% duty, not 50%
  double d = l[128] / 65535.0;
  CHECK(fabs(d - pow(128 / 255.0, 2.2)) < 1e-3, "duty at 128 = %.3f", d);
  uint8_t one = 7;
  CHECK(brightness_valid(&one, 1), "1 byte ok");
  uint8_t two[2] = {1, 2};
  CHECK(!brightness_valid(two, 2) && !brightness_valid(two, 0) && !brightness_valid(nullptr, 1), "bad lengths rejected");
}

static void test_feats() {
  printf("features (must match analysis/myo/features.py)\n");
  float x[8] = {1, -2, 3, 3, -0.5f, 0.2f, 0, -1};
  float f[4];
  td_feats(x, 8, 1.0f, f);
  double ss = 1 + 4 + 9 + 9 + 0.25 + 0.04 + 0 + 1;
  CHECK(fabs(f[0] - sqrt(ss / 8)) < 1e-5, "rms");
  CHECK(fabs(f[1] - (1 + 2 + 3 + 3 + 0.5 + 0.2 + 0 + 1) / 8.0) < 1e-5, "mav");
  CHECK(fabs(f[2] - (3 + 5 + 0 + 3.5 + 0.7 + 0.2 + 1)) < 1e-5, "wl %.3f", f[2]);
  // sign changes: 1->-2 (3) yes, -2->3 (5) yes, 3->-0.5 (3.5) yes, -0.5->0.2 (0.7) below thresh,
  // 0.2->0 not a strict sign change, 0->-1 not either
  CHECK(f[3] == 3, "zc %.0f", f[3]);
}

static void test_logline() {
  printf("log line checksum\n");
  LogLine l;
  l.start('E');
  l.add("%d", 42);
  l.add("%s", "CLICK");
  const char *s = l.finish();
  CHECK(strncmp(s, "E,42,CLICK*", 11) == 0, "got %s", s);
  uint8_t cs = 0;
  for (const char *p = s; *p != '*'; p++) cs ^= (uint8_t)*p;
  char want[3];
  snprintf(want, 3, "%02X", cs);
  CHECK(strncmp(strchr(s, '*') + 1, want, 2) == 0, "checksum");
}

int main() {
  test_filter_offset();
  test_calibration();
  test_rest();
  test_click();
  test_spike();
  test_hysteresis();
  test_hold_no_repeat();
  test_refractory();
  test_slow_ramp();
  test_many_clicks();
  test_bias();
  test_angle_and_reset();
  test_axis_detect();
  test_direction();
  test_lamp();
  test_txgate();
  test_gamma();
  test_feats();
  test_logline();
  printf("\n%d checks, %d failed\n", n_check, n_fail);
  return n_fail ? 1 : 0;
}
