#pragma once
#include <stdint.h>

// per-user thresholds. everything the state machine compares against is in
// "normalised" units: 0 = resting level, 1 = this user's calibrated clench
struct Calib {
  float rest_mu = 0, rest_sd = 1;
  float contr = 100;       // contraction level (adc counts of envelope)
  float on = 0.30f, off = 0.15f;  // normalised
  bool ok = false;

  float norm(float env) const {
    float range = contr - rest_mu;
    if (range <= 1e-6f) return 0;
    return (env - rest_mu) / range;
  }
};

// collects envelope samples during the rest and clench phases.
// fixed buffer, no malloc - 4s at 200Hz is 800 floats
class Calibrator {
 public:
  static const int MAXN = 1000;
  void begin_rest() { n_rest = 0; s = s2 = 0; }
  void add_rest(float env);
  void begin_clench() { n_cl = 0; }
  void add_clench(float env);
  // fills c and returns c.ok. leaves c alone on failure apart from ok
  bool finish(Calib &c, const char **why);

  int n_rest = 0, n_cl = 0;

 private:
  double s = 0, s2 = 0;
  float buf[MAXN];
};

enum GState : uint8_t { G_REST, G_ONSET, G_ACTIVE, G_HOLD, G_REFRACT, G_IGNORE };
enum GEvent : uint8_t { EV_NONE, EV_CLICK, EV_HOLD_START, EV_HOLD_END, EV_SPIKE, EV_SLOW, EV_LONG };

const char *gstate_name(GState s);
const char *gevent_name(GEvent e);

struct GParams {
  uint32_t min_on, hold, release, refract, rise_max, max_hold;  // all in ticks
  static GParams from_ms(uint32_t tick_hz);
};

// the clench/hold state machine. step() once per tick with the normalised envelope.
//
// REST --(a>=on, fast rise)--> ONSET --(min_on elapsed)--> ACTIVE --(hold elapsed)--> HOLD
//   |                            |                          |                          |
//   |(a>=on, slow rise)          |(a<off) spike             |(released) CLICK          |(released) HOLD_END
//   v                            v                          v                          v
// IGNORE --(released)--> REST   REST                      REFRACT --(refract)--> REST
//
// the click is decided on release, same as a phone button telling a tap from a
// long press. means click latency includes the clench itself, but a hold never
// fires a toggle first. if that latency turns out to be a problem the
// alternative is firing at ACTIVE and having HOLD undo it (makes the lamp blink)
class Gesture {
 public:
  void init(const GParams &p) { P = p; reset(); }
  void reset();
  GEvent step(float a, const Calib &c);

  GState state() const { return st; }
  uint32_t now() const { return t; }
  uint32_t onset_tick() const { return t0; }
  uint32_t spikes = 0, slow = 0;

 private:
  GParams P{};
  GState st = G_REST;
  uint32_t t = 0, t0 = 0, t_low = 0, t_ref = 0, lowcnt = 0;
};
