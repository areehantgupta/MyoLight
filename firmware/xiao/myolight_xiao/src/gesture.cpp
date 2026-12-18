#include "gesture.h"
#include "cfg.h"
#include <math.h>
#include <algorithm>

void Calibrator::add_rest(float env) {
  s += env;
  s2 += (double)env * env;
  n_rest++;
}

void Calibrator::add_clench(float env) {
  if (n_cl < MAXN) buf[n_cl++] = env;
}

bool Calibrator::finish(Calib &c, const char **why) {
  const char *dummy;
  if (!why) why = &dummy;
  c.ok = false;
  if (n_rest < 50 || n_cl < 50) { *why = "too few samples"; return false; }

  double mu = s / n_rest;
  double var = s2 / n_rest - mu * mu;
  if (var < 0) var = 0;  // rounding
  float sd = (float)sqrt(var);
  if (sd < 0.5f) sd = 0.5f;  // a dead flat adc would otherwise give a zero sd and silly thresholds

  int k = (int)(cfg::CAL_PCTL * (n_cl - 1));
  std::nth_element(buf, buf + k, buf + n_cl);
  float contr = buf[k];
  float range = contr - (float)mu;

  if (range < cfg::CAL_MIN_SNR * sd) {
    *why = "clench not much bigger than rest noise (sensor placement?)";
    return false;
  }

  c.rest_mu = (float)mu;
  c.rest_sd = sd;
  c.contr = contr;
  // fraction of range, but never closer to rest than N sd
  c.on = std::max(cfg::ON_FRAC, cfg::ON_MIN_SD * sd / range);
  c.off = std::max(cfg::OFF_FRAC, cfg::OFF_MIN_SD * sd / range);
  if (c.off > 0.8f * c.on) c.off = 0.8f * c.on;  // keep some hysteresis whatever happens
  c.ok = true;
  *why = "";
  return true;
}

static uint32_t ms2t(uint32_t ms, uint32_t hz) { return (ms * hz + 999) / 1000; }

GParams GParams::from_ms(uint32_t hz) {
  GParams p;
  p.min_on = ms2t(cfg::MIN_ON_MS, hz);
  p.hold = ms2t(cfg::HOLD_MS, hz);
  p.release = ms2t(cfg::RELEASE_MS, hz);
  p.refract = ms2t(cfg::REFRACT_MS, hz);
  p.rise_max = ms2t(cfg::RISE_MAX_MS, hz);
  p.max_hold = ms2t(cfg::MAX_HOLD_MS, hz);
  return p;
}

const char *gstate_name(GState s) {
  switch (s) {
    case G_REST: return "REST";
    case G_ONSET: return "ONSET";
    case G_ACTIVE: return "ACTIVE";
    case G_HOLD: return "HOLD";
    case G_REFRACT: return "REFRACT";
    case G_IGNORE: return "IGNORE";
  }
  return "?";
}

const char *gevent_name(GEvent e) {
  switch (e) {
    case EV_NONE: return "NONE";
    case EV_CLICK: return "CLICK";
    case EV_HOLD_START: return "HOLD_START";
    case EV_HOLD_END: return "HOLD_END";
    case EV_SPIKE: return "SPIKE";
    case EV_SLOW: return "SLOW";
    case EV_LONG: return "LONG";
  }
  return "?";
}

void Gesture::reset() {
  st = G_REST;
  t = t0 = t_low = t_ref = lowcnt = 0;
}

GEvent Gesture::step(float a, const Calib &c) {
  t++;
  bool hi = a >= c.on;
  bool lo = a < c.off;
  GEvent ev = EV_NONE;

  switch (st) {
    case G_REST:
      if (lo) t_low = t;
      if (hi) {
        // how long since we were last properly low. a deliberate clench gets
        // from off to on in well under 100ms, lifting a bag ramps up slowly
        if (t - t_low > P.rise_max) {
          st = G_IGNORE;
          lowcnt = 0;
          slow++;
          ev = EV_SLOW;
        } else {
          st = G_ONSET;
          t0 = t;
        }
      }
      break;

    case G_ONSET:
      // no release debounce here on purpose, a spike should die straight away
      if (lo) {
        st = G_REST;
        t_low = t;
        spikes++;
        ev = EV_SPIKE;
      } else if (t - t0 >= P.min_on) {
        st = G_ACTIVE;
        lowcnt = 0;
      }
      break;

    case G_ACTIVE:
      if (lo) {
        if (++lowcnt >= P.release) {
          st = G_REFRACT;
          t_ref = t;
          ev = EV_CLICK;
        }
      } else {
        lowcnt = 0;
        if (t - t0 >= P.hold) {
          st = G_HOLD;
          ev = EV_HOLD_START;
        }
      }
      break;

    case G_HOLD:
      if (lo) {
        if (++lowcnt >= P.release) {
          st = G_REFRACT;
          t_ref = t;
          ev = EV_HOLD_END;
        }
      } else {
        lowcnt = 0;
        if (t - t0 >= P.max_hold) {
          // still "held" after 15s, more likely carrying something.
          // end the hold so the angle stops integrating, then wait for release
          st = G_IGNORE;
          ev = EV_LONG;
        }
      }
      break;

    case G_REFRACT:
      if (t - t_ref >= P.refract) {
        st = G_REST;
        // if the muscle is still up at this point t_low is stale, so REST
        // will see a slow rise and go to IGNORE rather than re-triggering
        if (lo) t_low = t;
      }
      break;

    case G_IGNORE:
      if (lo) {
        if (++lowcnt >= P.release) {
          st = G_REST;
          t_low = t;
        }
      } else {
        lowcnt = 0;
      }
      break;
  }
  return ev;
}
