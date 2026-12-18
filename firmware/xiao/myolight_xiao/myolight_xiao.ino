// MyoLight wearable - XIAO nRF52840 Sense
// board: "Seeed XIAO nRF52840 Sense" from the Seeed nRF52 Boards package (the
// non-mbed one, needed for Bluefruit). libs: Seeed Arduino LSM6DS3.
//
// isr (1kHz): adc -> HP -> |x| -> LP envelope, every 5th sample a TickBlock
// loop (200Hz, driven by the ring buffer): calibration / gesture fsm / gyro / ble / log
//
// serial commands (115200, though usb cdc ignores baud):
//   c  recalibrate    q  quiet (events only)    l  loud (tick lines, default)

#include <Arduino.h>
#include <LSM6DS3.h>
#include <Wire.h>
#include "adc_nrf.h"
#include "link.h"
#include "src/cfg.h"
#include "src/gesture.h"
#include "src/twist.h"
#include "src/logline.h"
#include "src/feats.h"

static_assert(cfg::DECIM == 5, "TickBlock holds exactly 5 samples");

#define FW_VERSION 1
#define EMG_AIN 0          // A0 on the XIAO is P0.02 = AIN0. change if the MyoWare RAW pin went elsewhere
#define OFFSET_GUESS 2048  // MyoWare RAW sits at mid supply ~ half scale. only used to pre-load the HP filter

// runs the exported LDA/logreg next to the state machine and logs what it
// thinks (D lines). it never drives the lamp. needs decoder_params.h from
// analysis/scripts/export_decoder.py
#define USE_SHADOW_DECODER 0

#if USE_SHADOW_DECODER
#include "decoder_params.h"
static float hpwin[200];
static int hpw = 0;
#endif

LSM6DS3 imu(I2C_MODE, 0x6A);

static Calib cal;
static Calibrator calr;
static Gesture fsm;
static Twist tw;
static Lamp lamp;
static TxGate gate(cfg::TX_MIN_MS);
static LogLine ll;
static bool loud = true;
static bool imu_ok = false;

enum Mode { M_CAL_REST, M_CAL_CLENCH, M_CAL_TWIST, M_RUN };
static Mode mode = M_CAL_REST;
static uint32_t mode_t0 = 0;
static float gsum[3];
static uint32_t gn = 0;

static uint32_t ms2ticks(uint32_t ms) { return ms * cfg::TICK_HZ / 1000; }

static void emit(const char *s) { Serial.write(s); }

static void log_event(uint32_t tick, const char *name, int arg) {
  ll.start('E');
  ll.add("%lu", (unsigned long)tick);
  ll.add("%s", name);
  ll.add("%d", arg);
  emit(ll.finish());
}

static void log_phase(uint32_t tick, const char *ph) {
  ll.start('P');
  ll.add("%lu", (unsigned long)tick);
  ll.add("%s", ph);
  emit(ll.finish());
}

static void enter(Mode m, uint32_t tick) {
  mode = m;
  mode_t0 = tick;
  switch (m) {
    case M_CAL_REST:
      calr.begin_rest();
      gsum[0] = gsum[1] = gsum[2] = 0;
      gn = 0;
      log_phase(tick, "REST");
      break;
    case M_CAL_CLENCH:
      calr.begin_clench();
      log_phase(tick, "CLENCH");
      break;
    case M_CAL_TWIST:
      tw.start_hold();
      log_phase(tick, "TWIST");
      break;
    case M_RUN:
      fsm.reset();
      log_phase(tick, "RUN");
      break;
  }
}

static void read_gyro(float g[3]) {
  if (!imu_ok) { g[0] = g[1] = g[2] = 0; return; }
  g[0] = imu.readFloatGyroX();
  g[1] = imu.readFloatGyroY();
  g[2] = imu.readFloatGyroZ();
}

static void calibration_tick(const TickBlock &b, const float g[3]) {
  uint32_t el = b.idx - mode_t0;
  if (mode == M_CAL_REST) {
    calr.add_rest(b.env);
    for (int i = 0; i < 3; i++) gsum[i] += g[i];
    gn++;
    if (el >= ms2ticks(cfg::CAL_REST_MS)) {
      float bias[3] = {gsum[0] / gn, gsum[1] / gn, gsum[2] / gn};
      tw.set_bias(bias);
      enter(M_CAL_CLENCH, b.idx);
    }
  } else if (mode == M_CAL_CLENCH) {
    calr.add_clench(b.env);
    if (el >= ms2ticks(cfg::CAL_CLENCH_MS)) {
      const char *why = "";
      Calib nc = cal;
      bool ok = calr.finish(nc, &why);
      if (ok) cal = nc;
      ll.start('C');
      ll.add("%lu", (unsigned long)b.idx);
      ll.add("%.2f", cal.rest_mu);
      ll.add("%.3f", cal.rest_sd);
      ll.add("%.2f", cal.contr);
      ll.add("%.4f", cal.on);
      ll.add("%.4f", cal.off);
      ll.add("%d", ok ? 1 : 0);
      ll.add("%s", ok ? "ok" : why);
      emit(ll.finish());
      if (!ok && !cal.ok) {
        // never had a good calibration, nothing sensible to run on. go again
        enter(M_CAL_REST, b.idx);
        return;
      }
      enter(imu_ok ? M_CAL_TWIST : M_RUN, b.idx);
    }
  } else if (mode == M_CAL_TWIST) {
    // user holds a clench and turns the way they want "brighter" to be
    tw.update(g, cfg::DT, false);
    if (el >= ms2ticks(cfg::CAL_TWIST_MS)) {
      float a = tw.angle;
      if (fabsf(a) > 15) tw.learn_direction();   // ignore it if they barely moved
      tw.end_hold();
      log_event(b.idx, "TWIST_DIR", (int)(tw.sign * a));
      enter(M_RUN, b.idx);
    }
  }
}

#if USE_SHADOW_DECODER
static void shadow(const TickBlock &b) {
  for (int i = 0; i < 5; i++) { hpwin[hpw] = b.hp[i]; hpw = (hpw + 1) % 200; }
  if (b.idx % 20) return;   // 100ms hop, same as the python windows
  float x[200], f[4];
  for (int i = 0; i < 200; i++) x[i] = hpwin[(hpw + i) % 200];
  td_feats(x, 200, DEC_ZC_THRESH, f);
  int cls = lin_predict(DEC_MODEL, f, nullptr);
  ll.start('D');
  ll.add("%lu", (unsigned long)b.idx);
  ll.add("%d", cls);
  emit(ll.finish());
}
#endif

static void run_tick(const TickBlock &b, const float g[3]) {
  float a = cal.norm(b.env);
  GEvent ev = fsm.step(a, cal);
  // bias only updates when the fsm thinks the arm is resting
  tw.update(g, cfg::DT, fsm.state() == G_REST);

  switch (ev) {
    case EV_CLICK:
      lamp.click();
      break;
    case EV_HOLD_START:
      lamp.hold_start();
      tw.start_hold();
      break;
    case EV_HOLD_END:
    case EV_LONG:
      tw.end_hold();
      break;
    default:
      break;
  }
  if (tw.holding) lamp.hold_angle(tw.angle, cfg::DEG_FULL);
  if (ev != EV_NONE) log_event(b.idx, gevent_name(ev), lamp.out());
}

static void handle_serial(uint32_t tick) {
  while (Serial.available()) {
    int c = Serial.read();
    if (c == 'c') enter(M_CAL_REST, tick);
    else if (c == 'q') loud = false;
    else if (c == 'l') loud = true;
  }
}

void setup() {
  Serial.begin(115200);
  uint32_t t = millis();
  while (!Serial && millis() - t < 2000) {}   // don't hang forever when on battery

#ifdef PIN_LSM6DS3TR_C_POWER
  pinMode(PIN_LSM6DS3TR_C_POWER, OUTPUT);
  digitalWrite(PIN_LSM6DS3TR_C_POWER, HIGH);
  delay(10);
#endif
  imu.settings.gyroRange = 1000;       // fast wrist turns go past 500 dps
  imu.settings.gyroSampleRate = 416;   // > 2x our 200Hz read rate
  imu_ok = imu.begin() == 0;

  link_begin();

  Serial.print("# myolight fw=");
  Serial.print(FW_VERSION);
  Serial.print(" fs=1000 tick_hz=200 adc_bits=12 imu=");
  Serial.println(imu_ok ? "ok" : "missing");

  fsm.init(GParams::from_ms(cfg::TICK_HZ));
  adc_begin(EMG_AIN, OFFSET_GUESS);
  enter(M_CAL_REST, 0);
}

void loop() {
  TickBlock b;
  uint32_t last_idx = 0;
  bool any = false;
  while (adc_pop(b)) {
    any = true;
    last_idx = b.idx;
    float g[3];
    // gyro is read here not in the isr - i2c can't go in an interrupt.
    // if loop fell behind the backlog gets slightly late gyro values, ok
    read_gyro(g);

    if (mode == M_RUN) run_tick(b, g);
    else calibration_tick(b, g);
#if USE_SHADOW_DECODER
    shadow(b);
#endif

    if (loud) {
      ll.start('T');
      ll.add("%lu", (unsigned long)b.idx);
      ll.add("%d,%d,%d,%d,%d", b.raw[0], b.raw[1], b.raw[2], b.raw[3], b.raw[4]);
      ll.add("%.2f", b.env);
      ll.add("%.2f,%.2f,%.2f", g[0], g[1], g[2]);
      ll.add("%d", mode == M_RUN ? (int)fsm.state() : 10 + (int)mode);
      ll.add("%.1f", tw.angle);
      ll.add("%d", lamp.out());
      emit(ll.finish());
    }
  }
  if (!any) return;

  handle_serial(last_idx);

  if (link_came_up()) {
    gate.link_up();
    log_event(last_idx, "LINK_UP", 0);
  }
  static bool was_up = false;
  bool up = link_ready();
  if (was_up && !up) log_event(last_idx, "LINK_DOWN", link_last_reason());
  was_up = up;

  uint8_t v = lamp.out();
  uint32_t now = millis();
  if (gate.want(now, v, up)) {
    if (link_write(v)) gate.sent(now, v);
  }

  static uint32_t last_over = 0;
  uint32_t ov = adc_overruns();
  if (ov != last_over) {
    log_event(last_idx, "OVERRUN", (int)(ov - last_over));
    last_over = ov;
  }
}
