// nRF52840 register level SAADC + TIMER. Not analogRead(): that reconfigures the
// SAADC every call and its timing depends on whatever loop() is doing.
//
// TIMER4 because the softdevice owns TIMER0 and the Adafruit core / FreeRTOS
// uses some of the others. if the linker complains that TIMER4_IRQHandler is
// already defined, something else grabbed it - TIMER3 is the next one to try.

#include <Arduino.h>
#include "adc_nrf.h"
#include "src/cfg.h"
#include "src/emgfilt.h"

#define RING 64   // power of 2. 64 ticks = 320ms of slack for loop()

static EmgChain chain;
static volatile TickBlock ring[RING];
static volatile uint32_t head = 0, tail = 0, overruns = 0;
static volatile int16_t result;   // EasyDMA target
static TickBlock cur;
static uint8_t k = 0;
static uint32_t tick_idx = 0;

void adc_begin(uint8_t ain, float offset_guess) {
  chain.init(cfg::FS_HZ, cfg::HP_HZ, cfg::ENV_HZ, offset_guess);

  NRF_SAADC->ENABLE = 0;
  NRF_SAADC->RESOLUTION = SAADC_RESOLUTION_VAL_12bit;
  NRF_SAADC->OVERSAMPLE = 0;
  // gain 1/6 with the 0.6V internal ref -> 0..3.6V full scale, covers the 3.3V MyoWare output
  NRF_SAADC->CH[0].CONFIG = (SAADC_CH_CONFIG_GAIN_Gain1_6 << SAADC_CH_CONFIG_GAIN_Pos) |
                            (SAADC_CH_CONFIG_REFSEL_Internal << SAADC_CH_CONFIG_REFSEL_Pos) |
                            (SAADC_CH_CONFIG_TACQ_10us << SAADC_CH_CONFIG_TACQ_Pos) |
                            (SAADC_CH_CONFIG_MODE_SE << SAADC_CH_CONFIG_MODE_Pos);
  NRF_SAADC->CH[0].PSELP = ain + 1;   // PSELP 1 = AIN0, 2 = AIN1 ...
  NRF_SAADC->CH[0].PSELN = SAADC_CH_PSELN_PSELN_NC;
  NRF_SAADC->RESULT.PTR = (uint32_t)&result;
  NRF_SAADC->RESULT.MAXCNT = 1;
  NRF_SAADC->ENABLE = 1;

  // offset calibration once at start up
  NRF_SAADC->EVENTS_CALIBRATEDONE = 0;
  NRF_SAADC->TASKS_CALIBRATEOFFSET = 1;
  while (!NRF_SAADC->EVENTS_CALIBRATEDONE) {}
  NRF_SAADC->EVENTS_CALIBRATEDONE = 0;

  NRF_TIMER4->TASKS_STOP = 1;
  NRF_TIMER4->MODE = TIMER_MODE_MODE_Timer;
  NRF_TIMER4->BITMODE = TIMER_BITMODE_BITMODE_32Bit;
  NRF_TIMER4->PRESCALER = 4;               // 16MHz / 2^4 = 1MHz
  NRF_TIMER4->CC[0] = 1000000 / cfg::FS_HZ;
  NRF_TIMER4->SHORTS = TIMER_SHORTS_COMPARE0_CLEAR_Msk;
  NRF_TIMER4->INTENSET = TIMER_INTENSET_COMPARE0_Msk;
  // 0, 1 and 4 belong to the softdevice. 3 keeps us above the ble task
  NVIC_SetPriority(TIMER4_IRQn, 3);
  NVIC_ClearPendingIRQ(TIMER4_IRQn);
  NVIC_EnableIRQ(TIMER4_IRQn);
  NRF_TIMER4->TASKS_CLEAR = 1;
  NRF_TIMER4->TASKS_START = 1;
}

static int16_t sample_once() {
  NRF_SAADC->EVENTS_END = 0;
  NRF_SAADC->TASKS_START = 1;
  NRF_SAADC->TASKS_SAMPLE = 1;
  // ~12us with tacq 10us. short enough to busy wait in the isr
  while (!NRF_SAADC->EVENTS_END) {}
  NRF_SAADC->EVENTS_END = 0;
  int16_t v = result;
  return v < 0 ? 0 : v;   // SE mode can give small negatives near 0V
}

extern "C" void TIMER4_IRQHandler(void) {
  if (!NRF_TIMER4->EVENTS_COMPARE[0]) return;
  NRF_TIMER4->EVENTS_COMPARE[0] = 0;

  int16_t v = sample_once();
  float e = chain.push(v);
  cur.raw[k] = v;
  cur.hp[k] = chain.hp();
  if (++k < cfg::DECIM) return;

  k = 0;
  cur.env = e;
  cur.idx = tick_idx++;
  uint32_t h = head;
  if (h - tail >= RING) {
    overruns++;   // loop() fell behind; drop this tick rather than block
    return;
  }
  volatile TickBlock &dst = ring[h & (RING - 1)];
  dst.idx = cur.idx;
  dst.env = cur.env;
  for (int i = 0; i < 5; i++) { dst.raw[i] = cur.raw[i]; dst.hp[i] = cur.hp[i]; }
  __DMB();
  head = h + 1;
}

bool adc_pop(TickBlock &out) {
  uint32_t t = tail;
  if (t == head) return false;
  volatile TickBlock &src = ring[t & (RING - 1)];
  out.idx = src.idx;
  out.env = src.env;
  for (int i = 0; i < 5; i++) { out.raw[i] = src.raw[i]; out.hp[i] = src.hp[i]; }
  __DMB();
  tail = t + 1;
  return true;
}

uint32_t adc_overruns() { return overruns; }
