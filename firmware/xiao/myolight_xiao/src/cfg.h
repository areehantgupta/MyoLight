#pragma once
// all the tunable numbers live here so they're not scattered through the code.
// times are in ms, the gesture code converts to ticks itself.
// none of these have been tuned on recorded data yet - they're starting points,
// the MyoLight recordings are what should set them

#include <stdint.h>

namespace cfg {

// --- sampling
constexpr uint32_t FS_HZ = 1000;      // emg sample rate
constexpr uint32_t TICK_HZ = 200;     // gesture state machine rate
constexpr uint32_t DECIM = FS_HZ / TICK_HZ;   // 5 samples per tick
constexpr float DT = 1.0f / TICK_HZ;

// --- emg filtering
// HP removes the MyoWare mid-rail offset (~1.65V) and slow motion artefact.
// 20Hz is the usual lower edge for surface emg
constexpr float HP_HZ = 20.0f;
// envelope LP. lower = smoother but laggier. started at 6Hz, but the 6Hz
// envelope stretches a 15ms artefact spike to >100ms above threshold and the
// duration check can't tell it from a clench (host_tests spike test). 10Hz with
// MIN_ON 100 passes everything in the synthetic tests, 15Hz was too noisy for
// the slow-ramp check. synthetic only - recheck on real recordings
constexpr float ENV_HZ = 10.0f;

// --- calibration
constexpr uint32_t CAL_REST_MS = 3000;
constexpr uint32_t CAL_CLENCH_MS = 4000;
constexpr uint32_t CAL_TWIST_MS = 4000;
constexpr float CAL_PCTL = 0.95f;     // contraction level = 95th pct of clench phase, not max (one spike would set it)
constexpr float CAL_MIN_SNR = 5.0f;   // (contraction - rest) must be > this * rest sd or cal is rejected

// thresholds as fraction of (contraction - rest)
constexpr float ON_FRAC = 0.30f;
constexpr float OFF_FRAC = 0.15f;     // hysteresis: off < on
// and never closer to the rest level than this many rest sd's
constexpr float ON_MIN_SD = 4.0f;
constexpr float OFF_MIN_SD = 2.0f;

// --- gesture timing
constexpr uint32_t MIN_ON_MS = 100;    // shorter than this above threshold = spike
constexpr uint32_t HOLD_MS = 450;      // longer than this = hold not click
constexpr uint32_t RELEASE_MS = 40;    // must stay below off this long to count as released
constexpr uint32_t REFRACT_MS = 300;   // dead time after a click / hold end
constexpr uint32_t RISE_MAX_MS = 150;  // off->on must happen faster than this, slow ramps (picking things up) are ignored.
                                       // 250 let a 2s ramp through because noise keeps dipping below off
constexpr uint32_t MAX_HOLD_MS = 15000;// holds longer than this probably aren't the user adjusting the light

// --- gyro / twist
constexpr float STILL_DPS = 3.0f;      // all axes within this of the bias = still, ok to update bias
constexpr float BIAS_ALPHA = 0.002f;   // ~2.5s time constant at 200Hz
constexpr float AXIS_MOTION_DPS = 20.0f; // only learn the axis from real rotation
constexpr float AXIS_BETA = 0.02f;
constexpr float DEADBAND_DPS = 1.0f;
constexpr float DEG_FULL = 90.0f;      // degrees of twist to sweep 0->255

// --- ble
constexpr uint32_t TX_MIN_MS = 20;     // max 50 writes/s, plenty for a light

}  // namespace cfg
