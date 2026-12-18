#pragma once
// deterministic fake emg / gyro for the host tests. own LCG + box-muller so the
// numbers are identical on every machine and compiler (std::normal_distribution isn't)
#include <math.h>
#include <stdint.h>
#include <vector>

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 6364136223846793005ULL + 1442695040888963407ULL) {}
  double uni() {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return ((s >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  }
  double gauss() { return sqrt(-2 * log(uni())) * cos(2 * M_PI * uni()); }
};

// emg at 1kHz around a mid-rail offset. amp(t) is the contraction level (adc
// counts of noise sd), gaussian noise is a fair stand-in for surface emg
// over a 200ms window, it's what the envelope sees that matters here
struct EmgSynth {
  Rng r;
  double offset = 2048, rest_sd = 6;
  explicit EmgSynth(uint64_t seed) : r(seed) {}
  int16_t sample(double amp) {
    double v = offset + (rest_sd + amp) * r.gauss();
    if (v < 0) v = 0;
    if (v > 4095) v = 4095;
    return (int16_t)lrint(v);
  }
};

// a "script": list of (duration ms, amplitude) pieces
struct Piece { int ms; double amp; };
inline std::vector<double> script(std::initializer_list<Piece> ps) {
  std::vector<double> a;
  for (auto &p : ps) for (int i = 0; i < p.ms; i++) a.push_back(p.amp);
  return a;
}
