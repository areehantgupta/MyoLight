#include "feats.h"
#include <math.h>

void td_feats(const float *x, int n, float zc_thresh, float out[4]) {
  double ss = 0, sa = 0, wl = 0;
  int zc = 0;
  for (int i = 0; i < n; i++) {
    ss += (double)x[i] * x[i];
    sa += fabsf(x[i]);
    if (i) {
      float d = x[i] - x[i - 1];
      wl += fabsf(d);
      // sign change AND a big enough step, so noise around zero doesn't count
      if (x[i] * x[i - 1] < 0 && fabsf(d) >= zc_thresh) zc++;
    }
  }
  out[0] = (float)sqrt(ss / n);
  out[1] = (float)(sa / n);
  out[2] = (float)wl;
  out[3] = (float)zc;
}

int lin_predict(const LinModel &m, const float *f, float *scores_out) {
  int best = 0;
  float bs = -1e30f;
  for (int c = 0; c < m.n_cls; c++) {
    float s = m.b[c];
    const float *w = m.W + c * m.n_feat;
    for (int j = 0; j < m.n_feat; j++) s += w[j] * (f[j] - m.mu[j]) / m.sd[j];
    if (scores_out) scores_out[c] = s;
    if (s > bs) { bs = s; best = c; }
  }
  return m.labels ? m.labels[best] : best;
}
