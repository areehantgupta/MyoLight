#pragma once
#include <stdint.h>

// same four features as analysis/myo/features.py - keep the two in step.
// x = offset-removed samples (the HP output), n = window length
// out = {rms, mav, wl, zc}
void td_feats(const float *x, int n, float zc_thresh, float out[4]);

// linear decoder (LDA or logistic regression exported from python by
// analysis/scripts/export_decoder.py). scores = W * ((f - mu) / sd) + b, argmax
struct LinModel {
  int n_feat, n_cls;
  const float *mu, *sd, *W, *b;   // W is n_cls x n_feat, row major
  const int *labels;
};
int lin_predict(const LinModel &m, const float *f, float *scores_out /*may be null*/);
