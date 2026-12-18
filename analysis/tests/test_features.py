import numpy as np
import pytest

from myo import features as F


def test_fast_matches_slow():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1e-5, (5000, 3))
    ws = np.arange(0, 5000 - 400, 200)
    fast = F.td_features(x, ws, 400, 2e-6)
    for i, s in enumerate(ws):
        assert np.allclose(fast[i], F.td_features_slow(x[s:s + 400], 2e-6), rtol=1e-6, atol=1e-12)


def test_hand_example_same_as_firmware():
    # identical numbers to host_tests test_feats(), so python and C++ agree
    x = np.array([1, -2, 3, 3, -0.5, 0.2, 0, -1.0])
    f = F.td_features(x, np.array([0]), 8, 1.0)[0]
    assert f[0] == pytest.approx(np.sqrt((1 + 4 + 9 + 9 + .25 + .04 + 0 + 1) / 8))
    assert f[1] == pytest.approx(10.7 / 8)
    assert f[2] == pytest.approx(13.4)
    assert f[3] == 3


def test_windows_stay_inside_segments():
    y = np.array([0] * 1000 + [1] * 650 + [0] * 1000)
    rep = np.array([1] * 2650)
    s, e = F.segments(y, rep)
    ws, si, pos = F.window_starts(s, e, 400, 200)
    for w, k in zip(ws, si):
        assert s[k] <= w and w + 400 <= e[k]
        assert len(set(y[w:w + 400])) == 1
    # the 650 sample grasp fits windows at 0 and 200 only
    assert np.sum(y[ws] == 1) == 2


def test_segment_on_rep_change():
    y = np.zeros(100, int)
    rep = np.array([1] * 50 + [2] * 50)
    s, e = F.segments(y, rep)
    assert list(s) == [0, 50] and list(e) == [50, 100]
