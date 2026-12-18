"""windowing + the four time domain features.

window: 200 ms, hop 100 ms (50% overlap). windows never cross a segment
boundary - a segment is a run of samples with one label and one repetition,
so every window has exactly one label and one group.

per channel, x = the window's samples (offset already removed):
  rms = sqrt(mean(x^2))
  mav = mean(|x|)
  wl  = sum(|x[i] - x[i-1]|)        
  zc  = count of i where x[i]*x[i-1] < 0 and |x[i]-x[i-1]| >= zc_thresh
feature order in the output: ch0_rms ch0_mav ch0_wl ch0_zc ch1_rms ...
"""
import numpy as np

FEATS = ("rms", "mav", "wl", "zc")


def segments(*label_arrays):
    # start/stop of runs where every array keeps the same value
    n = len(label_arrays[0])
    change = np.zeros(n, bool)
    change[0] = True
    for a in label_arrays:
        a = np.asarray(a).ravel()
        change[1:] |= a[1:] != a[:-1]
    starts = np.flatnonzero(change)
    stops = np.append(starts[1:], n)
    return starts, stops


def window_starts(starts, stops, win, hop):
    """window start indices inside each segment.
    returns (win_start, seg_index, pos_in_segment)"""
    ws, si, pos = [], [], []
    for k, (a, b) in enumerate(zip(starts, stops)):
        if b - a < win:
            continue
        s = np.arange(a, b - win + 1, hop)
        ws.append(s)
        si.append(np.full(len(s), k))
        pos.append(np.arange(len(s)))
    if not ws:
        e = np.zeros(0, int)
        return e, e, e
    return np.concatenate(ws), np.concatenate(si), np.concatenate(pos)


def td_features(x, win_start, win, zc_thresh):
    """x: (n_samples, n_ch) float. returns (n_win, n_ch*4) float64"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    nw, nch = len(win_start), x.shape[1]
    out = np.empty((nw, nch, 4))
    if nw == 0:
        return out.reshape(0, nch * 4)

    # cumulative sums make rms/mav/wl O(n) whatever the overlap.
    # float64 matters here, float32 cumsum over 1.4M samples loses the small windows
    d = np.diff(x, axis=0)
    ad = np.abs(d)
    zc = ((x[1:] * x[:-1]) < 0) & (ad >= zc_thresh)
    c2 = np.vstack([np.zeros((1, nch)), np.cumsum(x * x, axis=0)])
    c1 = np.vstack([np.zeros((1, nch)), np.cumsum(np.abs(x), axis=0)])
    cw = np.vstack([np.zeros((1, nch)), np.cumsum(ad, axis=0)])
    cz = np.vstack([np.zeros((1, nch)), np.cumsum(zc, axis=0)])

    a = win_start
    b = win_start + win
    out[:, :, 0] = np.sqrt(np.maximum(c2[b] - c2[a], 0) / win)
    out[:, :, 1] = (c1[b] - c1[a]) / win
    # diffs inside the window are d[a .. b-2]
    out[:, :, 2] = cw[b - 1] - cw[a]
    out[:, :, 3] = cz[b - 1] - cz[a]
    return out.reshape(nw, nch * 4)


def td_features_slow(xw, zc_thresh):
    # straightforward version, only used by the tests to check the fast one
    xw = np.asarray(xw, float)
    if xw.ndim == 1:
        xw = xw[:, None]
    res = []
    for c in range(xw.shape[1]):
        v = xw[:, c]
        dd = np.diff(v)
        res += [np.sqrt(np.mean(v ** 2)), np.mean(np.abs(v)), np.sum(np.abs(dd)),
                np.sum((v[1:] * v[:-1] < 0) & (np.abs(dd) >= zc_thresh))]
    return np.array(res)


def feature_names(ch_names):
    return [f"{c}_{f}" for c in ch_names for f in FEATS]
