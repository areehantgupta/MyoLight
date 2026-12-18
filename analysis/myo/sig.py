
import numpy as np
from scipy.signal import lfilter, lfilter_zi

Q = 1 / np.sqrt(2)
HP_HZ = 20.0
ENV_HZ = 10.0     # keep equal to cfg.h ENV_HZ


def _rbj(kind, fc, fs):
    w = 2 * np.pi * fc / fs
    c, al = np.cos(w), np.sin(w) / (2 * Q)
    a0 = 1 + al
    if kind == "lp":
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2]) / a0
    else:
        b = np.array([(1 + c) / 2, -(1 + c), (1 + c) / 2]) / a0
    a = np.array([1, -2 * c / a0, (1 - al) / a0])
    return b, a


def highpass(x, fs=1000, fc=HP_HZ, x0=None):
    b, a = _rbj("hp", fc, fs)
    x = np.asarray(x, float)
    if x0 is None:
        x0 = x[0] if len(x) else 0
    zi = lfilter_zi(b, a) * x0
    return lfilter(b, a, x, zi=zi)[0]


def envelope(x_hp, fs=1000, fc=ENV_HZ):
    b, a = _rbj("lp", fc, fs)
    return lfilter(b, a, np.abs(x_hp))
