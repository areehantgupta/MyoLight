import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def fake_db6_rec(subject, day, time, seed, n_rep=12, fs=2000):
    """a recording laid out like real DB6 (labels 0,1,3,4,6,9,10,11; rest
    carries rep numbers; starts on a movement cue). signal = class-dependent
    noise levels per channel. FAKE - for testing the plumbing only"""
    rng = np.random.default_rng(seed)
    grasps = [1, 3, 4, 6, 9, 10, 11]
    prof = {g: rng.uniform(1, 6, 14) for g in grasps}
    y, rep, cue, amp = [], [], [], []
    for g in grasps:
        for r in range(1, n_rep + 1):
            nm = int(fs * rng.uniform(1.0, 1.4))
            nr = int(fs * rng.uniform(0.8, 1.0))
            y += [g] * nm + [0] * nr
            cue += [g] * nm + [0] * nr
            rep += [r] * (nm + nr)
            amp += [prof[g]] * nm + [np.ones(14)] * nr
    amp = np.array(amp) * rng.uniform(0.7, 1.3) * 2e-6
    emg = (rng.standard_normal(amp.shape) * amp).astype(np.float32)
    return dict(emg=emg, y=np.array(y, np.int16), rep=np.array(rep, np.int16), cue=np.array(cue, np.int16),
                subject=subject, day=day, time=time, fs=fs, path="fake")


@pytest.fixture(scope="session")
def small_cfg(tmp_path_factory):
    d = tmp_path_factory.mktemp("cache")
    return dict(seed=1, data=dict(cache_dir=str(d), mat_dir=str(d / "none"), zip_dir=str(d / "none")),
                windows=dict(win_ms=200, hop_ms=100, zc_thresh=2e-6),
                balance=dict(rest_to_class_mean=True), calibration=dict(cal_rest_s=2.0),
                channels=dict(single=0, single_reason="test"),
                cnn=dict(seq_len=3, epochs=2, patience=1, batch=64, lr=2e-3, width=8, dropout=0.0),
                logreg=dict(C=1.0, max_iter=200))


@pytest.fixture(scope="session")
def table(small_cfg):
    from myo import dataset as D
    cache = Path(small_cfg["data"]["cache_dir"])
    k = 0
    for s in (1, 2, 3):
        for d in (1, 2):
            for t in (1, 2):
                rec = fake_db6_rec(s, d, t, seed=k, n_rep=6)
                k += 1
                wt = D.build_recording(rec, small_cfg, seed_base=k)
                np.savez(cache / f"S{s}_D{d}_T{t}.npz", subject=s, day=d, time=t, **wt)
    return D.load_cache(cache)
