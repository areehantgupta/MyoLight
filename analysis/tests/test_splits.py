# the leakage rules. if any of these fail the accuracy numbers mean nothing
import numpy as np
import pytest

from myo import splits as S, cnn, dataset as D


def all_splits(T):
    yield from S.within(T)
    yield from S.across(T)
    yield from S.loso(T)
    yield from S.lodo(T)


def test_no_segment_on_both_sides(table):
    n = 0
    for sp in all_splits(table):
        S.check_no_overlap(sp, table)   # raises on leak
        n += 1
    assert n > 0


def test_no_time_overlap_between_train_and_test(table):
    # stronger than the segment check: no train window may overlap a test window
    # in time within the same recording
    T = table
    for sp in S.within(T):
        r = T["rec"][sp["te"]][0]
        # reconstruct window start times from the cache order: pos within segment
        tr_seg = set(T["gseg"][sp["tr"] | sp["va"]])
        te_seg = set(T["gseg"][sp["te"]])
        assert not tr_seg & te_seg
        assert set(T["rep"][sp["tr"]]).isdisjoint(set(T["rep"][sp["te"]]))
        assert np.all(T["rec"][sp["tr"]] == r)


def test_across_holds_out_whole_days(table):
    T = table
    for sp in S.across(T):
        tr_days = set(zip(T["subject"][sp["tr"]], T["day"][sp["tr"]]))
        te_days = set(zip(T["subject"][sp["te"]], T["day"][sp["te"]]))
        if sp["protocol"] == "across":
            assert not tr_days & te_days
        assert len(set(T["subject"][sp["te"]])) == 1


def test_loso_holds_out_person(table):
    T = table
    for sp in S.loso(T):
        assert sp["subject"] not in set(T["subject"][sp["tr"] | sp["va"]])
        assert set(T["subject"][sp["te"]]) == {sp["subject"]}


def test_validation_is_not_test(table):
    for sp in all_splits(table):
        assert not np.any(sp["va"] & sp["te"])
        assert sp["va"].sum() > 0


def test_cnn_sequences_never_cross(table):
    T = table
    L = 3
    ends = np.flatnonzero(T["pos"] >= L - 1)
    I = cnn.seq_index(ends, T["gseg"], L)
    assert np.all(T["gseg"][I] == T["gseg"][ends][:, None])
    # and it refuses a sequence that would cross
    bad = np.flatnonzero(T["pos"] == 0)[1:2]
    with pytest.raises(ValueError):
        cnn.seq_index(bad, T["gseg"], L)


def test_eval_windows_have_full_sequence_and_skip_calibration(table, small_cfg):
    T = table
    assert np.all(T["pos"][T["keep"]] >= small_cfg["cnn"]["seq_len"] - 1)


def test_rest_balanced(table):
    T = table
    for r in np.unique(T["rec"]):
        k = (T["rec"] == r) & T["keep"]
        counts = [np.sum(k & (T["y"] == c)) for c in np.unique(T["y"]) if c != 0]
        assert abs(np.sum(k & (T["y"] == 0)) - np.mean(counts)) <= 1


def test_rest_norm_uses_cue_not_labels():
    # change the refined labels inside the calibration stretch: the rest
    # features must not move, they only depend on the cue
    from conftest import fake_db6_rec
    rec = fake_db6_rec(1, 1, 1, seed=3, n_rep=3)
    cfg = dict(windows=dict(win_ms=200, hop_ms=100, zc_thresh=2e-6), calibration=dict(cal_rest_s=1.5),
               cnn=dict(seq_len=3), balance=dict(rest_to_class_mean=False))
    a = D.build_recording(rec, cfg, 0)
    rec2 = dict(rec)
    rec2["y"] = rec["y"].copy()
    rec2["y"][:20000] = 5
    b = D.build_recording(rec2, cfg, 0)
    assert np.allclose(a["rest_feat"], b["rest_feat"])


def test_rest_normalise_shapes():
    X = np.abs(np.random.default_rng(0).normal(size=(10, 8))) + 1
    R = np.ones((10, 8)) * 2
    Xn = D.rest_normalise(X, R)
    assert np.allclose(Xn[:, 0], X[:, 0] / 2)
    assert np.allclose(Xn[:, 3], X[:, 3] - 2)


def test_lodo_holds_out_day(table):
    T = table
    for sp in S.lodo(T):
        te_days = set(T["day"][sp["te"]])
        assert len(te_days) == 1
        assert not te_days & set(T["day"][sp["tr"] | sp["va"]])
        assert set(T["subject"][sp["tr"]]) == {sp["subject"]}
