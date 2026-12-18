# end to end on fake data: runs, writes files, scores above chance on the easy
# fake signal. says nothing about real accuracy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from myo import run_db6, mlog, replay, myodata, sig

HERE = Path(__file__).resolve().parents[1]


def test_run_db6_linear(table, small_cfg, tmp_path):
    run_db6.run(small_cfg, tmp_path, ["lda", "logreg"], ["within", "across", "loso"], ["all", "single"],
                ["none", "rest"], log=lambda s: None)
    df = pd.read_csv(tmp_path / "folds.csv")
    assert set(df.protocol) == {"within", "across", "same_day", "loso"}
    assert df[(df.chans == "all") & (df.protocol == "within")].acc.mean() > 0.3
    # resume: running again adds nothing
    n = len(df)
    run_db6.run(small_cfg, tmp_path, ["lda"], ["within"], ["all"], ["none"], log=lambda s: None)
    assert len(pd.read_csv(tmp_path / "folds.csv")) == n


def test_run_db6_cnn_one_protocol(table, small_cfg, tmp_path):
    pytest.importorskip("torch")
    run_db6.run(small_cfg, tmp_path, ["cnn"], ["loso"], ["all"], ["none"], log=lambda s: None)
    df = pd.read_csv(tmp_path / "folds.csv")
    assert len(df) == 3 and df.acc.notna().all()


@pytest.fixture(scope="module")
def synth_logs(tmp_path_factory):
    d = tmp_path_factory.mktemp("logs")
    subprocess.run([sys.executable, str(HERE / "scripts/make_synthetic_logs.py"), "--out", str(d),
                    "--people", "2", "--days", "2"], check=True, capture_output=True)
    return d


def test_parser_handles_corruption(synth_logs, tmp_path):
    src = sorted(synth_logs.glob("*.log"))[0]
    lines = src.read_text().splitlines()
    good = mlog.parse(src)
    # damage: cut a line in half, flip a char, delete a run of lines, add junk
    lines[100] = lines[100][:20]
    lines[200] = lines[200].replace(",", ";", 1)
    del lines[300:310]
    lines.insert(50, "garbage that isn't a record")
    p = tmp_path / "bad.log"
    p.write_text("\n".join(lines) + "\n")
    r = mlog.parse(p)
    reasons = [x[1] for x in r.problems]
    assert reasons.count("checksum") >= 3
    assert any("gaps" in x for x in reasons)
    assert r.block.max() >= 1
    assert len(r.tick) < len(good.tick)
    assert r.meta["pid"] == good.meta["pid"]


def test_python_filter_matches_firmware(synth_logs):
    # sig.py must give the same envelope as the C++ chain (via replay --dump)
    r = mlog.parse(sorted(synth_logs.glob("*.log"))[0])
    cal = replay.calibrate(r)
    _, d = replay.run(r, cal, dump=True)
    a_cpp = d[:, 1]
    env = replay.offline_env(r)
    a_py = (env - cal["rest_mu"]) / (cal["contr"] - cal["rest_mu"])
    a_py = a_py[200:200 + len(a_cpp)]
    assert np.max(np.abs(a_py - a_cpp)) < 2e-3   # float32 vs float64


def test_labels_and_windows(synth_logs):
    r = mlog.parse(sorted(synth_logs.glob("*.log"))[0])
    wt = myodata.window_table(r, 8.0)
    classes = set(np.unique(wt["y"]))
    assert classes == set(range(5))
    found = wt["contr"]["clench"]
    assert sum(f[1] is not None for f in found) >= 45   # 50 cued, synthetic always responds


def test_device_compare_runs(synth_logs, tmp_path):
    from myo import devcompare
    recs = devcompare.load_all(synth_logs, 8.0, allow_synthetic=True)
    df = devcompare.run(recs, ["lda"], {})
    s = devcompare.summarise(df)
    assert "state_machine" in s.index.get_level_values(0)


def test_refuses_synthetic_by_default(synth_logs):
    from myo import devcompare
    with pytest.raises(SystemExit):
        devcompare.load_all(synth_logs, 8.0)


def test_predictions_load():
    from myo import report_db6
    p = report_db6.load_predictions()
    assert p["db6"]["accuracy"]["within_all"] == [65.0, 75.0]


def test_export_header_compiles_and_matches(synth_logs, tmp_path):
    # export an LDA, compile it with feats.cpp, check C++ and sklearn agree
    out = tmp_path / "decoder_params.h"
    subprocess.run([sys.executable, str(HERE / "scripts/export_decoder.py"), str(synth_logs), "--synthetic",
                    "--out", str(out)], check=True, capture_output=True)
    src = HERE.parent / "firmware/xiao/myolight_xiao"
    (tmp_path / "src").mkdir()
    for f in ("feats.h", "feats.cpp"):
        (tmp_path / "src" / f).write_text((src / "src" / f).read_text())
    (tmp_path / "t.cpp").write_text('''#include <stdio.h>
#include "decoder_params.h"
int main(){ float f[4]; while (scanf("%f %f %f %f",&f[0],&f[1],&f[2],&f[3])==4) printf("%d\\n", lin_predict(DEC_MODEL,f,0)); }''')
    exe = tmp_path / "t"
    subprocess.run(["g++", "-O1", "-I", str(tmp_path), "-o", str(exe), str(tmp_path / "t.cpp"),
                    str(tmp_path / "src/feats.cpp")], check=True)
    from myo import devcompare
    from sklearn.preprocessing import StandardScaler
    recs = devcompare.load_all(synth_logs, 8.0, allow_synthetic=True)
    X = np.vstack([r["wt"]["X"] for r in recs])
    y = np.concatenate([r["wt"]["y"] for r in recs])
    sc = StandardScaler().fit(X)
    clf = devcompare.make_model("lda", 4, {}).fit(sc.transform(X), y)
    sample = X[::50]
    py = clf.predict(sc.transform(sample))
    res = subprocess.run([str(exe)], input="\n".join(" ".join(f"{v:.9g}" for v in row) for row in sample),
                         capture_output=True, text=True, check=True)
    cpp = np.array([int(v) for v in res.stdout.split()])
    assert np.mean(cpp == py) > 0.995    # float32 ties can flip the odd one
