# analysis

Shared code for both datasets. DB6 and MyoLight logs both end up as windows → the same `features.td_features` → the same models.

```
myo/
  features.py     windows inside segments + rms/mav/wl/zc (same maths as firmware feats.cpp)
  db6.py          DB6 .mat loader, `python -m myo.db6 inspect <dir>`
  dataset.py      feature cache, evaluation mask, rest balance, session-rest normalisation
  splits.py       within / across-day / same-day / loso, leakage checks
  cnn.py          1D CNN over sequences of feature vectors (never raw emg)
  run_db6.py      the DB6 experiment, resumable
  report_db6.py   tables, plots, predictions vs results
  sig.py          python copy of the firmware filters
  mlog.py         MyoLight serial log parser
  replay.py       runs logs through the real firmware C++ (firmware/host_tests/replay)
  myodata.py      MyoLight logs -> labelled windows (rest/clench/hold/typing/lift)
  devcompare.py   state machine vs LDA / logreg / CNN, as device events
  brightness.py   EMG amplitude vs IMU angle for brightness, with the decision rule
scripts/
  db6_features.py       build the DB6 cache (straight from the zips)
  choose_channel.py     the single-channel table
  record.py             record a labelled session from the band
  validate_logs.py      check recordings, export an index
  export_decoder.py     LDA/logreg -> firmware decoder_params.h
  make_synthetic_logs.py  FAKE logs for testing (marked, refused unless --synthetic)
configs/db6.toml  every DB6 setting, copied into results/db6/*/run_info.json
tests/            pytest: features, leakage rules, parser, filter = firmware, export = sklearn
```

Python 3.11+ (uses `tomllib`). `pip install -r requirements.txt`.

Run the CNN parts with `--threads` set to your core count. On a 2-core machine the whole DB6 grid took a few hours; the linear models alone take minutes.
