# MyoLight

A one-channel forearm EMG band that switches and dims a lamp. Clench to toggle; clench, hold and twist the wrist to set brightness.

The research question: can a low-cost one-channel wearable give reliable on/off and continuous control, and how much does a gesture decoder degrade on a new day or a new person?

```
MyoWare 2.0 ──▶ XIAO nRF52840 Sense ──BLE──▶ Pico 2 W ──PWM──▶ NPN ──▶ LEDs
   (RAW)        1 kHz EMG, IMU gyro,          1-byte          gamma
                200 Hz state machine          brightness      corrected
```

## What's where

| folder | what |
|---|---|
| `firmware/xiao/myolight_xiao/` | band firmware (Arduino, Seeed nRF52 non-mbed core). `src/` is plain C++ with no Arduino calls: filters, calibration, state machine, gyro, BLE send gating, features |
| `firmware/pico/` | lamp firmware (pico-sdk + BTstack): GATT server, validation, gamma PWM |
| `firmware/host_tests/` | synthetic-signal tests of `src/` and the Pico gamma/validation code, run on a normal computer; `replay` tool |
| `analysis/` | Python: DB6 pipeline, MyoLight log parser, recorder, device comparison, brightness comparison, decoder export |
| `predictions/` | the original predictions, written before the DB6 run |
| `results/db6/` | DB6 results: `report/RESULTS.md` plus tables and plots |

## Quick start

```bash
# firmware logic tests (any machine with g++)
make -C firmware/host_tests test

# python
pip install -r analysis/requirements.txt
cd analysis && python -m pytest -q

# DB6: put the DB6_sN_a/b.zip files in a folder, set data.zip_dir in configs/db6.toml
python scripts/db6_features.py              # ~2 s per recording, cache ~0.6 GB
python scripts/choose_channel.py            # prints the single-channel table
python -m myo.run_db6                       # all 3 decoders x 3 protocols x 2 x 2
python -m myo.report_db6                    # -> results/db6/report/RESULTS.md

# MyoLight sessions (once consent / approval is in place)
python scripts/record.py --port /dev/ttyACM0 --pid P01 --day 1
python scripts/validate_logs.py recordings/
python -m myo.devcompare recordings/        # state machine vs learned decoders
python -m myo.brightness recordings/        # EMG amplitude vs wrist angle
```

## Status

- Host tests: 86 checks on the firmware logic, 23 Python tests.
- DB6 analysis: done, see `results/db6/report/`.
- MyoLight recordings on actual real humans(apart from me): I can only do this when term starts.
