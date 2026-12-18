# build the DB6 feature cache. safe to re-run, skips recordings already cached.
# --wait keeps polling the zip folder while fetch.sh is still downloading
import sys, time, tomllib, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from myo import dataset

ap = argparse.ArgumentParser()
ap.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/db6.toml"))
ap.add_argument("--wait", action="store_true")
a = ap.parse_args()
cfg = tomllib.load(open(a.config, "rb"))

while True:
    dataset.build_db6_cache(cfg)
    n = len(list(Path(cfg["data"]["cache_dir"]).glob("*.npz")))
    log = Path(cfg["data"]["zip_dir"]).parent / "fetch.log"
    if not a.wait or n >= 100 or (log.exists() and "ALLDONE" in log.read_text()):
        if a.wait:
            dataset.build_db6_cache(cfg)   # one last pass for the final zip
        break
    time.sleep(30)
print("cached recordings:", len(list(Path(cfg["data"]["cache_dir"]).glob("*.npz"))))
