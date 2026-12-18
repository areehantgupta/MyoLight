
import sys
import tomllib
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(here))

cfg = tomllib.load(open(here / "configs/db6.toml", "rb"))
files = sorted(Path(cfg["data"]["cache_dir"]).glob("S*_D1_T1.npz"))
ratios, rest_rms = [], []
for f in files:
    z = np.load(f)
    rms = z["X"][:, 0::4]          # rms of each channel
    y = z["y"]
    r_rest = np.median(rms[y == 0], axis=0)
    r_g = np.median(rms[y == 1], axis=0)
    ratios.append(r_g / r_rest)
    rest_rms.append(r_rest * 1e6)
ratios = np.array(ratios)
rest_rms = np.array(rest_rms)
# live channels 7 and 13 (file cols 7, 15) are near-silent (<0.5 uV rest rms) in
# most subjects - a ratio of two noise floors means nothing, so they can't be picked
dead = np.any(rest_rms < 0.5, axis=0)
med = np.nanmedian(ratios, axis=0)
med_pick = np.where(dead, -np.inf, med)

print(f"{len(files)} subjects (day 1 morning)\n")
print("ch  file_col  median ratio  min ratio  median rest rms (uV)")
cols = (0, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15)
for c in range(ratios.shape[1]):
    print(f"{c:2d}  {cols[c]:8d}  {med[c]:12.2f}  {np.nanmin(ratios[:, c]):9.2f}  {np.median(rest_rms[:, c]):8.2f}"
          + ("   dead in some subjects" if dead[c] else ""))
best = int(np.argmax(med_pick))
print(f"\nchosen: live channel {best} (file column {cols[best]})")
print("per subject ratio on it:", np.round(ratios[:, best], 2).tolist())
print("rank of the chosen channel in each subject:",
      [int((np.nan_to_num(r) > r[best]).sum()) + 1 for r in ratios])
