# the UUIDs are written twice (gatt file for BTstack, byte arrays for Bluefruit).
# this checks both spell the same thing. exits 1 if not.
import re
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
gatt = (here / "../pico/myolight.gatt").read_text()
link = (here / "../xiao/myolight_xiao/link.cpp").read_text()
pico_main = (here / "../pico/main.cpp").read_text()

uu = re.findall(r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}", gatt)
svc, chr_ = uu[0].lower(), uu[1].lower()


def le_bytes(u):
    return bytes.fromhex(u.replace("-", ""))[::-1]


def arr(name, src):
    m = re.search(name + r"\[16\]\s*=\s*\{([^}]*)\}", src)
    return bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", m.group(1)))


bad = 0
for nm, u in (("SVC_UUID", svc), ("BRI_UUID", chr_)):
    if arr(nm, link) != le_bytes(u):
        print(f"MISMATCH {nm}: link.cpp has {arr(nm, link).hex()} gatt says {le_bytes(u).hex()}")
        bad = 1

# the pico advert carries the service uuid too
adv = re.search(r"adv\[\]\s*=\s*\{(.*?)\};", pico_main, re.S).group(1)
advb = bytes(int(x, 16) for x in re.findall(r"0x([0-9a-fA-F]{2})", adv))
if le_bytes(svc) not in advb:
    print("MISMATCH: service uuid not in the pico advert")
    bad = 1
handle = "ATT_CHARACTERISTIC_" + uu[1].replace("-", "_") + "_01_VALUE_HANDLE"
if handle not in pico_main:
    print("MISMATCH: main.cpp handle macro doesn't match the gatt uuid")
    bad = 1

print("uuids ok" if not bad else "uuid check FAILED")
sys.exit(bad)
