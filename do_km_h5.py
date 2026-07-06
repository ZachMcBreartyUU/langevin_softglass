import sys
from pathlib import Path

from generate import do_km_h5

args = sys.argv
print(args)
path = Path(args[1])
dt = float(args[2])
Nkm = int(args[3])
bw = float(args[4])
flip = args[5] in ["true", "True", True]

do_km_h5(path, dt, Nkm, bw, flip)
print("DONE")
