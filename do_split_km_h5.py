import sys
from pathlib import Path

from test_stationary import do_split_km_h5

args = sys.argv
print(args)
args = args[1:]
Nsplit = int(args[0])
path = Path(args[1])
dt = float(args[2])
Nkm = int(args[3])
bw = float(args[4])
flip = args[5] in ["true", "True", True]

do_split_km_h5(Nsplit, path, dt, Nkm, bw, flip)
