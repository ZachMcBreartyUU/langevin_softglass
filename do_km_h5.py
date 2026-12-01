import sys
from pathlib import Path

from generate import do_km_h5, do_km_h5_err, bootstrapping, do_run_plot_h5

args = sys.argv
print(args)
path = Path(args[1])
dt = float(args[2])
Nkm = int(args[3])
bw = float(args[4])
flip = args[5] in ["true", "True", True]

# centers, *_ = do_km_h5(path, dt, Nkm, bw, flip)
# print("DONE KM", flush=True)
# from generate import load_km

# centers, *_ = load_km(path)
# do_km_h5_err(path, dt, centers, bw, flip, M=15, N=10**8)
# print("DONE KM ERR", flush=True)
# do_run_plot_h5(path, dt)
# print("DONE RUN")
print("STARTING BOOTSTRAPPING")
bootstrapping(path, dt, Nkm, bw, flip, M=50, N=3 * 10**8)
print("FINISHED BOOTSTRAPPING")
