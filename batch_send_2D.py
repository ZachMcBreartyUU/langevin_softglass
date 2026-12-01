# This file acts as controller for the process, but does not wait for each step to finish
# Manual change of each stage of the regression is required

from subprocess import run
from pathlib import Path

from test_stationary import analyse_and_plot, analyse_and_plot_2D

scratch = Path("/scratch/seismology/zach/paper1_data_2D")
scratch.mkdir(511, True, True)

runs_2D = [
    # path,              N,   dt,     R,  ep0, ep1, tau, U, lb
    ["stickslip", int(1e8), 1e-3, 0.016, 1e-5, 0.1, 1, 0.05, 0.0],
    # ["shearband", int(1e9), 1e-3, 0.016, 1e-5, 0.1, 1, 0.05, 0.01],
]

for r in runs_2D:
    #     run(f"sbatch generate.sbatch {scratch/r[0]}".split() + list(map(str, r[1:])))

    # run(
    #     f"sbatch do_split_km_h5.sbatch {2} {scratch/r[0]} {r[2]} {25} {2e-3} {True}".split()
    # )

    analyse_and_plot_2D(scratch / r[0], *r[3:])

#     run(f"sbatch do_km_h5.sbatch {scratch/r[0]} {r[2]} {101} {2e-3} {True}".split())

#     run(
#         f"sbatch do_regression.sbatch {scratch/r[0]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split()
#     )
