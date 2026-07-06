# This file acts as controller for the process, but does not wait for each step to finish
# Manual change of each stage of the regression is required

from subprocess import run
from pathlib import Path

scratch = Path("/scratch/seismology/zach/paper1_data")
scratch.mkdir(511, True, True)
runs = [
    ["default", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.1],
    # ["highernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-3, 0.1],
    # ["lowernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-7, 0.1],
    # ["lowerstress", int(1e9), 1e-3, 0.016, 0.8, 1e-5, 0.1],
    # ["loweststress", int(1e9), 1e-3, 0.016, 0.5, 1e-5, 0.1],
    # ["highercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.5],
    # ["lowercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.01],
    # ["lowestcorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.0],
]

# for r in runs:
#     run(f"sbatch generate.sbatch {scratch/r[0]} {r[1]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split())

# for r in runs:
#     run(f"sbatch do_split_km_h5.sbatch {2} {scratch/r[0]} {r[2]} {101} {2e-3} {True}".split())

# from test_stationary import analyse_and_plot
# for r in runs:
#     analyse_and_plot(scratch / r[0], *r[3:])

# for r in runs:
#     run(f"sbatch do_km_h5.sbatch {scratch/r[0]} {r[2]} {101} {2e-3} {True}".split())

for r in runs:
    run(
        f"sbatch do_regression.sbatch {scratch/r[0]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split()
    )
