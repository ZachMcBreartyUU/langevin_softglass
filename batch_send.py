# This file acts as controller for the process, but does not wait for each step to finish
# Manual change of each stage of the regression is required

from subprocess import run
from pathlib import Path

# from test_stationary import analyse_and_plot

# from make_size import do

scratch = Path("/scratch/seismology/zach/paper1_data")
scratch.mkdir(511, True, True)
runs = [
    ["default", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.1],
    ["highernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-3, 0.1],
    ["lowernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-7, 0.1],
    ["lowerstress", int(1e9), 1e-3, 0.016, 0.8, 1e-5, 0.1],
    ["loweststress", int(1e9), 1e-3, 0.016, 0.5, 1e-5, 0.1],
    ["highercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.5],
    ["lowestallowedcorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.032],  # ep1 = 2R
]

for r in runs:
    # run(
    #     f"sbatch -o {scratch/r[0] / 'generate.out'} -e {scratch/r[0] / 'generate.err'} generate.sbatch {scratch/r[0]}".split()
    #     + list(map(str, r[1:]))
    # )

    # run(
    #     f"sbatch do_split_km_h5.sbatch {2} {scratch/r[0]} {r[2]} {25} {2e-3} {True}".split()
    # )

    # analyse_and_plot(scratch / r[0], *r[3:])

    # run(
    #     f"sbatch -o {scratch/r[0] / 'datagen.out'} -e {scratch/r[0] / 'datagen.err'} do_km_h5.sbatch  {scratch/r[0]} {r[2]} {101} {2e-3} {True}".split()
    # )

    run(
        f"sbatch -o {scratch/r[0] / 'regression.out'} -e {scratch/r[0] / 'regression.err'} do_regression.sbatch  {scratch/r[0]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split()
    )

    # m = r[4]
    # sigma = (2 + m**2 + np.sqrt((2 + m**2) ** 2 - 4)) / (2)
    # run(
    #     [
    #         "sbatch",
    #         "-o",
    #         f"{scratch/r[0] / 'size.out'}",
    #         "-e",
    #         f"{scratch/r[0] / 'size.err'}",
    #         "make_size.sbatch",
    #         f"{scratch/r[0]}",
    #         f"{list(map(float, np.logspace(-2, 0, 5)))}",
    #         f"{r[2]}",
    #         f"{sigma}",
    #     ]
    # )
