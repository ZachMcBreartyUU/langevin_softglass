"""Controller for the runs,"""

from subprocess import run
from pathlib import Path

from generate import generate_h5
from do_split_km_h5 import do_split_km_h5
from test_stationary import analyse_and_plot
from do_km_h5 import bootstrapping
from do_regression import do_regression

scratch = Path.cwd() / "scratch"
scratch.mkdir(511, True, True)
runs = [
    ("default", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.1),
    ("highernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-3, 0.1),
    ("lowernoise", int(1e9), 1e-3, 0.016, 1.1, 1e-7, 0.1),
    ("lowerstress", int(1e9), 1e-3, 0.016, 0.8, 1e-5, 0.1),
    ("loweststress", int(1e9), 1e-3, 0.016, 0.5, 1e-5, 0.1),
    ("highercorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.5),
    ("lowestallowedcorrelation", int(1e9), 1e-3, 0.016, 1.1, 1e-5, 0.032),  # ep1 = 2R
]

for r in runs:
    path = scratch / r[0]
    path.mkdir(511, True, True)
    N, dt, R, m, ep0, ep1 = r[1:]
    # generate_h5(path, dt, N, R, m, ep0, ep1) # Requires a large amount of data
    # do_split_km_h5(2, path, dt, 100, None, True) # optional stationarity check
    # analyse_and_plot(path, R, m, ep0, ep1) # optional stationarity check
    # bootstrapping(path, dt, 100, None, True, 15, N) # resampling requires M times more RAM than generate
    do_regression(
        path, dt, R, m, ep0, ep1, False
    )  # set load to True if you want to skip regression and just plot

    # ALTERNATIVELY: use the sbatch scripts (slurm)
    # These will not wait for each other, so need to be manually turned on and off.
    # TODO: capture run output and get the jobid, then give the next script the jobid as dependency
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

    # run(
    #     f"sbatch -o {scratch/r[0] / 'regression.out'} -e {scratch/r[0] / 'regression.err'} do_regression.sbatch  {scratch/r[0]} {r[2]} {r[3]} {r[4]} {r[5]} {r[6]}".split()
    # )
