# Langevin Soft-glass

This is not intended to be used as a module, but instead as a working directory.

## Install
Python: 
```
pip install -r requirements.txt
```

Julia:
```
julia
>>> using Pkg
>>> Pkg.add("DifferentialEquations")
>>> Pkg.add("HDF5")
>>> Pkg.add("Plots")
>>> Pkg.add("StochasticDiffEq")
```

## Getting started

The general workflow is given in `batch_send.py`.
In short: this file should be modified depending on what parameter values to generate data for, to calculate Kramers-Moyal moments, and then to perform a modified Langevin Regression on the result.
This sends various `sbatch` scripts to the slurm controller of a HPC.
Could be modified somewhat easily to run on the current computer instead, though the volume of data generated in order for the moments to converge acceptably is very large.

## Outputs

`run(_2D).h5` or `run(_2D).npz` - output of the data generation step, with time fluidity and stress data, generally can be quite large for good results, `~10^8+` samples.

`kmc_bootstrap.h5` - Kramers-Moyal moments and their errors calculated from bootstrapping the input data.

`SSR_results_err.npz` - results from the SSR loop, including the equations found at each iteration and their errors.

`*.png` - various images showing the results of the regression as well as the data input.

## git-lfs

https://git-lfs.com/ is used to store the large zip files as part of this project.
The zips store the timeseries for the Lattice Boltzmann simulations (LB_timeseries.zip) and various outputs of the system for the fluidity case (scratch.zip).
Not included in scratch are the run files since they are ~8GB each.