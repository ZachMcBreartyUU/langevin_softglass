#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --nodes=1
#SBATCH --out=/scratch/seismology/zach/paper1/splitkmgen-%j.out
#SBATCH --error=/scratch/seismology/zach/paper1/splitkmgen-%j.err
#SBATCH --job-name "LR Split KM gen"
#SBATCH --mem=75G                                                                
module purge                                                                                             
/usr/bin/time -v ~/miniconda3/envs/langevin/bin/python do_split_km_h5.py "$@"
