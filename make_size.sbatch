#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --nodes=1
#SBATCH --out=/scratch/seismology/zach/paper1/makesize-%j.out
#SBATCH --error=/scratch/seismology/zach/paper1/makesize-%j.err
#SBATCH --job-name "MakeSize"
                                                   
module purge                                                                                             
/usr/bin/time -v ~/miniconda3/envs/langevin/bin/python make_size.py "$@"
