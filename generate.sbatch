#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --nodes=1
#SBATCH --job-name "LR datagen"
# #SBATCH --exclusive

module purge
/usr/bin/time -v julia /eejit/home/zach/langevin_softglass/generate.jl "$@"
