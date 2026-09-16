#!/bin/bash
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --threads-per-core=1
#SBATCH --nodes=1
# SBATCH --out=/scratch/seismology/zach/paper1/kmgen-%j.out
# SBATCH --error=/scratch/seismology/zach/paper1/kmgen-%j.err
#SBATCH --job-name "KM datagen"
# #SBATCH --mem=110G
#SBATCH --exclusive                      
module purge                                                                                             
/usr/bin/time -v ~/miniconda3/envs/langevin/bin/python do_km_h5.py "$@"
